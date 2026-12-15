"""Database credentials, provisioned and rotated OUT OF BAND (never by Terraform, so no password is ever in Terraform state, a saved plan or a CI log).

Design: two interchangeable login users, p2p_a and p2p_b, both members of the NOLOGIN group role p2p_owner (which owns every object: the DSN sets `role=p2p_owner`
on each connection). Exactly one is live at a time; the secret `p2p-state-dsn` holds the live user's DSN. Rotation never touches the live user until the new one is
proven and rolled out, so there is always a working credential and no request fails:

  1. set a fresh random password on the STANDBY user, enable its login                          (the live user is untouched)
  2. connect with it and check it can act as p2p_owner                                          (abort here = nothing changed for anyone)
  3. add a new secret version with the standby's DSN
  4. roll the services (new revisions read `latest`; old revisions keep serving on the old credential)
  5. wait for the old revisions to drain, then disable the OLD secret version, NOLOGIN the old user and terminate its sessions (revocation)

Recovery: `provision --force` (an operator with Cloud SQL admin rights, authenticating as themselves through the Cloud SQL Auth Proxy) re-creates the roles, sets a new
password and publishes a new version: the credential can always be re-established without the old one, and every use is in Cloud Audit Logs.

Passwords are generated here, sent to the database as a SCRAM verifier (so a statement log never holds the plaintext) and to Secret Manager over stdin (never argv).
"""
from __future__ import annotations

import argparse
import os
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import quote

OWNER_ROLE = "p2p_owner"
USERS = ("p2p_a", "p2p_b")
_IDENT = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class RotationError(RuntimeError):
    pass


# ── ports ───────────────────────────────────────────────────────────────────────────────────────────────────────────
class DbAdmin(Protocol):
    def ensure_roles(self) -> None: ...
    def set_password(self, user: str, password: str) -> None: ...
    def enable_login(self, user: str) -> None: ...
    def disable_login(self, user: str) -> None: ...
    def terminate_sessions(self, user: str) -> int: ...


@dataclass(frozen=True)
class SecretVersion:
    version: str
    payload: str


class SecretStore(Protocol):
    def latest(self) -> SecretVersion | None: ...
    def add_version(self, payload: str) -> str: ...
    def disable_version(self, version: str) -> None: ...


def dsn_for(user: str, password: str, *, host: str = "", port: int | None = None, dbname: str = "p2p", socket_dir: str = "") -> str:
    """SQLAlchemy DSN for one of the login users. Cloud Run: socket_dir=/cloudsql/<connection name>; elsewhere host/port."""
    if user not in USERS:
        raise RotationError(f"unknown login user {user!r}")
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}"
    opts = f"options=-c%20role%3D{OWNER_ROLE}"
    if socket_dir:
        return f"postgresql+psycopg://{auth}@/{dbname}?host={quote(socket_dir, safe='/:')}&{opts}"
    return f"postgresql+psycopg://{auth}@{host}{f':{port}' if port else ''}/{dbname}?{opts}"


def user_of(dsn: str) -> str:
    m = re.match(r"^[a-z+]+://([^:@/]+):", dsn)
    if not m or m.group(1) not in USERS:
        raise RotationError("the current secret does not name one of the managed login users: refusing to rotate (use provision --force to re-establish)")
    return m.group(1)


def other(user: str) -> str:
    return USERS[1] if user == USERS[0] else USERS[0]


# ── PostgreSQL ───────────────────────────────────────────────────────────────────────────────────────────────────────
class PsycopgAdmin:
    """Administrative operations over a libpq connection made as a human operator or break-glass admin (Cloud SQL Auth Proxy with IAM authentication: no stored admin password)."""

    def __init__(self, **conninfo):
        self.conninfo = conninfo

    def _connect(self):
        import psycopg
        return psycopg.connect(**self.conninfo, autocommit=True, connect_timeout=15)

    def ensure_roles(self) -> None:
        from psycopg import sql
        with self._connect() as c:
            db = c.execute("SELECT current_database()").fetchone()[0]
            if not c.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (OWNER_ROLE,)).fetchone():
                c.execute(sql.SQL("CREATE ROLE {} NOLOGIN").format(sql.Identifier(OWNER_ROLE)))
            for u in USERS:
                if not c.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (u,)).fetchone():
                    c.execute(sql.SQL("CREATE ROLE {} NOLOGIN IN ROLE {}").format(sql.Identifier(u), sql.Identifier(OWNER_ROLE)))  # no login until a password is set
            c.execute(sql.SQL("GRANT CONNECT ON DATABASE {} TO {}").format(sql.Identifier(db), sql.Identifier(OWNER_ROLE)))
            c.execute(sql.SQL("GRANT ALL ON SCHEMA public TO {}").format(sql.Identifier(OWNER_ROLE)))

    def set_password(self, user: str, password: str) -> None:
        from psycopg import sql
        with self._connect() as c:
            verifier = c.pgconn.encrypt_password(password.encode(), user.encode(), b"scram-sha-256").decode()  # never send or log the plaintext
            c.execute(sql.SQL("ALTER ROLE {} PASSWORD {}").format(sql.Identifier(user), sql.Literal(verifier)))

    def enable_login(self, user: str) -> None:
        from psycopg import sql
        with self._connect() as c:
            c.execute(sql.SQL("ALTER ROLE {} LOGIN").format(sql.Identifier(user)))

    def disable_login(self, user: str) -> None:
        from psycopg import sql
        with self._connect() as c:
            c.execute(sql.SQL("ALTER ROLE {} NOLOGIN PASSWORD NULL").format(sql.Identifier(user)))

    def terminate_sessions(self, user: str) -> int:
        with self._connect() as c:
            rows = c.execute("SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE usename = %s AND pid <> pg_backend_pid()", (user,)).fetchall()
        return len(rows)


def verify_dsn(dsn: str) -> None:
    """The credential works AND can act as the owner role (so it will see and create the same objects as the live one)."""
    import psycopg
    from sqlalchemy.engine import make_url
    u = make_url(dsn)
    kw = {k: v for k, v in u.query.items() if k != "options"}
    with psycopg.connect(host=kw.get("host", u.host), port=u.port, dbname=u.database, user=u.username, password=u.password, connect_timeout=15, options=u.query.get("options")) as c:
        who, role = c.execute("SELECT session_user, current_user").fetchone()
        if role != OWNER_ROLE:
            raise RotationError(f"connected as {who} but not acting as {OWNER_ROLE} (got {role}): objects would have the wrong owner")


# ── Secret Manager ─────────────────────────────────────────────────────────────────────────────────────────────────────
class GcloudSecrets:
    """Secret Manager through the gcloud CLI. The payload goes over stdin; nothing secret is on a command line or in an environment variable."""

    def __init__(self, secret: str, project: str = ""):
        self.secret, self.project = secret, project

    def _gcloud(self, *args: str, stdin: str | None = None) -> str:
        cmd = ["gcloud", "secrets", *args, *(["--project", self.project] if self.project else [])]
        r = subprocess.run(cmd, input=stdin, capture_output=True, text=True, check=False)
        if r.returncode:
            raise RotationError(f"gcloud {' '.join(args[:2])} failed: {r.stderr.strip()[:300]}")  # stderr never contains the payload
        return r.stdout

    def latest(self) -> SecretVersion | None:
        out = self._gcloud("versions", "list", self.secret, "--filter=state=ENABLED", "--sort-by=~createTime", "--limit=1", "--format=value(name)")
        v = out.strip().split("/")[-1]
        return SecretVersion(v, self._gcloud("versions", "access", v, f"--secret={self.secret}")) if v else None

    def add_version(self, payload: str) -> str:
        self._gcloud("versions", "add", self.secret, "--data-file=-", "--format=value(name)", stdin=payload)
        v = self.latest()
        if v is None or v.payload != payload:
            raise RotationError("the new secret version could not be read back")
        return v.version

    def disable_version(self, version: str) -> None:
        self._gcloud("versions", "disable", version, f"--secret={self.secret}", "--quiet")


def gcloud_rollout(services: list[str], region: str, project: str = "") -> Callable[[str], None]:
    """New revisions of every service pick up the new `latest` version; gcloud returns when they are serving."""
    def roll(version: str) -> None:
        for s in services:
            cmd = ["gcloud", "run", "services", "update", s, "--region", region, f"--update-env-vars=DB_CREDENTIAL_VERSION={version}", "--quiet", *(["--project", project] if project else [])]
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode:
                raise RotationError(f"rolling {s} failed: {r.stderr.strip()[:300]}")
    return roll


# ── the two operations ───────────────────────────────────────────────────────────────────────────────────────────────────
def new_password() -> str:
    return secrets.token_urlsafe(32)


def provision(admin: DbAdmin, store: SecretStore, make_dsn: Callable[[str, str], str], verify: Callable[[str], None] = verify_dsn, *, force: bool = False) -> dict:
    """First-time setup, or break-glass recovery with force=True: roles, one login user with a fresh password, and the first secret version."""
    existing = store.latest()
    if existing and not force:
        raise RotationError("the secret already has an enabled version: use `rotate`, or `provision --force` for break-glass recovery")
    admin.ensure_roles()
    user = USERS[0] if not existing else other(user_of(existing.payload)) if _managed(existing.payload) else USERS[0]
    pw = new_password()
    admin.set_password(user, pw)
    admin.enable_login(user)
    dsn = make_dsn(user, pw)
    try:
        verify(dsn)
    except Exception:
        admin.disable_login(user)
        raise
    version = store.add_version(dsn)
    if existing:  # recovery: the previous credential is retired immediately (it is presumed lost or compromised)
        store.disable_version(existing.version)
        if _managed(existing.payload):
            old = user_of(existing.payload)
            admin.disable_login(old)
            admin.terminate_sessions(old)
    return {"user": user, "version": version, "recovered": bool(existing)}


def _managed(payload: str) -> bool:
    try:
        user_of(payload)
        return True
    except RotationError:
        return False


def rotate(admin: DbAdmin, store: SecretStore, make_dsn: Callable[[str, str], str], roll_services: Callable[[str], None], verify: Callable[[str], None] = verify_dsn,
           *, drain_sec: float = 300.0, sleep: Callable[[float], None] = time.sleep) -> dict:
    cur = store.latest()
    if cur is None:
        raise RotationError("nothing to rotate: run `provision` first")
    live, standby = user_of(cur.payload), other(user_of(cur.payload))
    admin.ensure_roles()
    pw = new_password()
    admin.set_password(standby, pw)
    admin.enable_login(standby)
    dsn = make_dsn(standby, pw)
    try:
        verify(dsn)  # nothing is published until the new credential is proven: a failure here changes nothing for any service
    except Exception:
        admin.disable_login(standby)
        raise
    version = store.add_version(dsn)
    try:
        roll_services(version)
    except Exception:  # the live credential was never touched, so services are still healthy: withdraw the new one
        store.disable_version(version)
        admin.disable_login(standby)
        raise
    sleep(drain_sec)  # old revisions finish their in-flight requests on the old credential
    store.disable_version(cur.version)
    admin.disable_login(live)
    killed = admin.terminate_sessions(live)
    return {"active_user": standby, "revoked_user": live, "version": version, "revoked_version": cur.version, "terminated_sessions": killed}


# ── CLI ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m p2p.ops.rotate_db_credentials", description=__doc__.split("\n\n")[0])
    ap.add_argument("action", choices=["provision", "rotate"])
    ap.add_argument("--secret", default="p2p-state-dsn")
    ap.add_argument("--project", default=os.getenv("GOOGLE_CLOUD_PROJECT", ""))
    ap.add_argument("--instance-connection-name", required=True, help="PROJECT:REGION:INSTANCE (the DSN uses the /cloudsql socket)")
    ap.add_argument("--dbname", default="p2p")
    ap.add_argument("--admin-host", default="127.0.0.1", help="Cloud SQL Auth Proxy address; authenticate as yourself with --auto-iam-authn (no admin password here)")
    ap.add_argument("--admin-port", type=int, default=5432)
    ap.add_argument("--admin-user", required=True, help="your own IAM database user")
    ap.add_argument("--services", default="gateway,case,scoring")
    ap.add_argument("--region", default=os.getenv("GOOGLE_CLOUD_REGION", "us-central1"))
    ap.add_argument("--drain-seconds", type=float, default=300.0)
    ap.add_argument("--force", action="store_true", help="provision: break-glass recovery (retires the existing credential)")
    a = ap.parse_args(argv)
    admin = PsycopgAdmin(host=a.admin_host, port=a.admin_port, dbname=a.dbname, user=a.admin_user)
    store = GcloudSecrets(a.secret, a.project)
    make = lambda user, pw: dsn_for(user, pw, socket_dir=f"/cloudsql/{a.instance_connection_name}", dbname=a.dbname)
    # the credential is verified through the proxy (TCP), the DSN that is published uses the Cloud Run socket
    check = lambda dsn: verify_dsn(dsn.replace("@/", f"@{a.admin_host}:{a.admin_port}/").split("?")[0] + f"?options=-c%20role%3D{OWNER_ROLE}")
    try:
        out = provision(admin, store, make, check, force=a.force) if a.action == "provision" else rotate(
            admin, store, make, gcloud_rollout(a.services.split(","), a.region, a.project), check, drain_sec=a.drain_seconds)
    except RotationError as exc:
        print(f"refused: {exc}", file=sys.stderr)
        return 2
    print({k: v for k, v in out.items()})  # user names and version numbers only: never a password or a DSN
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
