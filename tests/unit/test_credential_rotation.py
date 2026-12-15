"""Issue #10: database credentials are provisioned and rotated out of band, against a real PostgreSQL with password authentication enforced.

Rotation must (a) never interrupt a writer, (b) leave every audit-outbox row intact, (c) really revoke the old credential, (d) change nothing when the new one cannot be proven."""
from __future__ import annotations

import hashlib
import threading
import time
from pathlib import Path

import pytest
import sqlalchemy as sa
from sqlalchemy.engine import make_url

from p2p.common.outbox import AuditOutbox
from p2p.ops.rotate_db_credentials import (
    OWNER_ROLE,
    PsycopgAdmin,
    RotationError,
    SecretVersion,
    dsn_for,
    provision,
    rotate,
    user_of,
    verify_dsn,
)

pytestmark = pytest.mark.filterwarnings("ignore")


class FakeSecrets:
    """An in-memory Secret Manager: versions are numbered, can be disabled, and `latest` is the newest enabled one."""

    def __init__(self):
        self.versions: list[tuple[int, str, bool]] = []
        self.reads_of_payload_in_logs: list[str] = []

    def latest(self):
        live = [(n, p) for n, p, ok in self.versions if ok]
        return SecretVersion(str(live[-1][0]), live[-1][1]) if live else None

    def add_version(self, payload: str) -> str:
        n = len(self.versions) + 1
        self.versions.append((n, payload, True))
        return str(n)

    def disable_version(self, version: str) -> None:
        self.versions = [(n, p, False if str(n) == version else ok) for n, p, ok in self.versions]

    def enabled(self) -> list[str]:
        return [str(n) for n, _, ok in self.versions if ok]


@pytest.fixture()
def cluster(postgres):
    """A fresh database on a server that enforces SCRAM passwords for the managed login users (the fixture's default is `trust`)."""
    admin_url = make_url(postgres.new_db())
    eng = sa.create_engine(admin_url, isolation_level="AUTOCOMMIT")
    with eng.connect() as c:
        hba = c.execute(sa.text("SHOW hba_file")).scalar()
    try:
        text = Path(hba).read_text()
        rule = "host all p2p_a,p2p_b 127.0.0.1/32 scram-sha-256\nhost all p2p_a,p2p_b ::1/128 scram-sha-256\n"
        if rule not in text:
            Path(hba).write_text(rule + text)
        with eng.connect() as c:
            c.execute(sa.text("SELECT pg_reload_conf()"))
        enforced = True
    except OSError:
        enforced = False  # an external server: whatever authentication it has applies
    eng.dispose()
    admin = PsycopgAdmin(host=admin_url.host, port=admin_url.port, dbname=admin_url.database, user=admin_url.username)
    make = lambda user, pw: dsn_for(user, pw, host=admin_url.host, port=admin_url.port, dbname=admin_url.database)
    return type("Cluster", (), {"admin": admin, "make": staticmethod(make), "url": admin_url, "enforced": enforced})()


class Writer(threading.Thread):
    """One 'service instance': its own connection pool on one DSN, appending audit-outbox events as fast as it can until told to stop."""

    def __init__(self, name: str, dsn: str):
        super().__init__(daemon=True)
        self.name_, self.dsn, self.stop_, self.errors, self.ids = name, dsn, threading.Event(), [], []
        self.engine = sa.create_engine(dsn, pool_size=2, pool_pre_ping=True)
        self.outbox = AuditOutbox(self.engine, "gateway")

    def run(self):
        i = 0
        while not self.stop_.is_set():
            try:
                with self.engine.begin() as c:
                    eid = f"DECISION:{self.name_}-{i}"
                    self.outbox.enqueue(c, "DECISION_APPROVE", f"{self.name_}-{i}", {"n": i, "who": self.name_}, event_id=eid)
                self.ids.append(eid)
                i += 1
            except Exception as exc:  # noqa: BLE001
                self.errors.append(repr(exc)[:200])
                time.sleep(0.05)
            time.sleep(0.002)

    def finish(self):
        self.stop_.set()
        self.join(10)
        self.engine.dispose()


def outbox_digest(dsn: str) -> tuple[int, str, set[str]]:
    eng = sa.create_engine(dsn)
    with eng.connect() as c:
        rows = c.execute(sa.text("SELECT event_id, event_type, record_id, payload FROM audit_outbox ORDER BY event_id")).all()
    eng.dispose()
    return len(rows), hashlib.sha256(repr([tuple(r) for r in rows]).encode()).hexdigest(), {r[0] for r in rows}


def sessions(cluster, user: str) -> int:
    eng = sa.create_engine(cluster.url, isolation_level="AUTOCOMMIT")
    with eng.connect() as c:
        n = c.execute(sa.text("SELECT count(*) FROM pg_stat_activity WHERE usename = :u"), {"u": user}).scalar()
    eng.dispose()
    return n


def login_works(dsn: str) -> bool:
    try:
        verify_dsn(dsn)
        return True
    except Exception:  # noqa: BLE001
        return False


# ── provisioning ──────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_provisioning_creates_roles_a_working_credential_and_never_reveals_the_password(cluster, capsys):
    store = FakeSecrets()
    out = provision(cluster.admin, store, cluster.make)
    dsn = store.latest().payload
    assert user_of(dsn) == "p2p_a" and out == {"user": "p2p_a", "version": "1", "recovered": False}
    pw = make_url(dsn).password
    assert pw and pw not in repr(out) and pw not in capsys.readouterr().out
    verify_dsn(dsn)
    if cluster.enforced:
        assert not login_works(dsn.replace(pw, "wrong-password"))
    # the application runs on it, and everything it creates is owned by the group role (so the other login user can take over later)
    eng = sa.create_engine(dsn)
    AuditOutbox(eng, "gateway")
    with eng.connect() as c:
        assert c.execute(sa.text("SELECT tableowner FROM pg_tables WHERE tablename = 'audit_outbox'")).scalar() == OWNER_ROLE
    eng.dispose()
    with pytest.raises(RotationError, match="already has an enabled version"):
        provision(cluster.admin, store, cluster.make)  # not a way to silently replace a live credential
    assert not login_works(cluster.make("p2p_b", "never-set"))  # the standby user cannot log in at all until it has been rotated in


# ── rotation ──────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_rotation_has_no_downtime_keeps_every_audit_row_and_really_revokes_the_old_credential(cluster):
    store = FakeSecrets()
    provision(cluster.admin, store, cluster.make)
    dsn_a, v_a = store.latest().payload, store.latest().version
    old = Writer("rev1", dsn_a)
    old.start()
    time.sleep(0.4)
    before = outbox_digest(dsn_a)
    assert before[0] > 20
    new: list[Writer] = []
    overlap: dict = {}

    def roll(version: str):  # the new revision starts on the new credential while the old one is still serving
        new.append(Writer("rev2", store.latest().payload))
        new[0].start()
        time.sleep(0.4)
        overlap.update(a=sessions(cluster, "p2p_a"), b=sessions(cluster, "p2p_b"), version=version)

    def drain(_seconds: float):  # the old revision finishes its in-flight work and is shut down before its credential is revoked
        old.finish()

    res = rotate(cluster.admin, store, cluster.make, roll, drain_sec=0.0, sleep=drain)
    time.sleep(0.3)
    new[0].finish()

    assert res["active_user"] == "p2p_b" and res["revoked_user"] == "p2p_a" and res["revoked_version"] == v_a
    assert overlap["a"] > 0 and overlap["b"] > 0, "both credentials were in use at the same time: that is what makes the rotation seamless"
    assert old.errors == [] and new[0].errors == [], (old.errors, new[0].errors)  # not one failed write
    # revocation is real
    assert store.enabled() == [res["version"]] and not login_works(dsn_a)
    assert sessions(cluster, "p2p_a") == 0
    verify_dsn(store.latest().payload)
    # audit integrity: every row written before the rotation is byte-for-byte unchanged, and every row either revision wrote is present exactly once
    n, _, ids = outbox_digest(store.latest().payload)
    assert n == len(set(old.ids) | set(new[0].ids)) == len(old.ids) + len(new[0].ids) and before[2] <= ids
    eng = sa.create_engine(store.latest().payload)
    with eng.connect() as c:
        rows = c.execute(sa.text("SELECT event_id, event_type, record_id, payload FROM audit_outbox WHERE event_id = ANY(:ids) ORDER BY event_id"), {"ids": sorted(before[2])}).all()
    eng.dispose()
    assert hashlib.sha256(repr([tuple(r) for r in rows]).encode()).hexdigest() == before[1]
    # and the next rotation flips back, with the same guarantees
    res2 = rotate(cluster.admin, store, cluster.make, lambda v: None, drain_sec=0.0, sleep=lambda s: None)
    assert res2["active_user"] == "p2p_a" and res2["revoked_user"] == "p2p_b" and len(store.enabled()) == 1
    assert not login_works(dsn_a), "the first password must not come back to life"
    verify_dsn(store.latest().payload)


def test_a_credential_that_cannot_be_proven_is_never_published(cluster):
    store = FakeSecrets()
    provision(cluster.admin, store, cluster.make)
    live = store.latest()

    def broken(dsn):
        raise RotationError("cannot connect with the new credential")
    with pytest.raises(RotationError, match="cannot connect"):
        rotate(cluster.admin, store, cluster.make, lambda v: None, broken, drain_sec=0, sleep=lambda s: None)
    assert store.latest() == live and len(store.versions) == 1  # nothing published, nothing revoked
    verify_dsn(live.payload)
    assert not login_works(cluster.make("p2p_b", "x"))


def test_a_failed_rollout_withdraws_the_new_credential_and_leaves_the_live_one_untouched(cluster):
    store = FakeSecrets()
    provision(cluster.admin, store, cluster.make)
    live = store.latest()

    def failing_roll(version):
        raise RotationError("revision failed to become ready")
    with pytest.raises(RotationError, match="failed to become ready"):
        rotate(cluster.admin, store, cluster.make, failing_roll, drain_sec=0, sleep=lambda s: None)
    assert store.enabled() == [live.version]  # the half-published version was disabled again
    verify_dsn(live.payload)


def test_break_glass_recovery_re_establishes_access_without_the_old_credential(cluster):
    store = FakeSecrets()
    provision(cluster.admin, store, cluster.make)
    lost = store.latest()
    out = provision(cluster.admin, store, cluster.make, force=True)  # an operator with admin rights, authenticated as themselves
    assert out["recovered"] and out["user"] == "p2p_b" and store.enabled() == [out["version"]]
    assert not login_works(lost.payload)  # the presumed-lost credential is dead
    verify_dsn(store.latest().payload)


def test_only_managed_users_are_accepted_in_the_secret():
    with pytest.raises(RotationError):
        user_of("postgresql+psycopg://postgres:pw@/p2p")
    with pytest.raises(RotationError):
        dsn_for("postgres", "pw", host="x")
    assert "role%3Dp2p_owner" in dsn_for("p2p_a", "p/w:@", host="h", port=5432) and "p%2Fw%3A%40" in dsn_for("p2p_a", "p/w:@", host="h")  # special characters survive
