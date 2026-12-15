"""Service and operator identity: authentication, a per-route access table, and short-lived credentials.

Two kinds of caller, two kinds of credential, one fail-closed gate (``IdentityMiddleware``) in front of every service:

  service → service   per-service Ed25519 keys (``AUTH_MODE=jwt``) or Google-issued ID tokens bound to a per-service account (``AUTH_MODE=oidc``).
                      Tokens are short-lived, audience-bound (valid only for the callee they were minted for) and name their issuer, so the
                      callee knows *which* service is calling and can apply the access table. A service holds only its own private key.
  operator → console  an authenticated human: Cloud IAP / OIDC (``OPERATOR_AUTH=iap``) or a signed JWT (``jwt``). Roles come from the identity
                      provider claims or ``OPERATOR_ROLES_JSON``. The operator id is taken from the verified credential, never from a request body.

Local development keeps ``AUTH_MODE=off|shared`` and ``OPERATOR_AUTH=dev``; ``Settings`` refuses all three outside ``ENV=dev``.

Every route of every service must match a rule in ``POLICY``; a route with no rule is denied even to authenticated callers.
"""
from __future__ import annotations

import json
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import httpx
import jwt
import structlog
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from starlette.responses import JSONResponse

from p2p.common.config import Settings, get_settings

log = structlog.get_logger(__name__)

# ── vocabulary ───────────────────────────────────────────────────────────────
INTERNAL_SERVICES = ("gateway", "scoring", "case", "audit", "mcp-erp", "mcp-graph", "mcp-knowledge", "investigator", "graph-analyst", "doc-auditor")
EXTERNAL_CALLERS = ("erp", "ops")  # the ERP / payment run calling the gateway; operations tooling (benchmark, reconciliation jobs)
ALL_SERVICES = INTERNAL_SERVICES + EXTERNAL_CALLERS
ROLES = ("analyst", "investigator", "approver", "auditor", "administrator", "risk_owner")  # risk_owner: signs off model promotions and threshold changes
OPEN_PATHS = ("/health", "/metrics", "/.well-known/")  # probes, scrapes and the public A2A agent card carry no data
MAX_SERVICE_TOKEN_LIFETIME = 300  # seconds; a token that lives longer than this is rejected even if its signature is valid
TOKEN_TTL = 60
DEV = "*dev*"  # wildcard service identity used only by AUTH_MODE=off|shared

JWT_ALGS_SERVICE = ["EdDSA"]
JWT_ALGS_OPERATOR = ["EdDSA", "RS256", "ES256"]
IAP_CERTS_URL = "https://www.gstatic.com/iap/verify/public_key"


class AuthError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


@dataclass(frozen=True)
class Principal:
    kind: str  # "service" | "operator"
    id: str  # service name, or the operator's verified identity (email / subject)
    roles: frozenset[str] = frozenset()

    @property
    def is_service(self) -> bool:
        return self.kind == "service"


# ── access table ─────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Rule:
    methods: str  # "GET", "GET|POST" or "*"
    pattern: str  # regex, fully matched against the request path
    services: frozenset[str] = frozenset()  # service identities allowed
    roles: frozenset[str] = frozenset()  # operator roles allowed (any one)
    _re: re.Pattern = field(init=False, repr=False, compare=False, default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_re", re.compile(self.pattern))

    def matches(self, method: str, path: str) -> bool:
        return (self.methods == "*" or method in self.methods.split("|")) and bool(self._re.fullmatch(path))


def _r(methods: str, pattern: str, services: str = "", roles: str = "") -> Rule:
    return Rule(methods, pattern, frozenset(services.split()), frozenset(roles.split()))


_READ = "analyst investigator approver auditor administrator risk_owner"
POLICY: dict[str, list[Rule]] = {
    "audit": [
        _r("POST", r"/v1/entries", "gateway case"),  # the ONLY write path into the forensic ledger
        _r("GET", r"/v1/verify|/v1/entries(/\d+)?", "gateway case ops", "auditor administrator"),
    ],
    "scoring": [
        _r("POST", r"/v1/score", "gateway ops"),
        _r("GET", r"/v1/model|/v1/drift", "gateway ops", "auditor administrator"),
        _r("POST", r"/v1/drift/evaluate", "ops"),  # the scheduler's identity; the in-process schedule needs no route
    ],
    "gateway": [
        _r("POST", r"/v1/evaluate", "erp ops"),
        _r("GET", r"/v1/decisions/[^/]+", "erp ops", "approver auditor administrator"),
        _r("GET", r"/v1/pending|/v1/audit/outbox|/v1/investigations(/[^/]+)?", "ops", "analyst investigator approver auditor administrator"),
        _r("POST", r"/v1/audit/outbox/drain", "ops", "administrator"),
        _r("POST", r"/v1/investigations/[^/]+/requeue", "ops", "approver administrator"),
    ],
    "case": [
        _r("POST", r"/v1/cases", "gateway"),
        _r("PUT", r"/v1/cases/[^/]+/dossier|/v1/cases/[^/]+/investigation", "gateway"),
        _r("GET", r"/|/static/console\.(js|css)|/v1/me|/v1/cases|/v1/metrics", "ops", _READ),
        _r("GET", r"/v1/cases/[^/]+", "ops gateway", _READ),  # the gateway's investigation worker checks whether an earlier attempt already attached the dossier
        _r("POST", r"/v1/cases/[^/]+/disposition", roles="investigator approver"),  # humans only; OVERRIDDEN additionally needs `approver` (checked in the handler)
        _r("POST", r"/v1/cases/[^/]+/audit/retry", roles="investigator approver administrator"),
        _r("GET", r"/v1/audit/outbox", "ops", "auditor administrator"),
        _r("POST", r"/v1/audit/outbox/drain", "ops", "administrator"),
        _r("GET", r"/v1/drift|/v1/models", "ops", _READ),
        _r("POST", r"/v1/models/thresholds", roles="administrator risk_owner"),  # humans only: propose a recalibration (a risk owner other than the proposer approves)
        _r("POST", r"/v1/models/[^/]+/(approve|reject)", roles="risk_owner"),  # humans only, risk owners only
    ],
    "mcp-erp": [_r("*", r"/mcp(/.*)?", "investigator doc-auditor")],
    "mcp-graph": [_r("*", r"/mcp(/.*)?", "investigator graph-analyst")],
    "mcp-knowledge": [_r("*", r"/mcp(/.*)?", "investigator doc-auditor")],
    "investigator": [_r("*", r".*", "gateway")],  # A2A JSON-RPC
    "graph-analyst": [_r("*", r".*", "investigator")],
    "doc-auditor": [_r("*", r".*", "investigator")],
}


def find_rule(service: str, method: str, path: str) -> Rule | None:
    return next((r for r in POLICY.get(service, []) if r.matches(method, path)), None)


def is_open(path: str) -> bool:
    return path.startswith(OPEN_PATHS)


# ── keys ─────────────────────────────────────────────────────────────────────
@lru_cache(maxsize=64)
def _load_private(pem_or_path: str):
    text = pem_or_path.strip()
    if not text.startswith("-----") and Path(text).is_file():
        text = Path(text).read_text()
    return serialization.load_pem_private_key(text.encode(), password=None)


def _public_pem(value: str) -> str:
    value = value.strip()
    if not value.startswith("-----") and Path(value).is_file():
        return Path(value).read_text()
    return value


def generate_keypair() -> tuple[str, str]:
    key = Ed25519PrivateKey.generate()
    priv = key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()).decode()
    pub = key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo).decode()
    return priv, pub


def _json_map(raw: str, what: str) -> dict[str, Any]:
    try:
        out = json.loads(raw) if raw else {}
    except ValueError as exc:
        raise AuthError(500, f"{what} is not valid JSON") from exc
    return out if isinstance(out, dict) else {}


# ── minting (outbound) ──────────────────────────────────────────────────────
_cache: dict[str, tuple[str, float]] = {}
_cache_lock = threading.Lock()


def service_url(name: str, s: Settings | None = None) -> str | None:
    s = s or get_settings()
    return {"gateway": s.GATEWAY_URL, "scoring": s.SCORING_URL, "case": s.CASE_URL, "audit": s.AUDIT_URL, "mcp-erp": s.MCP_ERP_URL, "mcp-graph": s.MCP_GRAPH_URL,
            "mcp-knowledge": s.MCP_KNOWLEDGE_URL, "investigator": s.INVESTIGATOR_URL, "graph-analyst": s.GRAPH_ANALYST_URL, "doc-auditor": s.DOC_AUDITOR_URL}.get(name)


def service_for_url(url: str | httpx.URL, s: Settings | None = None) -> str | None:
    """Which service does this URL belong to? (host + port; the path is irrelevant)"""
    u = httpx.URL(str(url))
    for name in INTERNAL_SERVICES:
        base = service_url(name, s)
        if base:
            b = httpx.URL(base)
            if (b.host, b.port or (443 if b.scheme == "https" else 80)) == (u.host, u.port or (443 if u.scheme == "https" else 80)):
                return name
    return None


def mint_service_token(callee: str | None, s: Settings | None = None) -> str | None:
    """A credential for calling ``callee``, or None when the deployment runs without service auth (dev only)."""
    s = s or get_settings()
    mode = s.auth_mode
    if mode == "off":
        return None
    if mode == "shared":
        return s.SERVICE_TOKEN
    if not callee:
        raise AuthError(500, "cannot mint a service credential without a callee")
    now = time.time()
    with _cache_lock:
        hit = _cache.get(f"{mode}:{s.SERVICE_NAME}:{callee}")
        if hit and hit[1] - now > 15:
            return hit[0]
    if mode == "jwt":
        if not s.SERVICE_NAME or not s.SERVICE_PRIVATE_KEY:
            raise AuthError(500, "SERVICE_NAME and SERVICE_PRIVATE_KEY are required to call other services (AUTH_MODE=jwt)")
        tok = jwt.encode({"iss": s.SERVICE_NAME, "sub": s.SERVICE_NAME, "aud": callee, "iat": int(now), "exp": int(now) + TOKEN_TTL, "jti": uuid.uuid4().hex},
                         _load_private(s.SERVICE_PRIVATE_KEY), algorithm="EdDSA")
        exp = now + TOKEN_TTL
    else:  # oidc: a Google-signed ID token for this workload's service account, audience = the callee's URL (what Cloud Run IAM checks)
        url = service_url(callee, s)
        if not url:
            raise AuthError(500, f"no URL configured for service {callee}")
        tok = _fetch_google_id_token(url.split("/mcp")[0].rstrip("/"))
        exp = now + 3000
    with _cache_lock:
        _cache[f"{mode}:{s.SERVICE_NAME}:{callee}"] = (tok, exp)
    return tok


def _fetch_google_id_token(audience: str) -> str:  # pragma: no cover - needs GCP metadata; replaced in tests
    import google.auth.transport.requests
    from google.oauth2 import id_token
    return id_token.fetch_id_token(google.auth.transport.requests.Request(), audience)


class ServiceAuth(httpx.Auth):
    """httpx auth hook: mints a fresh credential per request for whichever service the URL points at, so no long-lived secret sits in a header."""

    def auth_flow(self, request: httpx.Request):
        callee = service_for_url(request.url)
        tok = mint_service_token(callee) if (callee or get_settings().auth_mode == "shared") else None
        if tok:
            request.headers["Authorization"] = f"Bearer {tok}"
        yield request


def mcp_client_factory():
    """Factory for the MCP SDK's HTTP client (it uses the httpx2 line): same per-request credential."""
    import httpx2

    class _Auth(httpx2.Auth):
        def auth_flow(self, request):
            callee = service_for_url(str(request.url))
            tok = mint_service_token(callee) if callee else None
            if tok:
                request.headers["Authorization"] = f"Bearer {tok}"
            yield request

    def factory(headers=None, timeout=None, auth=None):
        return httpx2.AsyncClient(headers=headers, timeout=timeout or httpx2.Timeout(30.0, read=300.0), auth=_Auth(), follow_redirects=True)
    return factory


# ── verification (inbound) ──────────────────────────────────────────────────
def verify_service(token: str, callee: str, s: Settings) -> Principal:
    mode = s.auth_mode
    if mode in ("off",):
        return Principal("service", DEV)
    if mode == "shared":
        import hmac
        if not hmac.compare_digest(token.encode(), s.SERVICE_TOKEN.encode()):
            raise AuthError(401, "invalid token")
        return Principal("service", DEV)
    if mode == "jwt":
        try:
            iss = jwt.decode(token, options={"verify_signature": False}).get("iss")
            pub = _json_map(s.SERVICE_PUBLIC_KEYS_JSON, "SERVICE_PUBLIC_KEYS_JSON").get(iss)
            if not isinstance(iss, str) or not pub:
                raise AuthError(401, "unknown token issuer")
            claims = jwt.decode(token, _public_pem(pub), algorithms=JWT_ALGS_SERVICE, audience=callee, issuer=iss, leeway=5,
                                options={"require": ["exp", "iat", "aud", "iss", "jti"]})
        except AuthError:
            raise
        except jwt.ExpiredSignatureError:
            raise AuthError(401, "token expired") from None
        except jwt.InvalidAudienceError:
            raise AuthError(401, "token was issued for a different service") from None
        except jwt.PyJWTError as exc:
            raise AuthError(401, f"invalid token: {type(exc).__name__}") from None
        if claims["exp"] - claims["iat"] > MAX_SERVICE_TOKEN_LIFETIME:
            raise AuthError(401, "token lifetime too long")
        if iss not in ALL_SERVICES:
            raise AuthError(401, "unknown service identity")
        return Principal("service", iss)
    # oidc
    try:
        claims = _verify_google_token(token, (service_url(callee, s) or "").split("/mcp")[0].rstrip("/"))
    except Exception as exc:  # noqa: BLE001  any verification failure is a 401, whatever the library raised
        raise AuthError(401, f"invalid token: {type(exc).__name__}") from None
    accounts = {v: k for k, v in _json_map(s.SERVICE_ACCOUNTS_JSON, "SERVICE_ACCOUNTS_JSON").items()}
    email = claims.get("email")
    if not email or not claims.get("email_verified", True) or email not in accounts:
        raise AuthError(401, "token is not from a registered service account")
    return Principal("service", accounts[email])


def _verify_google_token(token: str, audience: str) -> dict[str, Any]:  # pragma: no cover - needs Google certs; replaced in tests
    import google.auth.transport.requests
    from google.oauth2 import id_token
    return id_token.verify_oauth2_token(token, google.auth.transport.requests.Request(), audience=audience)


def _verify_iap(token: str, audience: str) -> dict[str, Any]:  # pragma: no cover - needs Google certs; replaced in tests
    import google.auth.transport.requests
    from google.oauth2 import id_token
    return id_token.verify_token(token, google.auth.transport.requests.Request(), audience=audience, certs_url=IAP_CERTS_URL)


def _roles_for(identity: str, claim_roles: Any, s: Settings) -> frozenset[str]:
    mapped = _json_map(s.OPERATOR_ROLES_JSON, "OPERATOR_ROLES_JSON").get(identity)
    raw = mapped if mapped is not None else (claim_roles if isinstance(claim_roles, list) else [])
    return frozenset(r for r in raw if r in ROLES)


def verify_operator(headers: dict[bytes, bytes], s: Settings) -> Principal | None:
    """The authenticated human behind a console request, or None if no operator credential was presented."""
    mode = s.OPERATOR_AUTH
    if mode == "dev":
        if s.ENV != "dev":
            raise AuthError(500, "OPERATOR_AUTH=dev is only available with ENV=dev")
        who = headers.get(b"x-operator-id", b"").decode() or "dev.operator"
        roles = headers.get(b"x-operator-roles", b"").decode()
        return Principal("operator", who, frozenset(r for r in (roles.split(",") if roles else ROLES) if r in ROLES))
    if mode == "iap":
        tok = headers.get(b"x-goog-iap-jwt-assertion", b"").decode()
        if not tok:
            return None
        try:
            claims = _verify_iap(tok, s.IAP_AUDIENCE)
        except Exception as exc:  # noqa: BLE001
            raise AuthError(401, f"invalid operator credential: {type(exc).__name__}") from None
        ident = claims.get("email") or claims.get("sub")
        if not ident:
            raise AuthError(401, "operator credential carries no identity")
        return Principal("operator", ident, _roles_for(ident, claims.get("roles"), s))
    auth = headers.get(b"authorization", b"").decode()  # jwt
    if not auth.lower().startswith("bearer "):
        return None
    try:
        claims = jwt.decode(auth[7:], _public_pem(s.OPERATOR_PUBLIC_KEY), algorithms=JWT_ALGS_OPERATOR, audience=s.OPERATOR_AUDIENCE, issuer=s.OPERATOR_ISSUER,
                            leeway=5, options={"require": ["exp", "iat", "aud", "iss", "sub"]})
    except jwt.ExpiredSignatureError:
        raise AuthError(401, "operator credential expired") from None
    except jwt.PyJWTError as exc:
        raise AuthError(401, f"invalid operator credential: {type(exc).__name__}") from None
    ident = claims.get("email") or claims["sub"]
    return Principal("operator", ident, _roles_for(ident, claims.get("roles"), s))


def peek_issuer(token: str) -> str | None:
    try:
        iss = jwt.decode(token, options={"verify_signature": False}).get("iss")
        return iss if isinstance(iss, str) else None
    except jwt.PyJWTError:
        return None


# ── the gate ─────────────────────────────────────────────────────────────────
class IdentityMiddleware:
    """Pure-ASGI authentication + authorisation for one service. Fail closed: no credential → 401; unknown route, wrong service or missing role → 403."""

    def __init__(self, app: Callable, service: str):
        self.app, self.service = app, service

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http" or is_open(scope.get("path", "")):
            await self.app(scope, receive, send)
            return
        try:
            scope["principal"] = self._authorise(scope)
        except AuthError as e:
            log.warning("auth_denied", service=self.service, path=scope.get("path"), status=e.status, reason=e.detail)
            await JSONResponse({"detail": e.detail if e.status != 500 else "authentication is misconfigured"}, status_code=e.status)(scope, receive, send)
            return
        await self.app(scope, receive, send)

    def _authorise(self, scope: dict) -> Principal:
        s = get_settings()
        method, path = scope.get("method", "GET"), scope["path"]
        headers = dict(scope.get("headers") or [])
        rule = find_rule(self.service, method, path)
        bearer = headers.get(b"authorization", b"").decode()
        token = bearer[7:] if bearer.lower().startswith("bearer ") else ""
        mode = s.auth_mode
        service_p: Principal | None = None
        operator_p: Principal | None = None
        first_error: AuthError | None = None
        # service credential (a jwt-mode token whose issuer is not a service may be an operator token; it is tried below)
        if mode == "off":
            service_p = Principal("service", DEV)
        elif token and not (mode == "jwt" and peek_issuer(token) not in ALL_SERVICES):
            try:
                service_p = verify_service(token, self.service, s)
            except AuthError as exc:
                first_error = exc
        # operator credential, only on routes that accept operators
        if rule is None or rule.roles:
            try:
                operator_p = verify_operator(headers, s)
            except AuthError as exc:
                first_error = first_error or exc
        candidates = [p for p in (operator_p, service_p) if p is not None]  # a human credential outranks the dev wildcard service identity
        if not candidates:
            raise first_error or AuthError(401, "authentication required")
        if rule is None:
            raise AuthError(403, "no access policy for this route")
        for p in candidates:
            if p.is_service and rule.services and (p.id == DEV or p.id in rule.services):
                return p
            if not p.is_service and p.roles & rule.roles:
                return p
        who = candidates[0]
        raise AuthError(403, f"service '{who.id}' may not call this route" if who.is_service else "operator role does not permit this action")


def principal_of(request) -> Principal:
    p = request.scope.get("principal")
    if p is None:  # defence in depth: a route reached without passing the gate
        raise AuthError(401, "authentication required")
    return p


def validate_runtime(service: str, s: Settings | None = None) -> None:
    """Called at service start-up: refuse to run half-configured, and say loudly when running unauthenticated (dev only)."""
    s = s or get_settings()
    if s.auth_mode in ("off", "shared"):
        log.warning("auth_weak", service=service, mode=s.auth_mode, detail="development mode: service calls are not authenticated per service; never use outside ENV=dev")
    elif s.auth_mode == "jwt":
        callers = {"gateway", "case", "investigator", "graph-analyst", "doc-auditor"}
        if service in callers and (s.SERVICE_NAME != service or not s.SERVICE_PRIVATE_KEY):
            raise RuntimeError(f"{service}: AUTH_MODE=jwt needs SERVICE_NAME={service} and SERVICE_PRIVATE_KEY")


if __name__ == "__main__":  # python -m p2p.common.identity gen-keys DIR  → DIR/<service>.key + DIR/public-keys.json (local/staging bootstrap)
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "gen-keys":
        out = Path(sys.argv[2])
        out.mkdir(parents=True, exist_ok=True)
        pubs = {}
        for name in ALL_SERVICES:
            priv, pub = generate_keypair()
            (out / f"{name}.key").write_text(priv)
            (out / f"{name}.key").chmod(0o600)
            pubs[name] = pub
        (out / "public-keys.json").write_text(json.dumps(pubs, indent=2))
        print(f"wrote {len(pubs)} service keys to {out} (private keys are 0600; distribute only public-keys.json)")
    else:
        sys.exit("usage: python -m p2p.common.identity gen-keys DIR")
