"""Issue #3: fail-closed service identity, per-route access control, authenticated operator roles. No credential, a bad credential, or the wrong
identity never reaches a handler; the actor of a human decision is the verified operator, never a field in the body."""
from __future__ import annotations

import json
import re
import time
import uuid

import httpx
import jwt
import pytest
from fastapi.testclient import TestClient

from p2p.common import identity
from p2p.common.config import Settings, reset_settings_cache
from p2p.common.identity import (
    ALL_SERVICES,
    INTERNAL_SERVICES,
    POLICY,
    IdentityMiddleware,
    ServiceAuth,
    find_rule,
    generate_keypair,
    is_open,
    mint_service_token,
)

OPERATOR_ISS, OPERATOR_AUD = "https://idp.example", "p2p-console"
PROD = {"AUDIT_SINK": "gcs", "AUDIT_GCS_BUCKET": "b"}


# ── fixtures ────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture(scope="module")
def keys():
    pairs = {name: generate_keypair() for name in ALL_SERVICES}
    op_priv, op_pub = generate_keypair()
    rogue_priv, _ = generate_keypair()  # a key nobody registered
    return {"priv": {n: p[0] for n, p in pairs.items()}, "pub": {n: p[1] for n, p in pairs.items()}, "op_priv": op_priv, "op_pub": op_pub, "rogue": rogue_priv}


@pytest.fixture()
def jwt_env(monkeypatch, keys, tmp_path):
    monkeypatch.setenv("AUTH_MODE", "jwt")
    monkeypatch.setenv("SERVICE_PUBLIC_KEYS_JSON", json.dumps(keys["pub"]))
    monkeypatch.setenv("OPERATOR_AUTH", "jwt")
    monkeypatch.setenv("OPERATOR_PUBLIC_KEY", keys["op_pub"])
    monkeypatch.setenv("OPERATOR_ISSUER", OPERATOR_ISS)
    monkeypatch.setenv("OPERATOR_AUDIENCE", OPERATOR_AUD)
    monkeypatch.setenv("SERVICE_TOKEN", "")
    monkeypatch.setenv("AUDIT_OUTBOX_INTERVAL_SEC", "3600")
    monkeypatch.setenv("CASE_DB_URL", f"sqlite:///{tmp_path}/c.sqlite")
    monkeypatch.setenv("DECISION_DB_URL", f"sqlite:///{tmp_path}/d.sqlite")
    identity._cache.clear()
    reset_settings_cache()
    yield
    identity._cache.clear()
    reset_settings_cache()


def svc_token(keys, iss: str, aud: str, *, ttl: int = 60, key: str | None = None, iat_offset: int = 0, jti: bool = True, extra: dict | None = None) -> str:
    now = int(time.time()) + iat_offset
    claims = {"iss": iss, "sub": iss, "aud": aud, "iat": now, "exp": now + ttl, **({"jti": uuid.uuid4().hex} if jti else {}), **(extra or {})}
    return jwt.encode(claims, key or keys["priv"][iss], algorithm="EdDSA")


def op_token(keys, who: str = "alice@corp.com", roles: list[str] | None = None, *, ttl: int = 600, iss: str = OPERATOR_ISS, aud: str = OPERATOR_AUD, key: str | None = None) -> str:
    now = int(time.time())
    return jwt.encode({"iss": iss, "aud": aud, "sub": who, "email": who, "iat": now, "exp": now + ttl, "roles": roles or []}, key or keys["op_priv"], algorithm="EdDSA")


def bearer(t: str) -> dict:
    return {"Authorization": f"Bearer {t}"}


async def _echo(scope, receive, send):
    if scope["type"] != "http":
        return
    p = scope.get("principal")
    body = json.dumps({"id": p.id, "kind": p.kind, "roles": sorted(p.roles)} if p else {"open": True}).encode()
    await send({"type": "http.response.start", "status": 200, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


def gate(service: str) -> TestClient:
    return TestClient(IdentityMiddleware(_echo, service))


# ── configuration guard ─────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("env", ["staging", "prod"])
def test_shared_environments_refuse_to_start_without_real_authentication(env):
    with pytest.raises(ValueError, match="SERVICE_TOKEN is empty"):
        Settings(ENV=env, **PROD)  # auth disabled
    for placeholder in ("changeme", "dev-token", "SECRET", "s3cret"):
        with pytest.raises(ValueError, match="development placeholder"):
            Settings(ENV=env, SERVICE_TOKEN=placeholder, **PROD)
    with pytest.raises(ValueError, match="AUTH_MODE must be jwt or oidc"):
        Settings(ENV=env, SERVICE_TOKEN="x" * 40, **PROD)  # a strong shared secret is still one secret for every service
    with pytest.raises(ValueError, match="OPERATOR_AUTH must be jwt or iap"):
        Settings(ENV=env, AUTH_MODE="jwt", SERVICE_PUBLIC_KEYS_JSON="{}", **PROD)
    with pytest.raises(ValueError, match="SERVICE_TOKEN must not be set"):
        Settings(ENV=env, AUTH_MODE="jwt", SERVICE_PUBLIC_KEYS_JSON="{}", SERVICE_TOKEN="x" * 40, OPERATOR_AUTH="iap", IAP_AUDIENCE="a", **PROD)
    with pytest.raises(ValueError, match="requires SERVICE_PUBLIC_KEYS_JSON"):
        Settings(ENV=env, AUTH_MODE="jwt", OPERATOR_AUTH="iap", IAP_AUDIENCE="a", **PROD)
    with pytest.raises(ValueError, match="requires SERVICE_ACCOUNTS_JSON"):
        Settings(ENV=env, AUTH_MODE="oidc", OPERATOR_AUTH="iap", IAP_AUDIENCE="a", **PROD)
    with pytest.raises(ValueError, match="requires IAP_AUDIENCE"):
        Settings(ENV=env, AUTH_MODE="oidc", SERVICE_ACCOUNTS_JSON="{}", OPERATOR_AUTH="iap", **PROD)
    ok = Settings(ENV=env, AUTH_MODE="oidc", SERVICE_ACCOUNTS_JSON='{"gateway":"g@x"}', OPERATOR_AUTH="iap", IAP_AUDIENCE="a", **PROD)
    assert ok.auth_mode == "oidc"


def test_development_modes_exist_but_only_in_dev():
    assert Settings(ENV="dev").auth_mode == "off" and Settings(ENV="dev", SERVICE_TOKEN="t").auth_mode == "shared"
    assert Settings(ENV="dev", AUTH_MODE="shared", SERVICE_TOKEN="changeme").auth_mode == "shared"  # local only
    with pytest.raises(identity.AuthError):  # even if a dev operator header reaches a non-dev deployment, it is never honoured
        identity.verify_operator({}, Settings.model_construct(ENV="prod", OPERATOR_AUTH="dev"))


def test_jwt_runtime_requires_own_key_for_services_that_call_others(jwt_env, monkeypatch):
    with pytest.raises(RuntimeError, match="SERVICE_PRIVATE_KEY"):
        identity.validate_runtime("gateway")
    identity.validate_runtime("audit")  # callee-only: needs no private key at all


# ── every route of every service is gated ────────────────────────────────────────────────────────
def _routes(app):
    for r in app.routes:
        if getattr(r, "methods", None) and not is_open(r.path):
            for m in r.methods - {"HEAD", "OPTIONS"}:
                yield m, re.sub(r"\{[^}]+\}", "7", r.path)


def _apps():
    from p2p.services.audit.app import app as audit
    from p2p.services.case.app import app as case
    from p2p.services.gateway.app import app as gateway
    from p2p.services.scoring.app import app as scoring
    return {"gateway": gateway, "scoring": scoring, "case": case, "audit": audit}


def test_every_real_route_has_an_access_rule_and_rejects_anonymous_callers(jwt_env, keys):
    for service, app in _apps().items():
        c = TestClient(IdentityMiddleware(app, service), raise_server_exceptions=False)
        for method, path in _routes(app):
            if path in ("/openapi.json", "/docs", "/docs/oauth2-redirect", "/redoc"):
                assert c.request(method, path).status_code == 401  # API docs are not a public surface either
                continue
            assert find_rule(service, method, path) is not None, f"{service} {method} {path} has no access rule (would be denied to everyone)"
            assert c.request(method, path).status_code == 401, f"{service} {method} {path} answered an anonymous caller"
            assert c.request(method, path, headers=bearer("not-a-token")).status_code == 401
            # a perfectly valid token for some OTHER service's audience is also refused at this one
            wrong = svc_token(keys, "gateway", "scoring" if service != "scoring" else "audit")
            assert c.request(method, path, headers=bearer(wrong)).status_code == 401


def test_policy_names_only_known_services_and_roles():
    for service, rules in POLICY.items():
        assert service in INTERNAL_SERVICES
        for r in rules:
            assert r.services <= set(ALL_SERVICES) and r.roles <= set(identity.ROLES) and (r.services or r.roles)


# ── service tokens: expired, forged, wrong audience, replayed identity ───────────────────────────
def test_bad_service_credentials_are_rejected_everywhere(jwt_env, keys):
    c = gate("audit")
    url = ("POST", "/v1/entries")
    good = svc_token(keys, "gateway", "audit")
    assert c.request(*url, headers=bearer(good)).json()["id"] == "gateway"
    cases = {
        "expired": svc_token(keys, "gateway", "audit", ttl=-120),
        "wrong audience": svc_token(keys, "gateway", "case"),
        "forged signature (unregistered key)": svc_token(keys, "gateway", "audit", key=keys["rogue"]),
        "signed with another service's key": svc_token(keys, "gateway", "audit", key=keys["priv"]["scoring"]),
        "unknown issuer": jwt.encode({"iss": "mallory", "aud": "audit", "iat": int(time.time()), "exp": int(time.time()) + 60, "jti": "x"}, keys["rogue"], algorithm="EdDSA"),
        "no jti": svc_token(keys, "gateway", "audit", jti=False),
        "lifetime too long": svc_token(keys, "gateway", "audit", ttl=3600),
        "alg none": jwt.encode({"iss": "gateway", "aud": "audit", "iat": int(time.time()), "exp": int(time.time()) + 60, "jti": "x"}, key=None, algorithm="none"),
        "HS256 with a public key as secret": jwt.encode({"iss": "gateway", "aud": "audit", "iat": int(time.time()), "exp": int(time.time()) + 60, "jti": "x"}, "secret" * 8, algorithm="HS256"),
        "garbage": "a.b.c",
    }
    for why, tok in cases.items():
        assert c.request(*url, headers=bearer(tok)).status_code == 401, why
    assert c.request(*url).status_code == 401
    assert c.get("/health").status_code == 200  # probes stay open


def test_a_compromised_service_cannot_reach_unrelated_apis_or_write_the_ledger(jwt_env, keys):
    def call(callee, caller, method, path):
        return gate(callee).request(method, path, headers=bearer(svc_token(keys, caller, callee))).status_code
    allowed = [("audit", "gateway", "POST", "/v1/entries"), ("audit", "case", "POST", "/v1/entries"), ("case", "gateway", "POST", "/v1/cases"),
               ("case", "gateway", "PUT", "/v1/cases/C-1/dossier"), ("scoring", "gateway", "POST", "/v1/score"), ("gateway", "erp", "POST", "/v1/evaluate"),
               ("mcp-erp", "investigator", "POST", "/mcp"), ("mcp-erp", "doc-auditor", "POST", "/mcp/"), ("mcp-graph", "graph-analyst", "POST", "/mcp"),
               ("mcp-knowledge", "doc-auditor", "POST", "/mcp"), ("investigator", "gateway", "POST", "/"), ("graph-analyst", "investigator", "POST", "/")]
    for callee, caller, m, p in allowed:
        assert call(callee, caller, m, p) == 200, (caller, callee, p)
    denied = [
        ("audit", "scoring", "POST", "/v1/entries"), ("audit", "investigator", "POST", "/v1/entries"), ("audit", "erp", "POST", "/v1/entries"),
        ("audit", "mcp-erp", "POST", "/v1/entries"), ("audit", "ops", "POST", "/v1/entries"),  # even operations tooling cannot write to the ledger
        ("case", "scoring", "POST", "/v1/cases"), ("case", "investigator", "PUT", "/v1/cases/C-1/dossier"), ("case", "audit", "POST", "/v1/cases"),
        ("case", "gateway", "POST", "/v1/cases/C-1/disposition"),  # a service cannot make a human decision
        ("scoring", "case", "POST", "/v1/score"), ("scoring", "investigator", "POST", "/v1/score"),
        ("gateway", "investigator", "POST", "/v1/evaluate"), ("gateway", "erp", "POST", "/v1/audit/outbox/drain"),
        ("mcp-erp", "graph-analyst", "POST", "/mcp"), ("mcp-graph", "doc-auditor", "POST", "/mcp"), ("mcp-knowledge", "graph-analyst", "POST", "/mcp"),
        ("mcp-erp", "gateway", "POST", "/mcp"), ("investigator", "case", "POST", "/"), ("graph-analyst", "gateway", "POST", "/"),
        ("doc-auditor", "gateway", "POST", "/"),
    ]
    for callee, caller, m, p in denied:
        assert call(callee, caller, m, p) == 403, (caller, callee, p)
    assert call("audit", "gateway", "DELETE", "/v1/entries/3") == 403  # no rule for the verb: denied, not 404
    assert call("case", "gateway", "GET", "/v1/not-a-route") == 403


# ── minting / transport ──────────────────────────────────────────────────────────────────────────
def test_minted_tokens_are_short_lived_audience_bound_and_never_sent_to_strangers(jwt_env, keys, monkeypatch):
    monkeypatch.setenv("SERVICE_NAME", "gateway")
    monkeypatch.setenv("SERVICE_PRIVATE_KEY", keys["priv"]["gateway"])
    monkeypatch.setenv("AUDIT_URL", "http://audit.internal:8103")
    monkeypatch.setenv("CASE_URL", "http://case.internal:8102")
    reset_settings_cache()
    tok = mint_service_token("audit")
    claims = jwt.decode(tok, options={"verify_signature": False})
    assert claims["iss"] == "gateway" and claims["aud"] == "audit" and 0 < claims["exp"] - claims["iat"] <= 120 and claims["jti"]
    assert gate("audit").post("/v1/entries", headers=bearer(tok)).status_code == 200
    assert gate("case").post("/v1/cases", headers=bearer(tok)).status_code == 401  # the audit token is useless anywhere else
    assert mint_service_token("audit") == tok  # cached while fresh
    seen: list[httpx.Request] = []

    def handler(req):
        seen.append(req)
        return httpx.Response(200)
    client = httpx.Client(transport=httpx.MockTransport(handler), auth=ServiceAuth())
    client.post("http://audit.internal:8103/v1/entries")
    client.post("http://case.internal:8102/v1/cases")
    client.post("http://evil.example/steal")
    auds = [jwt.decode(r.headers["authorization"][7:], options={"verify_signature": False})["aud"] if "authorization" in r.headers else None for r in seen]
    assert auds == ["audit", "case", None]  # per-callee audience; nothing sent to an unknown host


def test_service_cannot_mint_without_its_own_key(jwt_env, monkeypatch):
    monkeypatch.setenv("SERVICE_NAME", "")
    reset_settings_cache()
    with pytest.raises(identity.AuthError):
        mint_service_token("audit")


def test_oidc_mode_binds_service_accounts_and_audience(monkeypatch):
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("SERVICE_ACCOUNTS_JSON", json.dumps({"gateway": "gw@p.iam.gserviceaccount.com", "case": "case@p.iam.gserviceaccount.com"}))
    monkeypatch.setenv("AUDIT_URL", "https://audit-abc.a.run.app")
    monkeypatch.setenv("SERVICE_NAME", "gateway")
    reset_settings_cache()
    identity._cache.clear()
    audiences = []
    monkeypatch.setattr(identity, "_fetch_google_id_token", lambda aud: audiences.append(aud) or "google-id-token")
    assert mint_service_token("audit") == "google-id-token" and audiences == ["https://audit-abc.a.run.app"]  # Cloud Run audience = the callee's URL
    claims = {"email": "gw@p.iam.gserviceaccount.com", "email_verified": True}
    verified = []
    monkeypatch.setattr(identity, "_verify_google_token", lambda tok, aud: verified.append(aud) or claims)
    c = gate("audit")
    assert c.post("/v1/entries", headers=bearer("google-id-token")).json()["id"] == "gateway" and verified == ["https://audit-abc.a.run.app"]
    claims["email"] = "case@p.iam.gserviceaccount.com"
    assert c.post("/v1/entries", headers=bearer("t")).json()["id"] == "case"
    claims["email"] = "scoring@p.iam.gserviceaccount.com"  # a real Google token, but not a registered service account
    assert c.post("/v1/entries", headers=bearer("t")).status_code == 401
    claims.update(email="gw@p.iam.gserviceaccount.com", email_verified=False)
    assert c.post("/v1/entries", headers=bearer("t")).status_code == 401
    monkeypatch.setattr(identity, "_verify_google_token", lambda tok, aud: (_ for _ in ()).throw(ValueError("expired")))
    assert c.post("/v1/entries", headers=bearer("t")).status_code == 401
    reset_settings_cache()


# ── operators ───────────────────────────────────────────────────────────────────────────────────
def test_operator_credentials_are_validated(jwt_env, keys):
    c = gate("case")
    roles = ["investigator"]
    assert c.get("/v1/cases").status_code == 401
    ok = c.get("/v1/cases", headers=bearer(op_token(keys, roles=roles)))
    assert ok.status_code == 200 and ok.json() == {"id": "alice@corp.com", "kind": "operator", "roles": ["investigator"]}
    bad = {"expired": op_token(keys, roles=roles, ttl=-120), "wrong audience": op_token(keys, roles=roles, aud="other"), "wrong issuer": op_token(keys, roles=roles, iss="https://evil"),
           "forged": op_token(keys, roles=roles, key=keys["rogue"]), "garbage": "x.y.z"}
    for why, tok in bad.items():
        assert c.get("/v1/cases", headers=bearer(tok)).status_code == 401, why
    assert c.get("/v1/cases", headers=bearer(op_token(keys, roles=["superuser"]))).status_code == 403  # unknown roles grant nothing
    assert c.get("/v1/cases", headers=bearer(op_token(keys, roles=[]))).status_code == 403
    # a service credential is not an operator credential, and an operator token is not a service credential
    assert c.get("/v1/cases", headers=bearer(svc_token(keys, "gateway", "case"))).status_code == 403
    assert gate("audit").post("/v1/entries", headers=bearer(op_token(keys, roles=["administrator"]))).status_code in (401, 403)  # humans never write the ledger


def test_role_matrix_for_console_actions(jwt_env, keys):
    c = gate("case")

    def code(method, path, roles):
        return c.request(method, path, headers=bearer(op_token(keys, roles=roles))).status_code
    for role in identity.ROLES:
        assert code("GET", "/v1/cases", [role]) == 200 and code("GET", "/", [role]) == 200 and code("GET", "/v1/metrics", [role]) == 200
    assert code("POST", "/v1/cases/C-1/disposition", ["analyst"]) == 403 and code("POST", "/v1/cases/C-1/disposition", ["auditor"]) == 403
    assert code("POST", "/v1/cases/C-1/disposition", ["investigator"]) == 200 and code("POST", "/v1/cases/C-1/disposition", ["approver"]) == 200
    assert code("GET", "/v1/audit/outbox", ["analyst"]) == 403 and code("GET", "/v1/audit/outbox", ["auditor"]) == 200
    assert code("POST", "/v1/audit/outbox/drain", ["auditor"]) == 403 and code("POST", "/v1/audit/outbox/drain", ["administrator"]) == 200
    assert code("POST", "/v1/cases", ["administrator"]) in (401, 403) and code("PUT", "/v1/cases/C-1/dossier", ["approver"]) in (401, 403)  # the gateway's job, not a human's


def test_iap_operator_identity_and_role_mapping(monkeypatch):
    monkeypatch.setenv("OPERATOR_AUTH", "iap")
    monkeypatch.setenv("IAP_AUDIENCE", "/projects/1/global/backendServices/2")
    monkeypatch.setenv("OPERATOR_ROLES_JSON", json.dumps({"alice@corp.com": ["approver"], "bob@corp.com": ["analyst"]}))
    monkeypatch.setenv("AUTH_MODE", "oidc")
    monkeypatch.setenv("SERVICE_ACCOUNTS_JSON", '{"gateway": "gw@x"}')
    reset_settings_cache()
    seen = []
    monkeypatch.setattr(identity, "_verify_iap", lambda tok, aud: seen.append(aud) or {"email": tok})
    c = gate("case")
    assert c.get("/v1/cases").status_code == 401
    r = c.get("/v1/cases", headers={"X-Goog-IAP-JWT-Assertion": "alice@corp.com"})
    assert r.json() == {"id": "alice@corp.com", "kind": "operator", "roles": ["approver"]} and seen == ["/projects/1/global/backendServices/2"]
    assert c.post("/v1/cases/C-1/disposition", headers={"X-Goog-IAP-JWT-Assertion": "bob@corp.com"}).status_code == 403  # analyst role only
    assert c.get("/v1/cases", headers={"X-Goog-IAP-JWT-Assertion": "stranger@corp.com"}).status_code == 403  # authenticated but not mapped to any role
    monkeypatch.setattr(identity, "_verify_iap", lambda tok, aud: (_ for _ in ()).throw(ValueError("bad signature")))
    assert c.get("/v1/cases", headers={"X-Goog-IAP-JWT-Assertion": "alice@corp.com"}).status_code == 401
    reset_settings_cache()


# ── case service end to end: the actor is the authenticated operator ─────────────────────────────
@pytest.fixture()
def case_jwt(jwt_env, keys, engine, by_type, monkeypatch):
    monkeypatch.setenv("AUDIT_URL", "http://127.0.0.1:1")  # ledger unreachable: dispositions stay AUDIT_PENDING, which is enough to inspect the actor
    monkeypatch.setenv("SERVICE_NAME", "case")
    monkeypatch.setenv("SERVICE_PRIVATE_KEY", keys["priv"]["case"])
    reset_settings_cache()
    from p2p.common.models import (
        Action,
        CaseDossier,
        GraphFindings,
        RiskAssessment,
        RiskClass,
        TransactionIdentifiers,
    )
    from p2p.services.case.app import app
    sc = engine.score(by_type["SHELL_VENDOR"][4])
    with TestClient(app) as c:
        svc = bearer(svc_token(keys, "gateway", "case"))
        case = c.post("/v1/cases", json={"invoice_id": sc.invoice_id, "vendor_id": sc.vendor_id, "amount": sc.amount, "scoring": sc.model_dump(mode="json")}, headers=svc).json()
        d = CaseDossier(case_id=case["case_id"], timestamp="2026-01-01T00:00:00Z", transaction_identifiers=TransactionIdentifiers(invoice_id=sc.invoice_id, vendor_id=sc.vendor_id),
                        risk_assessment=RiskAssessment(composite_risk_score=0.9, classification=RiskClass.HIGH), graph_findings=GraphFindings(), agent_narrative="n",
                        recommended_action=Action.HOLD_PAYMENT)
        assert c.put(f"/v1/cases/{case['case_id']}/dossier", json=d.model_dump(mode="json", by_alias=True), headers=svc).status_code == 200
        yield c, case["case_id"], app


def test_analyst_id_in_the_body_cannot_spoof_the_actor(case_jwt, keys):
    c, cid, app = case_jwt
    alice = bearer(op_token(keys, "alice@corp.com", ["investigator"]))
    url = f"/v1/cases/{cid}/disposition"
    assert c.post(url, json={"decision": "FALSE_POSITIVE", "analyst_id": "bob@corp.com", "rationale": "r"}, headers=alice).status_code == 403
    assert c.get(f"/v1/cases/{cid}", headers=alice).json()["status"] == "PENDING_REVIEW"  # nothing was recorded
    r = c.post(url, json={"decision": "FALSE_POSITIVE", "rationale": "r"}, headers=alice)
    assert r.status_code == 202 and r.json()["analyst_id"] == "alice@corp.com"
    ev = app.state.outbox.get(f"HUMAN_DISPOSITION:{cid}")
    assert ev["actor"] == "alice@corp.com"  # the audit actor is the verified principal
    assert c.post(url, json={"decision": "FALSE_POSITIVE", "analyst_id": "alice@corp.com", "rationale": "r"}, headers=alice).status_code == 202  # matching is fine


def test_overriding_a_recommendation_needs_the_approver_role(case_jwt, keys):
    c, cid, _ = case_jwt
    inv = bearer(op_token(keys, "alice@corp.com", ["investigator"]))
    appr = bearer(op_token(keys, "carol@corp.com", ["approver"]))
    body = {"decision": "OVERRIDDEN", "rationale": "business exception", "accepted_recommendation": False}
    assert c.post(f"/v1/cases/{cid}/disposition", json=body, headers=inv).status_code == 403
    r = c.post(f"/v1/cases/{cid}/disposition", json=body, headers=appr)
    assert r.status_code == 202 and r.json()["analyst_id"] == "carol@corp.com"
    assert c.get("/v1/me", headers=appr).json() == {"id": "carol@corp.com", "kind": "operator", "roles": ["approver"]}


def test_console_ships_no_service_credential_and_needs_a_login(case_jwt, keys, monkeypatch):
    c, _, _ = case_jwt
    assert c.get("/").status_code == 401
    page = c.get("/", headers=bearer(op_token(keys, roles=["analyst"])))
    assert page.status_code == 200 and "Investigator console" in page.text
    assert not re.search(r"Bearer|SERVICE_TOKEN|PRIVATE_KEY|Authorization", page.text, re.IGNORECASE)  # nothing for the browser to leak
    assert "analyst_id:" not in page.text  # the browser no longer sends who the actor is


def test_terraform_does_not_grant_public_invocation():
    from pathlib import Path
    tf = (Path(__file__).parents[2] / "deploy" / "terraform" / "main.tf").read_text()
    assert "allUsers" not in tf and "allAuthenticatedUsers" not in tf
    assert "SERVICE_TOKEN" not in tf and "service_token" not in tf  # no shared secret is provisioned any more
    assert 'name  = "AUTH_MODE"' in tf and 'value = "oidc"' in tf and 'name  = "OPERATOR_AUTH"' in tf and 'value = "iap"' in tf
    assert "INGRESS_TRAFFIC_INTERNAL_ONLY" in tf and "google_cloud_run_v2_service_iam_member" in tf
    callers = tf.split("callers = {")[1].split("\n  }")[0]  # mirrors the application's access table
    assert re.search(r'"audit"\s*= \["gateway", "case"\]', callers)  # only the gateway and the case service may write the ledger
