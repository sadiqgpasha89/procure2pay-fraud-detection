"""The same 10 processes with AUTH_MODE=jwt: every REST, MCP and A2A hop carries a short-lived token bound to one caller and one callee,
and each process holds only its own private key. Drives the stack the way the ERP (identity `erp`) and an operator would."""
import json
import socket
import time
import uuid

import httpx
import jwt
import pytest

from p2p.common.config import reset_settings_cache
from p2p.common.identity import ALL_SERVICES, generate_keypair

pytestmark = pytest.mark.e2e
PORTS = {8100: "gateway", 8101: "scoring", 8102: "case", 8103: "audit", 8201: "mcp-erp", 8202: "mcp-graph", 8203: "mcp-knowledge", 8300: "investigator", 8301: "graph-analyst", 8302: "doc-auditor"}


def _busy(p: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", p)) == 0


@pytest.fixture(scope="module")
def keys(tmp_path_factory):
    d = tmp_path_factory.mktemp("keys")
    priv, pub = {}, {}
    for n in ALL_SERVICES:
        priv[n], pub[n] = generate_keypair()
        (d / f"{n}.key").write_text(priv[n])
    op_priv, op_pub = generate_keypair()
    return {"dir": d, "priv": priv, "pub": pub, "op_priv": op_priv, "op_pub": op_pub}


def operator(keys, who: str, roles: list[str]) -> dict:
    now = int(time.time())
    t = jwt.encode({"iss": "https://idp.test", "aud": "p2p-console", "sub": who, "email": who, "iat": now, "exp": now + 600, "roles": roles}, keys["op_priv"], algorithm="EdDSA")
    return {"Authorization": f"Bearer {t}"}


@pytest.fixture(scope="module")
def stack(world, keys):
    for _ in range(40):  # the previous e2e module's stack may still be shutting down
        if not any(_busy(p) for p in PORTS):
            break
        time.sleep(0.5)
    else:
        pytest.skip("a local stack is already running on the service ports")
    import os
    saved = {k: os.environ.get(k) for k in ("AUTH_MODE", "SERVICE_PUBLIC_KEYS_JSON", "SERVICE_KEY_DIR", "SERVICE_TOKEN", "OPERATOR_AUTH", "OPERATOR_PUBLIC_KEY", "OPERATOR_ISSUER", "OPERATOR_AUDIENCE")}
    os.environ.update(AUTH_MODE="jwt", SERVICE_PUBLIC_KEYS_JSON=json.dumps(keys["pub"]), SERVICE_KEY_DIR=str(keys["dir"]), OPERATOR_AUTH="jwt",
                      OPERATOR_PUBLIC_KEY=keys["op_pub"], OPERATOR_ISSUER="https://idp.test", OPERATOR_AUDIENCE="p2p-console")
    os.environ.pop("SERVICE_TOKEN", None)
    reset_settings_cache()
    from p2p import stack as st
    try:
        assert st.up(timeout=120) == 0, "stack failed to become healthy"
        yield
    finally:
        st.down()
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        reset_settings_cache()


def tok(keys, caller: str, port: int, **kw) -> dict:
    now = int(time.time())
    claims = {"iss": caller, "sub": caller, "aud": PORTS[port], "iat": now, "exp": now + kw.pop("ttl", 60), "jti": uuid.uuid4().hex}
    return {"Authorization": "Bearer " + jwt.encode(claims, kw.pop("key", None) or keys["priv"][caller], algorithm="EdDSA")}


def test_every_service_port_rejects_anonymous_and_misbound_credentials(stack, keys):
    for port, name in PORTS.items():
        path = "/mcp" if name.startswith("mcp-") else "/v1/verify" if name == "audit" else "/v1/model" if name == "scoring" else "/v1/cases" if name == "case" else "/v1/pending" if name == "gateway" else "/"
        assert httpx.get(f"http://127.0.0.1:{port}{path}").status_code == 401, name
        assert httpx.get(f"http://127.0.0.1:{port}{path}", headers={"Authorization": "Bearer nope"}).status_code == 401, name
        assert httpx.get(f"http://127.0.0.1:{port}/health").status_code == 200
    expired = tok(keys, "erp", 8100, ttl=-100)
    assert httpx.post("http://127.0.0.1:8100/v1/evaluate", json={"invoice_id": "INV-000001"}, headers=expired).status_code == 401
    wrong_aud = tok(keys, "erp", 8101)  # minted for scoring, presented to the gateway
    assert httpx.post("http://127.0.0.1:8100/v1/evaluate", json={"invoice_id": "INV-000001"}, headers=wrong_aud).status_code == 401


def test_a_compromised_service_cannot_write_the_ledger_or_call_unrelated_services(stack, keys):
    entry = {"event_type": "FORGED", "record_id": "x", "payload": {}}
    for caller in ("scoring", "investigator", "erp", "mcp-erp", "ops"):
        assert httpx.post("http://127.0.0.1:8103/v1/entries", json=entry, headers=tok(keys, caller, 8103)).status_code == 403, caller
    assert httpx.post("http://127.0.0.1:8102/v1/cases", json={}, headers=tok(keys, "erp", 8102)).status_code == 403
    assert httpx.post("http://127.0.0.1:8101/v1/score", json={"invoice_id": "INV-000001"}, headers=tok(keys, "case", 8101)).status_code == 403
    assert httpx.post("http://127.0.0.1:8201/mcp", json={}, headers=tok(keys, "graph-analyst", 8201)).status_code == 403
    assert httpx.post("http://127.0.0.1:8103/v1/entries", json=entry, headers=tok(keys, "gateway", 8103, key=keys["priv"]["scoring"])).status_code == 401  # borrowed key


def test_full_flow_with_signed_tokens_on_every_hop(stack, keys, by_type):
    iid = by_type["SHELL_VENDOR"][0]
    with httpx.Client(timeout=180) as h:
        r = h.post("http://127.0.0.1:8100/v1/evaluate", json={"invoice_id": iid, "wait_for_investigation": True}, headers=tok(keys, "erp", 8100))
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["final_action"] in ("HOLD_PAYMENT", "BLOCK_TRANSACTION") and d["case_id"] and d["dossier"], "gateway→investigator(A2A)→specialists(A2A)→MCP all authenticated"
        # an authenticated operator disposes; the actor is the verified identity, not a body field
        op = operator(keys, "alice@corp.com", ["investigator"])
        assert h.get("http://127.0.0.1:8102/").status_code == 401 and h.get("http://127.0.0.1:8102/", headers=op).status_code == 200  # the console needs a login
        spoof = h.post(f"http://127.0.0.1:8102/v1/cases/{d['case_id']}/disposition", json={"decision": "CONFIRMED_FRAUD", "analyst_id": "bob", "rationale": "x"}, headers=op)
        assert spoof.status_code == 403
        done = h.post(f"http://127.0.0.1:8102/v1/cases/{d['case_id']}/disposition", json={"decision": "CONFIRMED_FRAUD", "rationale": "x"}, headers=op)
        assert done.status_code == 200 and done.json()["analyst_id"] == "alice@corp.com"
        v = h.get("http://127.0.0.1:8103/v1/verify", headers=tok(keys, "ops", 8103)).json()
        assert v["valid"]
        entries = h.get("http://127.0.0.1:8103/v1/entries?limit=500", headers=tok(keys, "ops", 8103)).json()
        disp = [b for b in entries if b["event_type"] == "HUMAN_DISPOSITION" and b["record_id"] == d["case_id"]]
        assert len(disp) == 1 and disp[0]["actor"] == "alice@corp.com"
