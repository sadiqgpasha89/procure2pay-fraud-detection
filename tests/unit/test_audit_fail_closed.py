"""Issue #2: audit is a precondition. No releasable approval and no completed disposition without a durable, verified ledger record;
decision/disposition state and their audit events commit together, and a crash at any point is recovered exactly once."""
from __future__ import annotations

import asyncio
import socket
import threading
import time

import httpx
import pytest
import uvicorn
from fastapi.testclient import TestClient

from p2p.common.config import reset_settings_cache
from p2p.common.models import (
    Action,
    CaseDossier,
    GraphFindings,
    RiskAssessment,
    RiskClass,
    ScoringResult,
    TransactionIdentifiers,
)
from p2p.common.models import Action as A
from p2p.common.outbox import AuditOutbox, AuditUnavailable, OutboxDispatcher, verify_ack
from p2p.services.audit.ledger import FileSink, Ledger, block_hash


# ── ledger / audit service ────────────────────────────────────────────────────────────────────
def test_ledger_append_is_idempotent_on_event_id_and_survives_restart(tmp_path):
    path = tmp_path / "l.jsonl"
    led = Ledger(FileSink(path))
    a = led.append("DECISION_APPROVE", "INV-1", {"x": 1}, event_id="E1")
    b = led.append("DECISION_APPROVE", "INV-1", {"x": 1}, event_id="E1")
    assert b["duplicate"] is True and b["hash"] == a["hash"] and len(led.chain) == 1
    led2 = Ledger(FileSink(path))  # restart: the id is inside the hashed payload, so the index is rebuilt from the chain
    assert led2.append("DECISION_APPROVE", "INV-1", {"x": 1}, event_id="E1")["hash"] == a["hash"] and len(led2.chain) == 1
    assert led2.append("DECISION_APPROVE", "INV-2", {}, event_id="E2")["index"] == 1 and led2.verify()[0]
    assert led2.append("LEGACY", "R", {})["index"] == 2  # events without an id still work


def test_verify_ack_rejects_forged_or_foreign_acknowledgements():
    led_block = {"index": 0, "timestamp": "t", "event_type": "T", "record_id": "R", "actor": "SYSTEM", "payload": {"_event_id": "E"}, "previous_hash": "0" * 64}
    led_block["hash"] = block_hash(led_block)
    row = {"event_id": "E", "event_type": "T", "record_id": "R"}
    assert verify_ack(row, {"hash": led_block["hash"], "block": led_block}) == (led_block["hash"], 0)
    for bad in ({"hash": "", "block": led_block}, {"hash": led_block["hash"]}, {"hash": "f" * 64, "block": {**led_block, "hash": "f" * 64}},
                {"hash": led_block["hash"], "block": {**led_block, "record_id": "OTHER"}}):
        with pytest.raises(AuditUnavailable):
            verify_ack(row, bad)
    with pytest.raises(AuditUnavailable):
        verify_ack({**row, "event_id": "OTHER"}, {"hash": led_block["hash"], "block": led_block})  # ack is for a different event id


# ── outbox ────────────────────────────────────────────────────────────────────────────────────
class _FakeResp:
    def __init__(self, body, status=200):
        self.body, self.status_code = body, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("x", request=httpx.Request("POST", "http://a"), response=httpx.Response(self.status_code))

    def json(self):
        return self.body


class _FakeAudit:
    """Stand-in for the audit service backed by a real Ledger."""

    def __init__(self, tmp_path):
        self.ledger, self.down, self.calls = Ledger(FileSink(tmp_path / "f.jsonl")), False, 0

    async def post(self, url, json):
        self.calls += 1
        if self.down:
            raise httpx.ConnectError("refused")
        b = self.ledger.append(json["event_type"], json["record_id"], json["payload"], json["actor"], json.get("event_id"))
        dup = bool(b.pop("duplicate", False))
        return _FakeResp({"index": b["index"], "hash": b["hash"], "block": b, "duplicate": dup})


@pytest.fixture()
def outbox(tmp_path):
    from sqlalchemy import create_engine
    return AuditOutbox(create_engine(f"sqlite:///{tmp_path}/ob.sqlite"), "test")


def _enqueue(ob, **kw):
    with ob.engine.begin() as c:
        return ob.enqueue(c, kw.pop("event_type", "T"), kw.pop("record_id", "R1"), kw.pop("payload", {"a": 1}), **kw)


def test_outbox_never_drops_retries_and_is_exactly_once(outbox, tmp_path):
    fake = _FakeAudit(tmp_path)
    seen = []
    disp = OutboxDispatcher(outbox, lambda: "http://audit", lambda: fake, on_published=lambda c, r: seen.append(r["event_id"]))
    eid = _enqueue(outbox, event_id="EV-1")
    assert _enqueue(outbox, event_id="EV-1") == eid and len(outbox.pending()) == 1  # enqueue is idempotent
    fake.down = True
    assert asyncio.run(disp.publish_now(eid)) is None
    row = outbox.get(eid)
    assert row["status"] == "PENDING" and row["attempts"] == 1 and "ConnectError" in row["last_error"] and row["next_attempt_at"] > time.time()
    st = outbox.stats()
    assert st["pending"] == 1 and st["max_attempts"] == 1
    fake.down = False
    assert asyncio.run(disp.drain_once())["published"] == 0  # still inside the back-off window
    assert asyncio.run(disp.drain_once(force=True))["published"] == 1
    assert outbox.get(eid)["status"] == "PUBLISHED" and outbox.get(eid)["audit_hash"] and seen == [eid]
    assert [b["event_type"] for b in fake.ledger.chain] == ["T"]


def test_crash_after_ledger_append_before_mark_published_republishes_once(outbox, tmp_path, monkeypatch):
    fake = _FakeAudit(tmp_path)
    disp = OutboxDispatcher(outbox, lambda: "http://audit", lambda: fake)
    eid = _enqueue(outbox, event_id="EV-2")
    real = outbox.mark_published
    monkeypatch.setattr(outbox, "mark_published", lambda *a, **k: (_ for _ in ()).throw(SystemExit("killed")))
    with pytest.raises(SystemExit):
        asyncio.run(disp.publish_now(eid))
    assert outbox.get(eid)["status"] == "PENDING" and len(fake.ledger.chain) == 1  # ledger has it, outbox does not know yet
    monkeypatch.setattr(outbox, "mark_published", real)
    assert asyncio.run(disp.publish_now(eid))["status"] == "PUBLISHED"
    assert len(fake.ledger.chain) == 1  # recovery published it exactly once
    assert fake.ledger.verify()[0]


def test_unverifiable_acknowledgement_is_not_accepted(outbox, tmp_path):
    class Liar(_FakeAudit):
        async def post(self, url, json):
            return _FakeResp({"index": 0, "hash": "a" * 64})  # no block to verify
    disp = OutboxDispatcher(outbox, lambda: "http://audit", lambda: Liar(tmp_path))
    eid = _enqueue(outbox, event_id="EV-3")
    assert asyncio.run(disp.publish_now(eid)) is None and outbox.get(eid)["status"] == "PENDING"


def test_stuck_events_are_reported(outbox):
    eid = _enqueue(outbox, event_id="EV-4")
    from sqlalchemy import update

    from p2p.common.outbox import audit_outbox
    with outbox.engine.begin() as c:
        c.execute(update(audit_outbox).values(created_at=time.time() - 1000))
    assert outbox.stats(stuck_after_sec=300)["stuck"] is True and outbox.stats(stuck_after_sec=5000)["stuck"] is False
    assert eid


# ── real services over HTTP ────────────────────────────────────────────────────────────────────
class _Server:
    def __init__(self, app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    @property
    def url(self):
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(timeout=10)


class _Flaky:
    """ASGI wrapper that makes a service answer 503 while ``down`` is set (an audit-service outage)."""

    def __init__(self, app):
        self.app, self.down = app, False

    async def __call__(self, scope, receive, send):
        if self.down and scope["type"] == "http" and not scope["path"].startswith("/health"):
            await send({"type": "http.response.start", "status": 503, "headers": [(b"content-type", b"application/json")]})
            await send({"type": "http.response.body", "body": b'{"detail":"audit down"}'})
            return
        await self.app(scope, receive, send)


@pytest.fixture()
def audit(tmp_path, monkeypatch):
    import p2p.services.audit.app as audit_app
    monkeypatch.setattr(audit_app, "build_ledger", lambda: Ledger(FileSink(tmp_path / "ledger.jsonl")))
    flaky = _Flaky(audit_app.app)
    with _Server(flaky) as srv:
        srv.flaky = flaky
        srv.chain = lambda: httpx.get(f"{srv.url}/v1/entries", params={"limit": 1000}).json()
        yield srv


@pytest.fixture()
def env(monkeypatch, tmp_path, audit):
    monkeypatch.setenv("AUDIT_URL", audit.url)
    monkeypatch.setenv("AUDIT_OUTBOX_INTERVAL_SEC", "3600")  # background loop only runs its startup drain; tests drive reconciliation explicitly
    monkeypatch.setenv("CASE_DB_URL", f"sqlite:///{tmp_path}/cases.sqlite")
    monkeypatch.setenv("DECISION_DB_URL", f"sqlite:///{tmp_path}/decisions.sqlite")
    reset_settings_cache()
    yield audit
    reset_settings_cache()


def _dossier(case_id, sc):
    return CaseDossier(case_id=case_id, timestamp="2026-01-01T00:00:00Z", transaction_identifiers=TransactionIdentifiers(invoice_id=sc.invoice_id, vendor_id=sc.vendor_id),
                       risk_assessment=RiskAssessment(composite_risk_score=0.9, classification=RiskClass.HIGH), graph_findings=GraphFindings(), agent_narrative="n",
                       recommended_action=Action.HOLD_PAYMENT).model_dump(mode="json", by_alias=True)


@pytest.fixture()
def case_ready(env, engine, by_type):
    from p2p.services.case.app import app
    sc = engine.score(by_type["SHELL_VENDOR"][0])
    with TestClient(app) as c:
        case = c.post("/v1/cases", json={"invoice_id": sc.invoice_id, "vendor_id": sc.vendor_id, "amount": sc.amount, "scoring": sc.model_dump(mode="json")}).json()
        assert c.put(f"/v1/cases/{case['case_id']}/dossier", json=_dossier(case["case_id"], sc)).status_code == 200
        yield c, case["case_id"], sc


DISPO = {"decision": "OVERRIDDEN", "rationale": "reviewed", "accepted_recommendation": False}
OP = {"X-Operator-Id": "analyst.1", "X-Operator-Roles": "investigator,approver"}  # dev operator mode: the authenticated principal (auth tests live in test_identity.py)


def test_disposition_is_not_complete_until_the_ledger_acknowledges(case_ready, audit):
    c, cid, _ = case_ready
    audit.flaky.down = True
    r = c.post(f"/v1/cases/{cid}/disposition", json=DISPO, headers=OP)
    assert r.status_code == 202 and r.json()["status"] == "AUDIT_PENDING" and r.json()["retryable"] is True
    assert c.get(f"/v1/cases/{cid}").json()["status"] == "AUDIT_PENDING"
    assert c.get("/v1/metrics").json()["by_status"]["DISPOSED"] == 0  # not counted as completed
    ob = c.get("/v1/audit/outbox").json()
    assert ob["pending"] == 1 and ob["events"][0]["event_type"] == "HUMAN_DISPOSITION" and ob["events"][0]["last_error"]
    # a different disposition cannot sneak in while the first is awaiting acknowledgement
    assert c.post(f"/v1/cases/{cid}/disposition", json={**DISPO, "decision": "FALSE_POSITIVE"}, headers=OP).status_code == 409
    assert c.post(f"/v1/cases/{cid}/disposition", json=DISPO, headers=OP).status_code == 202  # same request: retried, still pending
    audit.flaky.down = False
    drained = c.post("/v1/audit/outbox/drain").json()
    assert drained["published"] == 1 and drained["ledger"]["valid"] is True and drained["pending"] == 0
    done = c.get(f"/v1/cases/{cid}").json()
    assert done["status"] == "DISPOSED" and c.get("/v1/metrics").json()["by_status"]["DISPOSED"] == 1
    blocks = [b for b in audit.chain() if b["event_type"] == "HUMAN_DISPOSITION"]
    assert len(blocks) == 1 and blocks[0]["actor"] == "analyst.1" and blocks[0]["payload"]["decision"] == "OVERRIDDEN"


def test_disposition_completes_immediately_when_audit_is_up_and_retry_endpoint(case_ready, audit):
    c, cid, _ = case_ready
    r = c.post(f"/v1/cases/{cid}/disposition", json=DISPO, headers=OP)
    assert r.status_code == 200 and r.json()["status"] == "DISPOSED"
    assert c.post(f"/v1/cases/{cid}/disposition", json=DISPO, headers=OP).status_code == 409  # already final
    assert c.post(f"/v1/cases/{cid}/audit/retry", headers=OP).json()["status"] == "DISPOSED"
    assert len([b for b in audit.chain() if b["event_type"] == "HUMAN_DISPOSITION"]) == 1


def test_case_process_killed_between_commit_and_audit_append_recovers_exactly_once(env, engine, by_type, audit, monkeypatch):
    from p2p.services.case.app import app
    sc = engine.score(by_type["SHELL_VENDOR"][1])
    with TestClient(app, raise_server_exceptions=False) as c:
        case = c.post("/v1/cases", json={"invoice_id": sc.invoice_id, "vendor_id": sc.vendor_id, "amount": sc.amount, "scoring": sc.model_dump(mode="json")}).json()
        cid = case["case_id"]
        c.put(f"/v1/cases/{cid}/dossier", json=_dossier(cid, sc))

        async def killed(event_id):
            raise RuntimeError("process killed after the DB commit")
        monkeypatch.setattr(app.state.dispatcher, "publish_now", killed)
        assert c.post(f"/v1/cases/{cid}/disposition", json=DISPO, headers=OP).status_code == 500  # the "process" dies mid-request, after the DB commit
        assert c.get(f"/v1/cases/{cid}").json()["status"] == "AUDIT_PENDING"
        assert [b for b in audit.chain() if b["event_type"] == "HUMAN_DISPOSITION"] == []
    # restart: the startup drain publishes the stranded event
    with TestClient(app) as c2:
        for _ in range(100):
            if c2.get(f"/v1/cases/{cid}").json()["status"] == "DISPOSED":
                break
            time.sleep(0.05)
        assert c2.get(f"/v1/cases/{cid}").json()["status"] == "DISPOSED"
        assert len([b for b in audit.chain() if b["event_type"] == "HUMAN_DISPOSITION" and b["record_id"] == cid]) == 1
        assert httpx.get(f"{audit.url}/v1/verify").json()["valid"] is True


# ── gateway ──────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture()
def stack(env, world, by_type, engine, tmp_path, monkeypatch):
    import p2p.services.gateway.app as gw
    from p2p.services.case.app import app as case_app
    from p2p.services.scoring.app import app as scoring_app

    async def stub_investigation(case_id, sc):  # Tier 3 itself is covered elsewhere; here only its audit trail matters
        await gw._audit("CASE_DOSSIER_COMPILED", case_id, {"action": "HOLD_PAYMENT", "evidence": 3})
    monkeypatch.setattr(gw, "_investigate", stub_investigation)
    with _Server(scoring_app) as sc_srv, _Server(case_app) as case_srv:
        monkeypatch.setenv("SCORING_URL", sc_srv.url)
        monkeypatch.setenv("CASE_URL", case_srv.url)
        reset_settings_cache()
        with TestClient(gw.app, raise_server_exceptions=False) as client:
            client.case_url = case_srv.url
            yield client


@pytest.fixture()
def approve_id(engine, by_type):
    for iid in by_type["LEGIT"][-80:]:
        if engine.score(iid).route.value == "APPROVE":
            return iid
    pytest.fail("no auto-approvable invoice")


def test_auto_approve_is_never_releasable_without_a_durable_audit_record(stack, audit, approve_id):
    audit.flaky.down = True
    r = stack.post("/v1/evaluate", json={"invoice_id": approve_id})
    assert r.status_code == 503 and r.headers["retry-after"] and r.json()["status"] == "AUDIT_PENDING" and r.json()["payment_release_allowed"] is False
    assert "final_action" not in r.json()  # nothing a payment run could mistake for an approval
    assert stack.get(f"/v1/decisions/{approve_id}").status_code == 503
    assert stack.post("/v1/evaluate", json={"invoice_id": approve_id}).status_code == 503  # retries stay pending
    assert stack.get("/health").json()["audit_outbox"]["pending"] == 1
    audit.flaky.down = False
    ok = stack.post("/v1/evaluate", json={"invoice_id": approve_id})
    body = ok.json()
    assert ok.status_code == 200 and body["final_action"] == A.AUTO_APPROVE.value and body["audit_status"] == "RECORDED"
    assert body["audit_hash"] and body["payment_release_allowed"] is True
    blocks = [b for b in audit.chain() if b["event_type"] == "DECISION_APPROVE" and b["record_id"] == approve_id]
    assert len(blocks) == 1 and blocks[0]["hash"] == body["audit_hash"]  # the hash returned is the chain's, exactly one block
    assert stack.post("/v1/evaluate", json={"invoice_id": approve_id}).json()["audit_hash"] == body["audit_hash"]
    assert len([b for b in audit.chain() if b["record_id"] == approve_id]) == 1
    assert stack.get("/health").json()["audit_outbox"]["pending"] == 0


def test_approve_outage_then_reconciliation_publishes_exactly_once(stack, audit, approve_id):
    audit.flaky.down = True
    assert stack.post("/v1/evaluate", json={"invoice_id": approve_id}).status_code == 503
    audit.flaky.down = False
    res = stack.post("/v1/audit/outbox/drain").json()
    assert res["published"] == 1 and res["pending"] == 0 and res["ledger"]["valid"] is True
    d = stack.get(f"/v1/decisions/{approve_id}")
    assert d.status_code == 200 and d.json()["payment_release_allowed"] is True
    assert len([b for b in audit.chain() if b["record_id"] == approve_id]) == 1


def test_gateway_killed_between_commit_and_audit_append_recovers(env, world, engine, approve_id, tmp_path, monkeypatch):
    import p2p.services.gateway.app as gw
    from p2p.services.scoring.app import app as scoring_app
    with _Server(scoring_app) as sc_srv:
        monkeypatch.setenv("SCORING_URL", sc_srv.url)
        reset_settings_cache()
        with TestClient(gw.app, raise_server_exceptions=False) as c:
            async def killed(event_id):
                raise RuntimeError("killed")
            monkeypatch.setattr(gw.app.state.dispatcher, "publish_now", killed)
            assert c.post("/v1/evaluate", json={"invoice_id": approve_id}).status_code == 500
            assert gw.app.state.store.get(approve_id).audit_status == "PENDING"  # state is durable, but not releasable
            assert [b for b in env.chain() if b["record_id"] == approve_id] == []
        with TestClient(gw.app) as c2:  # restart → startup drain
            for _ in range(100):
                if gw.app.state.store.get(approve_id).audit_status == "RECORDED":
                    break
                time.sleep(0.05)
            d = c2.get(f"/v1/decisions/{approve_id}")
            assert d.status_code == 200 and d.json()["payment_release_allowed"] is True
            assert len([b for b in env.chain() if b["record_id"] == approve_id]) == 1


def test_held_decision_is_safe_without_the_ledger_and_reaches_it_later(stack, audit, by_type):
    audit.flaky.down = True
    r = stack.post("/v1/evaluate", json={"invoice_id": by_type["SHELL_VENDOR"][2]})
    assert r.status_code == 200
    d = r.json()
    assert d["final_action"] in (A.HOLD_PAYMENT.value, A.BLOCK_TRANSACTION.value) and d["audit_status"] == "PENDING" and d["payment_release_allowed"] is False
    audit.flaky.down = False
    assert stack.post("/v1/audit/outbox/drain").json()["pending"] == 0
    assert stack.get(f"/v1/decisions/{d['invoice_id']}").json()["audit_status"] == "RECORDED"


def test_decisions_dossiers_and_dispositions_are_all_in_a_verified_chain(stack, audit, by_type):
    inv = by_type["SHELL_VENDOR"][3]
    d = stack.post("/v1/evaluate", json={"invoice_id": inv}).json()
    time.sleep(0.3)  # background (stubbed) investigation writes the dossier event
    cid = d["case_id"]
    with httpx.Client(base_url=stack.case_url) as case_http:
        case = case_http.get(f"/v1/cases/{cid}").json()
        sc = ScoringResult.model_validate(case["scoring"])
        assert case_http.put(f"/v1/cases/{cid}/dossier", json=_dossier(cid, sc)).status_code == 200
        r = case_http.post(f"/v1/cases/{cid}/disposition", json=DISPO, headers=OP)
        assert r.status_code == 200 and r.json()["status"] == "DISPOSED"
    chain = audit.chain()
    kinds = {(b["event_type"], b["record_id"]) for b in chain}
    assert (f"DECISION_{d['route']}", inv) in kinds and ("CASE_DOSSIER_COMPILED", cid) in kinds and ("HUMAN_DISPOSITION", cid) in kinds
    assert [b for b in chain if b["event_type"] == "HUMAN_DISPOSITION"][-1]["payload"]["decision"] == "OVERRIDDEN"
    assert httpx.get(f"{audit.url}/v1/verify").json()["valid"] is True


def test_production_requires_the_gcs_worm_sink():
    from p2p.common.config import Settings
    secure = {"AUTH_MODE": "jwt", "SERVICE_PUBLIC_KEYS_JSON": "{}", "OPERATOR_AUTH": "iap", "IAP_AUDIENCE": "aud"}
    with pytest.raises(ValueError, match="AUDIT_SINK=gcs"):
        Settings(ENV="prod", AUDIT_SINK="file", **secure)
    with pytest.raises(ValueError, match="AUDIT_GCS_BUCKET"):
        Settings(ENV="staging", AUDIT_SINK="gcs", AUDIT_GCS_BUCKET="", **secure)
    assert Settings(ENV="prod", AUDIT_SINK="gcs", AUDIT_GCS_BUCKET="b", **secure).AUDIT_SINK == "gcs"
    assert Settings(ENV="dev").AUDIT_SINK == "file"


def test_terraform_refuses_unlocked_or_short_retention_in_prod():
    from pathlib import Path
    tf = (Path(__file__).parents[2] / "deploy" / "terraform" / "main.tf").read_text()
    env_var = tf.split('variable "environment"')[1].split('\nvariable ')[0]
    assert 'default     = "prod"' in env_var and 'contains(["dev", "staging", "prod"]' in env_var  # safe by default
    assert 'name  = "ENV"' in tf and "value = var.environment" in tf  # the services learn their environment, so the app-side guard applies too
    audit_block = tf.split('resource "google_storage_bucket" "audit"')[1].split("\nresource ")[0]
    assert audit_block.count("precondition {") == 2
    assert 'var.environment == "dev" || var.lock_audit_retention' in audit_block
    assert 'var.environment == "dev" || var.audit_retention_days >= var.min_audit_retention_days' in audit_block
