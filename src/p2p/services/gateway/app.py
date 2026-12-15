"""gateway — the single entry point the ERP / payment run calls.

  POST /v1/evaluate {invoice_id}  →  Tier 1+2 (scoring-service) → decision in well under a second
      APPROVE      → AUTO_APPROVE
      BLOCK        → BLOCK_TRANSACTION (+ case + async investigation)
      INVESTIGATE  → HOLD_PAYMENT pending review (+ case + async investigation)
  Tier 3 (A2A → investigator) runs *off the hot path* and attaches the dossier to the case when ready.
  Idempotent on invoice (UUIDv5 key) so payment-run retries never double-evaluate (spec §6).

Audit is a precondition, not a best effort: the decision and its audit event are committed together (transactional outbox) and an AUTO_APPROVE is
only returned once the ledger has acknowledged it. While the ledger is unreachable the caller gets 503 AUDIT_PENDING (retryable) and no releasable
approval; holds and blocks are safe without the ledger, so they are returned with audit_status=PENDING and published by the dispatcher later.
"""
from __future__ import annotations

import asyncio
import os
import time
import uuid
from contextlib import asynccontextmanager

import httpx
import structlog
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from p2p.common.config import get_settings
from p2p.common.identity import IdentityMiddleware, validate_runtime
from p2p.common.models import Action, Decision, InvestigationRequest, Route, ScoringResult
from p2p.common.ops import DECISIONS, REQUEST_LATENCY, configure_logging, http_client, metrics_endpoint
from p2p.common.outbox import AuditOutbox, OutboxDispatcher
from p2p.services.gateway.investigator_client import InvestigationError, InvestigatorClient

log = structlog.get_logger(__name__)
NAMESPACE = uuid.UUID("6f1c2f1e-0a54-5b1e-9a43-70f2a7d1c001")
DECISION_ACTION = {Route.APPROVE: Action.AUTO_APPROVE, Route.BLOCK: Action.BLOCK_TRANSACTION, Route.INVESTIGATE: Action.HOLD_PAYMENT}


class EvaluateRequest(BaseModel):
    invoice_id: str
    wait_for_investigation: bool = False  # demos/tests; production callers use the async path


class DecisionStore:
    """Idempotency store. SQLite locally; point DECISION_DB_URL at Cloud SQL (PostgreSQL) so every gateway instance shares it.
    The audit outbox lives in the same database so a decision and its audit event commit atomically."""

    def __init__(self, url: str):
        from sqlalchemy import create_engine, text

        self._text = text
        self.engine = create_engine(url, connect_args={"check_same_thread": False} if url.startswith("sqlite") else {}, pool_pre_ping=True)
        with self.engine.begin() as c:
            c.execute(text("CREATE TABLE IF NOT EXISTS decisions (invoice_id VARCHAR(64) PRIMARY KEY, key VARCHAR(64), body TEXT)"))
        self.outbox = AuditOutbox(self.engine, "gateway")

    def get(self, invoice_id: str) -> Decision | None:
        with self.engine.connect() as c:
            r = c.execute(self._text("SELECT body FROM decisions WHERE invoice_id=:i"), {"i": invoice_id}).first()
        return Decision.model_validate_json(r[0]) if r else None

    def put(self, d: Decision, events: list[dict] | None = None) -> None:
        """Store the decision and enqueue its audit events in one transaction: both commit or neither does."""
        with self.engine.begin() as c:
            c.execute(self._text("DELETE FROM decisions WHERE invoice_id=:i"), {"i": d.invoice_id})
            c.execute(self._text("INSERT INTO decisions (invoice_id, key, body) VALUES (:i,:k,:b)"), {"i": d.invoice_id, "k": d.idempotency_key, "b": d.model_dump_json()})
            for e in events or []:
                self.outbox.enqueue(c, **e)

    def on_published(self, conn, row: dict) -> None:
        """Runs in the transaction that marks a decision event published: record the verified audit hash on the decision."""
        if not row["event_type"].startswith("DECISION_"):
            return
        r = conn.execute(self._text("SELECT body FROM decisions WHERE invoice_id=:i"), {"i": row["record_id"]}).first()
        if r:
            d = Decision.model_validate_json(r[0]).with_audit(row["audit_hash"])
            conn.execute(self._text("UPDATE decisions SET body=:b WHERE invoice_id=:i"), {"b": d.model_dump_json(), "i": row["record_id"]})


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging("gateway")
    validate_runtime("gateway")
    s = get_settings()
    s.DATA_DIR.mkdir(parents=True, exist_ok=True)
    app.state.store = DecisionStore(os.getenv("DECISION_DB_URL", f"sqlite:///{s.decision_db_path.resolve()}"))
    app.state.investigator = InvestigatorClient()
    app.state.tasks = set()  # strong refs so background investigations aren't garbage-collected
    app.state.client = http_client(timeout=15.0)
    app.state.dispatcher = OutboxDispatcher(app.state.store.outbox, lambda: get_settings().AUDIT_URL, lambda: app.state.client,
                                            on_published=app.state.store.on_published, interval=s.AUDIT_OUTBOX_INTERVAL_SEC, stuck_after_sec=s.AUDIT_OUTBOX_ALERT_SEC)
    app.state.dispatcher.start()  # publishes anything left pending by a crash or an audit outage
    try:
        await asyncio.wait_for(app.state.investigator.warm(), timeout=20)
    except Exception as exc:  # investigator may boot after the gateway; first real call then pays the cold start
        log.warning("investigator_warmup_skipped", error=str(exc))
    yield
    await app.state.dispatcher.stop()
    await app.state.client.aclose()


app = FastAPI(title="p2p gateway", version="2.0.0", lifespan=lifespan)
app.add_route("/metrics", metrics_endpoint)


@app.get("/health")
def health() -> dict:
    ob = app.state.store.outbox.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC)
    return {"status": "degraded" if ob["stuck"] else "ok", "background_investigations": len(app.state.tasks), "audit_outbox": ob}


async def _post(path_url: str, body: dict, retries: int = 2) -> dict:
    last: Exception | None = None
    for i in range(retries + 1):
        try:
            r = await app.state.client.post(path_url, json=body)
            r.raise_for_status()
            return r.json()
        except httpx.HTTPError as exc:
            last = exc
            await asyncio.sleep(0.2 * (i + 1))
    raise HTTPException(502, f"upstream call failed: {path_url}: {last}")


async def _audit(event_type: str, record_id: str, payload: dict, actor: str = "SYSTEM") -> str:
    """Queue an audit event durably, then try to publish it. Returns the audit hash, or "" while the ledger has not acknowledged it (the event stays queued
    and is retried; it is never dropped)."""
    with app.state.store.engine.begin() as c:
        eid = app.state.store.outbox.enqueue(c, event_type, record_id, payload, actor=actor)
    row = await app.state.dispatcher.publish_now(eid)
    return row["audit_hash"] if row and row["status"] == "PUBLISHED" else ""


async def _investigate(case_id: str, sc: ScoringResult):
    """Tier 3 off the hot path: A2A → dossier → case-service → ledger."""
    req = InvestigationRequest(case_id=case_id, invoice_id=sc.invoice_id, vendor_id=sc.vendor_id, amount=sc.amount, po_reference=sc.po_reference, scoring=sc)
    last: Exception | None = None
    for attempt in range(2):
        try:
            dossier = await app.state.investigator.investigate(req)
            dossier = dossier.model_copy(update={"case_id": case_id})
            await _put(f"{get_settings().CASE_URL}/v1/cases/{case_id}/dossier", dossier.model_dump(mode="json", by_alias=True))
            await _audit("CASE_DOSSIER_COMPILED", case_id, {"action": dossier.recommended_action.value, "evidence": len(dossier.evidence_manifest),
                                                          "guardrail_notes": dossier.guardrail_notes, "llm": dossier.llm_provider})
            return dossier
        except (InvestigationError, HTTPException) as exc:
            last = exc
            log.warning("investigation_attempt_failed", case_id=case_id, attempt=attempt, error=str(exc))
            await asyncio.sleep(1.0)
    await _audit("INVESTIGATION_FAILED", case_id, {"error": str(last)})
    return None


async def _put(url: str, body: dict) -> None:
    r = await app.state.client.put(url, json=body)
    r.raise_for_status()


def _audit_pending_response(d: Decision) -> JSONResponse:
    return JSONResponse(status_code=503, headers={"Retry-After": "5"}, content={
        "status": "AUDIT_PENDING", "retryable": True, "invoice_id": d.invoice_id, "idempotency_key": d.idempotency_key,
        "payment_release_allowed": False, "detail": "decision is not final until the audit ledger acknowledges it; retry with the same invoice_id"})


async def _settle(d: Decision) -> Decision:
    """Try once more to get the ledger's acknowledgement for a stored decision, then re-read it."""
    if d.audit_status != "RECORDED":
        await app.state.dispatcher.publish_now(_decision_event_id(d.idempotency_key))
        d = app.state.store.get(d.invoice_id) or d
    return d


def _decision_event_id(key: str) -> str:
    return f"DECISION:{key}"  # stable per invoice: the ledger keeps exactly one block per decision however often this is retried


@app.post("/v1/evaluate", response_model=Decision, responses={503: {"description": "AUDIT_PENDING: approval not final, retry"}})
async def evaluate(req: EvaluateRequest):
    t0 = time.perf_counter()
    cached = app.state.store.get(req.invoice_id)
    if cached:
        cached = await _settle(cached)
        return _audit_pending_response(cached) if cached.final_action is Action.AUTO_APPROVE and not cached.payment_release_allowed else cached
    s = get_settings()
    r = await app.state.client.post(f"{s.SCORING_URL}/v1/score", json={"invoice_id": req.invoice_id})
    if r.status_code == 404:
        raise HTTPException(404, f"invoice {req.invoice_id} not found")
    r.raise_for_status()
    sc = ScoringResult.model_validate(r.json())
    action = DECISION_ACTION[sc.route]
    key = str(uuid.uuid5(NAMESPACE, req.invoice_id))
    case_id = None
    if sc.route is not Route.APPROVE:
        case = await _post(f"{s.CASE_URL}/v1/cases", {"invoice_id": sc.invoice_id, "vendor_id": sc.vendor_id, "amount": sc.amount, "scoring": sc.model_dump(mode="json")})
        case_id = case["case_id"]
    d = Decision(invoice_id=sc.invoice_id, vendor_id=sc.vendor_id, idempotency_key=key, final_action=action, route=sc.route, scoring=sc,
                 case_id=case_id, requires_human_signoff=sc.route is not Route.APPROVE, audit_hash="", audit_status="PENDING",
                 total_latency_ms=round((time.perf_counter() - t0) * 1000, 2))
    event = {"event_type": f"DECISION_{sc.route.value}", "record_id": sc.invoice_id, "event_id": _decision_event_id(key), "payload": {
        "action": action.value, "violations": sc.tier1.violations, "score": sc.tier2.composite_score if sc.tier2 else None,
        "model_version": sc.tier2.model_version if sc.tier2 else None, "idempotency_key": key, "policy_version": sc.tier1.policy_version}}
    app.state.store.put(d, [event])  # decision + audit event commit atomically; a crash after this point is recovered by the dispatcher
    d = await _settle(d)
    if d.final_action is Action.AUTO_APPROVE and not d.payment_release_allowed:
        return _audit_pending_response(d)
    dossier = None
    if case_id:
        task = asyncio.create_task(_investigate(case_id, sc))
        app.state.tasks.add(task)
        task.add_done_callback(app.state.tasks.discard)
        if req.wait_for_investigation:
            dossier = await task
    DECISIONS.labels(sc.route.value, action.value).inc()
    REQUEST_LATENCY.labels("gateway", "/v1/evaluate").observe(time.perf_counter() - t0)
    return d.model_copy(update={"dossier": dossier, "total_latency_ms": round((time.perf_counter() - t0) * 1000, 2)})


@app.get("/v1/decisions/{invoice_id}", response_model=Decision, responses={503: {"description": "AUDIT_PENDING: approval not final, retry"}})
async def get_decision(invoice_id: str):
    d = app.state.store.get(invoice_id)
    if not d:
        raise HTTPException(404, "no decision for invoice")
    d = await _settle(d)
    return _audit_pending_response(d) if d.final_action is Action.AUTO_APPROVE and not d.payment_release_allowed else d


@app.get("/v1/pending")
def pending() -> dict:
    return {"background_investigations": len(app.state.tasks), "audit_outbox": app.state.store.outbox.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC)}


@app.get("/v1/audit/outbox")
def audit_outbox() -> dict:
    """Operator view of audit events the ledger has not acknowledged yet (nothing is ever discarded)."""
    ob = app.state.store.outbox
    return {**ob.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC),
            "events": [{k: r[k] for k in ("event_id", "event_type", "record_id", "attempts", "last_error", "created_at", "next_attempt_at")} for r in ob.pending(200)]}


@app.post("/v1/audit/outbox/drain")
async def audit_outbox_drain() -> dict:
    """Reconcile now: publish what is pending, then verify the ledger's hash chain end to end."""
    res = await app.state.dispatcher.drain_once(force=True)
    try:
        v = await app.state.client.get(f"{get_settings().AUDIT_URL}/v1/verify")
        v.raise_for_status()
        res["ledger"] = v.json()
    except httpx.HTTPError as exc:
        res["ledger"] = {"valid": None, "detail": f"audit service unreachable: {exc}"}
    return res


app.add_middleware(IdentityMiddleware, service="gateway")
