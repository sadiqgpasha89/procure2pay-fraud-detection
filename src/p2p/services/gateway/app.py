"""gateway — the single entry point the ERP / payment run calls.

  POST /v1/evaluate {invoice_id}  →  Tier 1+2 (scoring-service) → decision in well under a second
      APPROVE      → AUTO_APPROVE
      BLOCK        → BLOCK_TRANSACTION (+ case + async investigation)
      INVESTIGATE  → HOLD_PAYMENT pending review (+ case + async investigation)
  Tier 3 (A2A → investigator) runs *off the hot path* from a durable queue and attaches the dossier to the case when ready.
  Idempotent on invoice (UUIDv5 key) so payment-run retries never double-evaluate (spec §6): the first request atomically claims the invoice in the shared
  database (``jobs.DecisionStore.claim``); concurrent duplicates, on any gateway instance, wait for and return that one decision. The decision, its audit event
  and its investigation job commit in one transaction; any instance's worker runs the job, with retries, a dead-letter state and recovery after a crash.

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
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from p2p.common.config import get_settings
from p2p.common.identity import IdentityMiddleware, principal_of, validate_runtime
from p2p.common.models import Action, CaseDossier, Decision, InvestigationRequest, Route, ScoringResult
from p2p.common.ops import DECISIONS, REQUEST_LATENCY, configure_logging, http_client, metrics_endpoint
from p2p.common.outbox import OutboxDispatcher
from p2p.services.gateway.investigator_client import InvestigatorClient
from p2p.services.gateway.jobs import DEAD, TERMINAL, DecisionStore, InvestigationQueue, InvestigationWorker

log = structlog.get_logger(__name__)
NAMESPACE = uuid.UUID("6f1c2f1e-0a54-5b1e-9a43-70f2a7d1c001")
DECISION_ACTION = {Route.APPROVE: Action.AUTO_APPROVE, Route.BLOCK: Action.BLOCK_TRANSACTION, Route.INVESTIGATE: Action.HOLD_PAYMENT}


class EvaluateRequest(BaseModel):
    invoice_id: str
    wait_for_investigation: bool = False  # demos/tests; production callers use the async path


class HttpCaseGateway:
    """The worker's view of the case service. Every call is safe to repeat."""

    async def get_case(self, case_id: str) -> dict | None:
        r = await app.state.client.get(f"{get_settings().CASE_URL}/v1/cases/{case_id}")
        if r.status_code == 404:
            return None
        r.raise_for_status()
        return r.json()

    async def attach_dossier(self, case_id: str, dossier: CaseDossier) -> dict:
        r = await app.state.client.put(f"{get_settings().CASE_URL}/v1/cases/{case_id}/dossier", json=dossier.model_dump(mode="json", by_alias=True))
        r.raise_for_status()
        return r.json()

    async def set_investigation(self, case_id: str, status: str, error: str | None) -> None:
        r = await app.state.client.put(f"{get_settings().CASE_URL}/v1/cases/{case_id}/investigation", json={"status": status, "error": error})
        r.raise_for_status()


async def _investigate(req: InvestigationRequest) -> CaseDossier:
    """One Tier-3 attempt: A2A → dossier. Persistence, retries and audit are the worker's job."""
    return await app.state.investigator.investigate(req)


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging("gateway")
    validate_runtime("gateway")
    s = get_settings()
    s.DATA_DIR.mkdir(parents=True, exist_ok=True)
    app.state.store = DecisionStore(os.getenv("DECISION_DB_URL", f"sqlite:///{s.decision_db_path.resolve()}"), lease_sec=s.IDEMPOTENCY_LEASE_SEC)
    app.state.queue = InvestigationQueue(app.state.store, lease_sec=s.INVESTIGATION_LEASE_SEC, backoff_sec=s.INVESTIGATION_BACKOFF_SEC)
    app.state.investigator = InvestigatorClient()
    app.state.client = http_client(timeout=15.0)
    app.state.dispatcher = OutboxDispatcher(app.state.store.outbox, lambda: get_settings().AUDIT_URL, lambda: app.state.client,
                                            on_published=app.state.store.on_published, interval=s.AUDIT_OUTBOX_INTERVAL_SEC, stuck_after_sec=s.AUDIT_OUTBOX_ALERT_SEC)
    app.state.dispatcher.start()  # publishes anything left pending by a crash or an audit outage
    app.state.worker = InvestigationWorker(app.state.queue, lambda req: _investigate(req), HttpCaseGateway(), app.state.dispatcher.publish_now,
                                           interval=s.INVESTIGATION_POLL_SEC, concurrency=s.INVESTIGATION_CONCURRENCY)
    app.state.worker.start()  # resumes jobs left PENDING/RUNNING by a crash, deployment or scale-down (any instance's worker will do)
    try:
        await asyncio.wait_for(app.state.investigator.warm(), timeout=20)
    except Exception as exc:  # investigator may boot after the gateway; first real call then pays the cold start
        log.warning("investigator_warmup_skipped", error=str(exc))
    yield
    await app.state.worker.stop()
    await app.state.dispatcher.stop()
    await app.state.client.aclose()


app = FastAPI(title="p2p gateway", version="2.0.0", lifespan=lifespan)
app.add_route("/metrics", metrics_endpoint)


@app.get("/health")
def health() -> dict:
    ob = app.state.store.outbox.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC)
    jobs = app.state.queue.stats()
    return {"status": "degraded" if ob["stuck"] or jobs["dead_letter"] else "ok", "audit_outbox": ob, "investigations": jobs}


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


def decision_event(sc: ScoringResult, key: str, action: Action) -> dict:
    """The audit record of a decision: what was decided, why (rules, score, model, policy version) and on which amounts: the original amount and currency,
    the base-currency equivalent, and the FX rate with its source and version, so the decision can be reproduced and defended later."""
    return {"event_type": f"DECISION_{sc.route.value}", "record_id": sc.invoice_id, "event_id": _decision_event_id(key), "payload": {
        "action": action.value, "violations": sc.tier1.violations, "score": sc.tier2.composite_score if sc.tier2 else None,
        "model_version": sc.tier2.model_version if sc.tier2 else None, "idempotency_key": key, "policy_version": sc.tier1.policy_version,
        "amounts": sc.normalisation.audit_summary() if sc.normalisation else None,
        "drift": ({"state": sc.drift.state, "action": sc.drift.action, "route_overridden": sc.drift.route_overridden, "policy_version": sc.drift.policy_version,
                   "max_psi": sc.drift.max_psi, "worst_feature": sc.drift.worst_feature, "evaluated_at": sc.drift.evaluated_at} if sc.drift else None)}}


def _processing_response(invoice_id: str, key: str) -> JSONResponse:
    return JSONResponse(status_code=503, headers={"Retry-After": "2"}, content={
        "status": "PROCESSING", "retryable": True, "invoice_id": invoice_id, "idempotency_key": key, "payment_release_allowed": False,
        "detail": "another request holds the claim on this invoice and has not committed a decision yet; retry with the same invoice_id"})


async def _with_investigation(d: Decision) -> Decision:
    """Replays report the *current* job state, not the state at decision time."""
    if not d.case_id:
        return d
    job = await asyncio.to_thread(app.state.queue.get, d.case_id)
    return d.model_copy(update={"investigation": InvestigationQueue.public(job)})


async def _replay(d: Decision):
    d = await _settle(d)
    if d.final_action is Action.AUTO_APPROVE and not d.payment_release_allowed:
        return _audit_pending_response(d)
    return await _with_investigation(d)


async def _wait_for_dossier(d: Decision, timeout: float) -> Decision:
    job = await app.state.worker.wait_for(d.case_id, timeout)
    d = await _with_investigation(d)
    if job and job["state"] == "SUCCEEDED":
        r = await app.state.client.get(f"{get_settings().CASE_URL}/v1/cases/{d.case_id}")
        if r.status_code == 200 and r.json().get("dossier"):
            d = d.model_copy(update={"dossier": CaseDossier.model_validate(r.json()["dossier"])})
    return d


@app.post("/v1/evaluate", response_model=Decision, responses={503: {"description": "AUDIT_PENDING / PROCESSING: not final, retry with the same invoice_id"}})
async def evaluate(req: EvaluateRequest):
    t0 = time.perf_counter()
    s = get_settings()
    key = str(uuid.uuid5(NAMESPACE, req.invoice_id))
    store = app.state.store
    # ── 1. atomic claim: exactly one request (on any instance) becomes the owner; the rest return the owner's decision ──
    deadline = time.monotonic() + s.IDEMPOTENCY_WAIT_SEC
    while True:
        outcome, cached = await asyncio.to_thread(store.claim, req.invoice_id, key)
        if outcome == "DECIDED":
            d = await _replay(cached)
            if req.wait_for_investigation and isinstance(d, Decision) and d.case_id:
                d = await _wait_for_dossier(d, s.INVESTIGATION_TIMEOUT_SEC * 2)  # returns at once if the job is already finished
            return d
        if outcome == "OWNER":
            break
        if time.monotonic() >= deadline:
            return _processing_response(req.invoice_id, key)
        await asyncio.sleep(0.05)
    # ── 2. we own the claim: score, open the case (idempotent per invoice), commit decision + audit event + job atomically ──
    try:
        r = await app.state.client.post(f"{s.SCORING_URL}/v1/score", json={"invoice_id": req.invoice_id})
        if r.status_code == 404:
            raise HTTPException(404, f"invoice {req.invoice_id} not found")
        r.raise_for_status()
        sc = ScoringResult.model_validate(r.json())
        action = DECISION_ACTION[sc.route]
        case_id = None
        if sc.route is not Route.APPROVE:
            case = await _post(f"{s.CASE_URL}/v1/cases", {"invoice_id": sc.invoice_id, "vendor_id": sc.vendor_id, "amount": sc.amount, "scoring": sc.model_dump(mode="json")})
            case_id = case["case_id"]
        d = Decision(invoice_id=sc.invoice_id, vendor_id=sc.vendor_id, idempotency_key=key, final_action=action, route=sc.route, scoring=sc,
                     case_id=case_id, requires_human_signoff=sc.route is not Route.APPROVE, audit_hash="", audit_status="PENDING",
                     total_latency_ms=round((time.perf_counter() - t0) * 1000, 2))
        event = decision_event(sc, key, action)
        job = InvestigationRequest(case_id=case_id, invoice_id=sc.invoice_id, vendor_id=sc.vendor_id, amount=sc.amount, po_reference=sc.po_reference, scoring=sc) if case_id else None
        committed = await asyncio.to_thread(store.decide, d, [event], job, max_attempts=s.INVESTIGATION_MAX_ATTEMPTS)
    except BaseException:
        await asyncio.to_thread(store.release, req.invoice_id)  # let the next attempt start immediately instead of waiting out our lease
        raise
    if not committed:  # our lease expired and another instance decided first: its decision is the one decision
        winner = await asyncio.to_thread(store.get, req.invoice_id)
        return await _replay(winner) if winner else _processing_response(req.invoice_id, key)
    d = await _settle(d)
    if d.final_action is Action.AUTO_APPROVE and not d.payment_release_allowed:
        return _audit_pending_response(d)
    if case_id:
        app.state.worker.wake()  # the job is already durable; this only saves the poll interval
        d = await (_wait_for_dossier(d, s.INVESTIGATION_TIMEOUT_SEC * 2) if req.wait_for_investigation else _with_investigation(d))
    DECISIONS.labels(sc.route.value, action.value).inc()
    REQUEST_LATENCY.labels("gateway", "/v1/evaluate").observe(time.perf_counter() - t0)
    return d.model_copy(update={"total_latency_ms": round((time.perf_counter() - t0) * 1000, 2)})


@app.get("/v1/decisions/{invoice_id}", response_model=Decision, responses={503: {"description": "AUDIT_PENDING: approval not final, retry"}})
async def get_decision(invoice_id: str):
    d = await asyncio.to_thread(app.state.store.get, invoice_id)
    if not d:
        raise HTTPException(404, "no decision for invoice")
    return await _replay(d)


@app.get("/v1/pending")
def pending() -> dict:
    return {"investigations": app.state.queue.stats(), "running_here": len(app.state.worker.running), "audit_outbox": app.state.store.outbox.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC)}


@app.get("/v1/investigations")
def investigations(state: str | None = None, limit: int = 100) -> dict:
    """Operator view of the Tier-3 queue: every job with its attempts, last error and dossier reference (dead-letter = state DEAD)."""
    return {**app.state.queue.stats(), "jobs": [InvestigationQueue.public(j) for j in app.state.queue.list_jobs(state, min(limit, 500))]}


@app.get("/v1/investigations/{case_id}")
def investigation(case_id: str) -> dict:
    job = app.state.queue.get(case_id)
    if not job:
        raise HTTPException(404, "no investigation job for case")
    return InvestigationQueue.public(job)


@app.post("/v1/investigations/{case_id}/requeue")
async def investigation_requeue(case_id: str, request: Request) -> dict:
    """Recover a dead-lettered investigation: fresh attempts, case back to INVESTIGATING."""
    job = app.state.queue.get(case_id)
    if not job:
        raise HTTPException(404, "no investigation job for case")
    if job["state"] != DEAD:
        raise HTTPException(409, f"only a dead-lettered job can be requeued (state is {job['state']})")
    if not app.state.queue.requeue(case_id):
        raise HTTPException(409, "job changed state; reload")
    log.info("investigation_requeued", case_id=case_id, by=principal_of(request).id)
    try:
        await HttpCaseGateway().set_investigation(case_id, "INVESTIGATING", None)
    except Exception as exc:  # the worker re-flags the case as it runs; the requeue itself is durable
        log.warning("case_unflag_failed", case_id=case_id, error=str(exc))
    app.state.worker.wake()
    return InvestigationQueue.public(app.state.queue.get(case_id))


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
