"""case-service — human-in-the-loop queue, dispositions, and the business/agent KPIs of spec §7.

SQLAlchemy 2.0 ORM: SQLite for the MVP, Cloud SQL (PostgreSQL) in production via `CASE_DB_URL`-style DSN swap.
Every disposition is written to the audit ledger (SOX): who decided, against which recommendation, why. A disposition is only *complete* once the
ledger has acknowledged it: the decision and its audit event are committed together (transactional outbox); the case sits in AUDIT_PENDING
(HTTP 202, retryable) until the dispatcher gets a verified acknowledgement, then flips to DISPOSED.
"""
from __future__ import annotations

import os
import statistics
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, Field
from sqlalchemy import JSON, DateTime, Float, String, create_engine, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from p2p.common.config import get_settings
from p2p.common.identity import IdentityMiddleware, principal_of, validate_runtime
from p2p.common.models import CaseDossier, CaseStatus, Disposition, ScoringResult
from p2p.common.ops import SecurityHeadersMiddleware, configure_logging, http_client, metrics_endpoint
from p2p.common.outbox import AuditOutbox, OutboxDispatcher
from p2p.ml.drift_monitor import DriftGate, DriftPolicy
from p2p.ml.governance import GovernanceError, GovernanceStore
from p2p.ml.scorer import resolve_release

INVESTIGATOR_HOURS_PER_FALSE_POSITIVE = 0.75
BLENDED_HOURLY_RATE = 85.0


def now() -> datetime:
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class CaseRow(Base):
    __tablename__ = "cases"
    case_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    invoice_id: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    vendor_id: Mapped[str] = mapped_column(String(32), index=True)
    amount: Mapped[float] = mapped_column(Float)
    route: Mapped[str] = mapped_column(String(16))
    status: Mapped[str] = mapped_column(String(24), index=True)
    scoring: Mapped[dict] = mapped_column(JSON)
    dossier: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    recommended_action: Mapped[str | None] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime)
    dossier_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    disposed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    decision: Mapped[str | None] = mapped_column(String(32), nullable=True)
    analyst_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    rationale: Mapped[str | None] = mapped_column(String(2000), nullable=True)
    accepted_recommendation: Mapped[int | None] = mapped_column(nullable=True)


ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,31}$"  # identifiers are opaque tokens, never markup (defence in depth; the console also renders them as text)


class NewCase(BaseModel):
    invoice_id: str = Field(pattern=ID_PATTERN)
    vendor_id: str = Field(pattern=ID_PATTERN)
    amount: float
    scoring: ScoringResult


def to_dict(c: CaseRow, full: bool = True) -> dict:
    d = {k: getattr(c, k) for k in ("case_id", "invoice_id", "vendor_id", "amount", "route", "status", "recommended_action", "decision", "analyst_id")}
    d.update(created_at=c.created_at.isoformat(), dossier_at=c.dossier_at.isoformat() if c.dossier_at else None,
             disposed_at=c.disposed_at.isoformat() if c.disposed_at else None,
             risk_score=(c.scoring.get("tier2") or {}).get("composite_score"), violations=c.scoring["tier1"]["violations"])
    if full:
        d.update(scoring=c.scoring, dossier=c.dossier, rationale=c.rationale, accepted_recommendation=c.accepted_recommendation)
    return d


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging("case")
    validate_runtime("case")
    s = get_settings()
    s.DATA_DIR.mkdir(parents=True, exist_ok=True)
    url = os.getenv("CASE_DB_URL", s.case_db_url)  # decide SQLite-only options from the URL actually used (a PostgreSQL DSN rejects check_same_thread)
    app.state.engine = (create_engine(url, connect_args={"check_same_thread": False, "timeout": 30}, pool_pre_ping=True) if url.startswith("sqlite")
                        else create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20))
    Base.metadata.create_all(app.state.engine)
    app.state.outbox = AuditOutbox(app.state.engine, "case")
    app.state.gov = GovernanceStore(app.state.engine)  # model registry, drift state and alerts live in this database; approvals and their audit events commit together
    app.state.client = http_client()
    app.state.dispatcher = OutboxDispatcher(app.state.outbox, lambda: get_settings().AUDIT_URL, lambda: app.state.client, on_published=_on_published,
                                            interval=s.AUDIT_OUTBOX_INTERVAL_SEC, stuck_after_sec=s.AUDIT_OUTBOX_ALERT_SEC)
    app.state.dispatcher.start()  # re-publishes dispositions left pending by a crash or an audit outage
    yield
    await app.state.dispatcher.stop()
    await app.state.client.aclose()


def _on_published(conn, row: dict) -> None:
    """In the transaction that marks the event published: the disposition becomes final."""
    if row["event_type"] == "HUMAN_DISPOSITION":
        conn.execute(update(CaseRow).where(CaseRow.case_id == row["record_id"], CaseRow.status == CaseStatus.AUDIT_PENDING.value).values(status=CaseStatus.DISPOSED.value))


app = FastAPI(title="p2p case-service", version="2.0.0", lifespan=lifespan)
app.add_route("/metrics", metrics_endpoint)


def db() -> Session:
    return Session(app.state.engine, expire_on_commit=False)


@app.get("/health")
def health() -> dict:
    ob = app.state.outbox.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC)
    return {"status": "degraded" if ob["stuck"] else "ok", "audit_outbox": ob}


@app.post("/v1/cases")
def create_case(n: NewCase) -> dict:
    """Idempotent and race-safe per invoice: the unique constraint decides, and the loser of a concurrent create returns the winner's case."""
    with db() as s:
        row = s.scalar(select(CaseRow).where(CaseRow.invoice_id == n.invoice_id))
        if row:
            return to_dict(row, full=False)
        row = CaseRow(case_id=f"CASE-{now().year}-{uuid.uuid4().hex[:6].upper()}", invoice_id=n.invoice_id, vendor_id=n.vendor_id, amount=n.amount,
                      route=n.scoring.route.value, status=CaseStatus.INVESTIGATING.value, scoring=n.scoring.model_dump(mode="json"), created_at=now())
        s.add(row)
        try:
            s.commit()
        except IntegrityError:  # a concurrent create for the same invoice committed first
            s.rollback()
            existing = s.scalar(select(CaseRow).where(CaseRow.invoice_id == n.invoice_id))
            if existing is None:
                raise
            return to_dict(existing, full=False)
        return to_dict(row, full=False)


@app.put("/v1/cases/{case_id}/dossier")
def attach_dossier(case_id: str, dossier: CaseDossier) -> dict:
    """First write wins: a duplicate delivery of the investigation result (retry, redelivery, a second worker) changes nothing."""
    with db() as s:
        row = s.get(CaseRow, case_id, with_for_update=True)
        if not row:
            raise HTTPException(404, "case not found")
        if row.dossier is not None:
            return {**to_dict(row, full=False), "duplicate": True}
        row.dossier, row.recommended_action = dossier.model_dump(mode="json", by_alias=True), dossier.recommended_action.value
        row.dossier_at = now()
        if row.status in (CaseStatus.INVESTIGATING.value, CaseStatus.INVESTIGATION_FAILED.value):
            row.status = CaseStatus.PENDING_REVIEW.value
        s.commit()
        return {**to_dict(row, full=False), "duplicate": False}


class InvestigationFlag(BaseModel):
    status: str = Field(pattern=r"^(INVESTIGATING|INVESTIGATION_FAILED)$")
    error: str | None = Field(default=None, max_length=2000)


@app.put("/v1/cases/{case_id}/investigation")
def flag_investigation(case_id: str, f: InvestigationFlag) -> dict:
    """The gateway's queue reports a dead-lettered job (INVESTIGATION_FAILED) or its recovery (INVESTIGATING). Never touches a case that already has a dossier."""
    with db() as s:
        row = s.get(CaseRow, case_id, with_for_update=True)
        if not row:
            raise HTTPException(404, "case not found")
        if row.dossier is None and row.status in (CaseStatus.INVESTIGATING.value, CaseStatus.INVESTIGATION_FAILED.value):
            row.status = f.status
            s.commit()
        return to_dict(row, full=False)


@app.get("/v1/cases")
def list_cases(status: str | None = None, limit: int = 100) -> list[dict]:
    with db() as s:
        q = select(CaseRow).order_by(CaseRow.created_at.desc()).limit(limit)
        if status:
            q = q.where(CaseRow.status == status)
        return [to_dict(c, full=False) for c in s.scalars(q)]


@app.get("/v1/cases/{case_id}")
def get_case(case_id: str) -> dict:
    with db() as s:
        row = s.get(CaseRow, case_id)
        if not row:
            raise HTTPException(404, "case not found")
        return to_dict(row)


def _disposition_event_id(case_id: str) -> str:
    return f"HUMAN_DISPOSITION:{case_id}"  # one ledger block per case, however often the disposition is retried


@app.post("/v1/cases/{case_id}/disposition")
async def dispose(case_id: str, d: Disposition, request: Request):
    if d.decision not in {"CONFIRMED_FRAUD", "FALSE_POSITIVE", "OVERRIDDEN"}:
        raise HTTPException(422, "decision must be CONFIRMED_FRAUD | FALSE_POSITIVE | OVERRIDDEN")
    me = principal_of(request)
    if me.is_service:
        raise HTTPException(403, "dispositions are human decisions: a service identity cannot make one")
    if d.analyst_id not in (None, me.id):
        raise HTTPException(403, "analyst_id does not match the authenticated operator")  # no acting as someone else
    if d.decision == "OVERRIDDEN" and "approver" not in me.roles:
        raise HTTPException(403, "overriding a recommendation requires the approver role")
    d = d.model_copy(update={"analyst_id": me.id})  # from here on the actor is the verified principal, whatever the body said
    event_id = _disposition_event_id(case_id)
    with db() as s:
        row = s.get(CaseRow, case_id)
        if not row:
            raise HTTPException(404, "case not found")
        if row.status == CaseStatus.DISPOSED.value:
            raise HTTPException(409, "case already disposed")
        if row.status == CaseStatus.AUDIT_PENDING.value:
            # a retry of the very same disposition just re-attempts the ledger append; anything else must wait for it
            if (row.decision, row.analyst_id, row.rationale, bool(row.accepted_recommendation)) != (d.decision, d.analyst_id, d.rationale, d.accepted_recommendation):
                raise HTTPException(409, "a different disposition for this case is awaiting audit acknowledgement")
        else:
            if row.dossier is None:
                raise HTTPException(409, "dossier not ready; investigation still running")
            row.status, row.decision, row.analyst_id, row.rationale = CaseStatus.AUDIT_PENDING.value, d.decision, d.analyst_id, d.rationale
            row.accepted_recommendation, row.disposed_at = int(d.accepted_recommendation), now()
            # decision state and its audit event commit in ONE transaction: a crash can neither lose the event nor leave it without the state
            app.state.outbox.enqueue(s.connection(), "HUMAN_DISPOSITION", case_id, {
                "decision": d.decision, "accepted_recommendation": d.accepted_recommendation, "recommended_action": row.recommended_action,
                "rationale": d.rationale}, actor=d.analyst_id, event_id=event_id)
            s.commit()
    await app.state.dispatcher.publish_now(event_id)
    with db() as s:
        out = to_dict(s.get(CaseRow, case_id))
    if out["status"] != CaseStatus.DISPOSED.value:
        return JSONResponse(status_code=202, headers={"Retry-After": "5"}, content={
            **out, "audit_pending": True, "retryable": True,
            "detail": "disposition recorded but not final: the audit ledger has not acknowledged it yet; repeat the same request or wait for reconciliation"})
    return out


@app.post("/v1/cases/{case_id}/audit/retry")
async def retry_audit(case_id: str):
    """Re-attempt the ledger append for a disposition that is still AUDIT_PENDING (the dispatcher also does this on a timer)."""
    with db() as s:
        row = s.get(CaseRow, case_id)
        if not row:
            raise HTTPException(404, "case not found")
        status = row.status
    if status == CaseStatus.AUDIT_PENDING.value:
        await app.state.dispatcher.publish_now(_disposition_event_id(case_id))
    with db() as s:
        out = to_dict(s.get(CaseRow, case_id))
    if out["status"] == CaseStatus.AUDIT_PENDING.value:
        return JSONResponse(status_code=202, headers={"Retry-After": "5"}, content={**out, "audit_pending": True, "retryable": True})
    return out


@app.get("/v1/audit/outbox")
def audit_outbox() -> dict:
    """Operator view of audit events the ledger has not acknowledged yet (nothing is ever discarded)."""
    ob = app.state.outbox
    return {**ob.stats(get_settings().AUDIT_OUTBOX_ALERT_SEC),
            "events": [{k: r[k] for k in ("event_id", "event_type", "record_id", "attempts", "last_error", "created_at", "next_attempt_at")} for r in ob.pending(200)]}


@app.post("/v1/audit/outbox/drain")
async def audit_outbox_drain() -> dict:
    """Reconcile now: publish what is pending, then verify the ledger's hash chain end to end."""
    import httpx
    res = await app.state.dispatcher.drain_once(force=True)
    try:
        v = await app.state.client.get(f"{get_settings().AUDIT_URL}/v1/verify")
        v.raise_for_status()
        res["ledger"] = v.json()
    except httpx.HTTPError as exc:
        res["ledger"] = {"valid": None, "detail": f"audit service unreachable: {exc}"}
    return res


@app.get("/v1/me")
def me(request: Request) -> dict:
    p = principal_of(request)
    return {"id": p.id, "kind": p.kind, "roles": sorted(p.roles)}


@app.get("/v1/metrics")
def metrics() -> dict:
    """Spec §7 KPIs computed from live case data."""
    with db() as s:
        rows = list(s.scalars(select(CaseRow)))
    disposed = [r for r in rows if r.status == CaseStatus.DISPOSED.value]
    fraud = [r for r in disposed if r.decision == "CONFIRMED_FRAUD"]
    fp = [r for r in disposed if r.decision == "FALSE_POSITIVE"]
    secs = [(r.disposed_at - r.created_at).total_seconds() for r in disposed if r.disposed_at]
    synth = [r.dossier["synthesis_latency_sec"] for r in rows if r.dossier]
    return {
        "cases_total": len(rows), "by_status": {k.value: sum(r.status == k.value for r in rows) for k in CaseStatus},
        "gross_prevented_loss": round(sum(r.amount for r in fraud), 2),
        "false_positive_operational_cost": round(len(fp) * INVESTIGATOR_HOURS_PER_FALSE_POSITIVE * BLENDED_HOURLY_RATE, 2),
        "recommendation_acceptance_rate": round(sum(r.accepted_recommendation or 0 for r in disposed) / len(disposed), 3) if disposed else None,
        "median_resolution_seconds": round(statistics.median(secs), 1) if secs else None,
        "median_synthesis_latency_sec": round(statistics.median(synth), 2) if synth else None,
        "precision_of_escalations": round(len(fraud) / (len(fraud) + len(fp)), 3) if fraud or fp else None,
    }


# ── model health and governance (operator dashboard + risk-owner approvals) ────────────────────────────────────────────────
def _production_model() -> tuple[str | None, str | None]:
    try:
        v, _, _, entry = resolve_release(get_settings().model_dir, app.state.gov)
        return v, entry
    except Exception:  # noqa: BLE001 - no model promoted (governed env) or no model files yet
        return None, None


@app.get("/v1/drift")
def drift_dashboard() -> dict:
    """Drift status of the model in production, as every scoring instance applies it: state and policy action, per-feature PSI/Wasserstein, quality checks, history, alerts."""
    gov: GovernanceStore = app.state.gov
    mv, entry = _production_model()
    policy = DriftPolicy.from_settings()
    if mv is None:
        return {"model_version": None, "release": None, "state": None, "policy_version": policy.version, "history": [], "alerts": gov.alerts(10)}
    state = DriftGate(gov, mv, policy, []).state(force=True)
    ev = gov.latest_evaluation(mv)
    return {"model_version": mv, "release": entry, "policy_version": policy.version, "state": state.model_dump(),
            "evaluation": ev, "history": [{k: e[k] for k in ("evaluated_at", "state", "max_psi", "sample_size")} for e in gov.evaluations(mv, 15)],
            "alerts": gov.alerts(10, mv)}


@app.get("/v1/models")
def models() -> dict:
    gov: GovernanceStore = app.state.gov
    a = gov.active()
    return {"active": a.__dict__ if a else None, "entries": gov.entries(30)}


class Thresholds(BaseModel):
    tau1: float
    tau2: float
    rationale: str = Field(min_length=1, max_length=2000)


class ModelDecision(BaseModel):
    rationale: str = Field(min_length=1, max_length=2000)


def _human(request: Request):
    me = principal_of(request)
    if me.is_service:
        raise HTTPException(403, "model governance decisions are made by people: a service identity cannot make one")
    return me


@app.post("/v1/models/thresholds")
def propose_thresholds(t: Thresholds, request: Request) -> dict:
    """Recalibrated thresholds are a candidate like a new model: they change nothing until a risk owner (a different person) approves them."""
    me = _human(request)
    try:
        return app.state.gov.propose_thresholds(t.tau1, t.tau2, me.id, {"rationale": t.rationale})
    except GovernanceError as exc:
        raise HTTPException(exc.status, exc.detail) from exc


async def _decide_model(entry_id: str, approve: bool, d: ModelDecision, request: Request) -> dict:
    me = _human(request)
    gov: GovernanceStore = app.state.gov
    verb = "APPROVED" if approve else "REJECTED"
    event_id = f"MODEL_{verb}:{entry_id}"

    def audit(conn, entry: dict) -> None:  # same transaction as the status change
        app.state.outbox.enqueue(conn, f"MODEL_PROMOTION_{verb}", entry["bundle_version"], {
            "entry_id": entry["entry_id"], "kind": entry["kind"], "tau1": entry["tau1"], "tau2": entry["tau2"], "created_by": entry["created_by"],
            "rationale": entry["rationale"], "evidence": entry["evidence"]}, actor=me.id, event_id=event_id)
    try:
        out = gov.decide(entry_id, approve, me.id, d.rationale, audit)
    except GovernanceError as exc:
        raise HTTPException(exc.status, exc.detail) from exc
    await app.state.dispatcher.publish_now(event_id)
    return {**out, "note": "scoring instances switch to this release within one DRIFT_TICK_SEC" if approve else "rejected"}


@app.post("/v1/models/{entry_id}/approve")
async def approve_model(entry_id: str, d: ModelDecision, request: Request) -> dict:
    return await _decide_model(entry_id, True, d, request)


@app.post("/v1/models/{entry_id}/reject")
async def reject_model(entry_id: str, d: ModelDecision, request: Request) -> dict:
    return await _decide_model(entry_id, False, d, request)


STATIC = Path(__file__).parent / "static"
STATIC_TYPES = {"console.js": "text/javascript; charset=utf-8", "console.css": "text/css; charset=utf-8"}


@app.get("/", response_class=HTMLResponse)
def ui() -> str:
    return (STATIC / "console.html").read_text(encoding="utf-8")


@app.get("/static/console.js")
def console_js() -> Response:
    """The console's script and stylesheet are separate fixed routes (no path parameter) so the CSP can forbid inline script and style entirely."""
    return Response((STATIC / "console.js").read_bytes(), media_type=STATIC_TYPES["console.js"])


@app.get("/static/console.css")
def console_css() -> Response:
    return Response((STATIC / "console.css").read_bytes(), media_type=STATIC_TYPES["console.css"])


app.add_middleware(SecurityHeadersMiddleware, csp_paths=("/static/",))
app.add_middleware(IdentityMiddleware, service="case")
