"""scoring-service — Tier 1 + Tier 2 (the latency-critical path, target P99 ≤ 850 ms; measured in the e2e report).

It is also where model health is enforced: every scored vector is recorded, a scheduled job (leased in the database so exactly one instance runs each interval)
compares recent vectors with the model's training baseline, and every decision passes the drift response policy (p2p.ml.drift_monitor)."""
from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager

import sqlalchemy as sa
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from p2p.common.config import get_settings
from p2p.common.identity import IdentityMiddleware, validate_runtime
from p2p.common.models import ScoringResult
from p2p.common.ops import REQUEST_LATENCY, configure_logging, metrics_endpoint
from p2p.ml.drift_monitor import AlertSink, DriftEvaluator, DriftScheduler
from p2p.ml.governance import make_engine, open_governance
from p2p.ml.scorer import Tier2Scorer
from p2p.services.scoring.engine import ScoringEngine


class ScoreRequest(BaseModel):
    invoice_id: str


def decided_counter():
    """How many invoices the gateway decided in a window (the denominator of the observation-coverage check). None when the gateway's database is not reachable from here."""
    s = get_settings()
    url = os.getenv("DECISION_DB_URL", f"sqlite:///{s.decision_db_path.resolve()}")
    if url.startswith("sqlite") and not s.decision_db_path.exists():
        return None
    engine = make_engine(url)

    def count(since: float, until: float) -> int | None:
        with engine.connect() as c:
            return int(c.execute(sa.text("SELECT count(*) FROM invoice_requests WHERE state = 'DECIDED' AND created_at >= :a AND created_at <= :b"), {"a": since, "b": until}).scalar() or 0)
    return count


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging("scoring")
    validate_runtime("scoring")
    s = get_settings()
    s.DATA_DIR.mkdir(parents=True, exist_ok=True)
    store = open_governance()
    app.state.engine = ScoringEngine(governance=store)
    e: ScoringEngine = app.state.engine
    app.state.evaluator = DriftEvaluator(store, e.scorer.b, e.drift_policy, AlertSink(store, s.DRIFT_ALERT_WEBHOOK_URL), decided_counter())
    app.state.scheduler = DriftScheduler(store, app.state.evaluator, s.DRIFT_INTERVAL_SEC, s.DRIFT_TICK_SEC, owner=f"{os.getenv('K_REVISION', 'scoring')}:{os.getpid()}",
                                         before_tick=lambda: e.refresh_release() and app.state.evaluator.use_bundle(e.scorer.b))
    for iid in e.wh.invoice_ids()[-6:]:  # warm model, SQLite pages and thread-local connections before taking traffic
        e.scorer.score(e.builder.load(iid).features)  # (not e.score: warm-up must not create observations)
    app.state.scheduler.start()
    yield
    await app.state.scheduler.stop()


app = FastAPI(title="p2p scoring-service", version="2.0.0", lifespan=lifespan)
app.add_route("/metrics", metrics_endpoint)


@app.get("/health")
def health() -> dict:
    e: ScoringEngine = app.state.engine
    d = e.gate.state()
    return {"status": "ok", "model_version": e.scorer.b.version, "circuit": e.breaker.state.value, "drift": {"state": d.state, "action": d.action, "policy_version": d.policy_version}}


@app.get("/v1/model")
def model_card() -> dict:
    return Tier2Scorer.model_card(store=app.state.engine.governance)


@app.post("/v1/score", response_model=ScoringResult)
def score(req: ScoreRequest) -> ScoringResult:
    t0 = time.perf_counter()
    res = app.state.engine.score(req.invoice_id)
    REQUEST_LATENCY.labels("scoring", "/v1/score").observe(time.perf_counter() - t0)
    if res is None:
        raise HTTPException(404, f"invoice {req.invoice_id} not found")
    return res


@app.get("/v1/drift")
def drift_state() -> dict:
    """What this instance will apply right now (read from the shared database) and the latest evaluation behind it."""
    e: ScoringEngine = app.state.engine
    return {"gate": e.gate.state(force=True).model_dump(), "evaluation": e.governance.latest_evaluation(e.scorer.b.version),
            "schedule": {"interval_sec": app.state.scheduler.interval, "lease": e.governance.lease_info(app.state.scheduler.name)}}


@app.post("/v1/drift/evaluate")
def drift_evaluate() -> dict:
    """Run an evaluation now (Cloud Scheduler / an operator's tooling). The in-process schedule does the same on its own."""
    return app.state.evaluator.run(run_by="on-demand")


app.add_middleware(IdentityMiddleware, service="scoring")
