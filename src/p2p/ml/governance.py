"""Model governance state shared by every scoring instance, the drift job and the operator console.

One small relational store (the same database as the case service, so an approval and its audit event commit together):

  feature_observations  every feature vector the production scorer fed to a model version (what the drift job reads)
  drift_evaluations     append-only results of the drift job, per model version (what every scorer reads, so all instances agree and a restart loses nothing)
  drift_alerts          what was alerted, with model version, features, PSI, sample size and time window
  drift_leases          "this evaluation is due" claims, so exactly one instance runs each scheduled evaluation
  model_registry        candidate / promoted models and threshold sets; only a human risk owner moves a candidate to PROMOTED
"""
from __future__ import annotations

import json
import math
import os
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from sqlalchemy import (
    Column,
    Engine,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    func,
    insert,
    select,
    update,
)
from sqlalchemy.engine import Connection

from p2p.common.config import get_settings

metadata = MetaData()

feature_observations = Table(
    "feature_observations", metadata,
    Column("model_version", String(96), primary_key=True),
    Column("invoice_id", String(64), primary_key=True),
    Column("observed_at", Float, nullable=False, index=True),
    Column("features", Text, nullable=False),
    Column("schema_ok", Integer, nullable=False, default=1),
    Column("route", String(16)),
)
drift_evaluations = Table(
    "drift_evaluations", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model_version", String(96), nullable=False, index=True),
    Column("evaluated_at", Float, nullable=False, index=True),
    Column("state", String(24), nullable=False),
    Column("max_psi", Float),
    Column("sample_size", Integer, nullable=False, default=0),
    Column("detail", Text, nullable=False),
)
drift_alerts = Table(
    "drift_alerts", metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("model_version", String(96), nullable=False, index=True),
    Column("created_at", Float, nullable=False, index=True),
    Column("severity", String(16), nullable=False),
    Column("state", String(24), nullable=False),
    Column("body", Text, nullable=False),
    Column("delivery", Text),
)
drift_leases = Table(
    "drift_leases", metadata,
    Column("name", String(160), primary_key=True),
    Column("owner", String(96)),
    Column("last_started_at", Float, nullable=False, default=0.0),
)
model_registry = Table(
    "model_registry", metadata,
    Column("entry_id", String(120), primary_key=True),
    Column("bundle_version", String(96), nullable=False, index=True),
    Column("kind", String(12), nullable=False),  # MODEL | THRESHOLDS
    Column("status", String(12), nullable=False, index=True),  # CANDIDATE | PROMOTED | SUPERSEDED | REJECTED
    Column("tau1", Float, nullable=False),
    Column("tau2", Float, nullable=False),
    Column("created_by", String(254), nullable=False),
    Column("created_at", Float, nullable=False),
    Column("decided_by", String(254)),
    Column("decided_at", Float),
    Column("rationale", Text),
    Column("evidence", Text),
)

CANDIDATE, PROMOTED, SUPERSEDED, REJECTED = "CANDIDATE", "PROMOTED", "SUPERSEDED", "REJECTED"
MIN_RATIONALE = 20


class GovernanceError(Exception):
    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


def governance_db_url() -> str:
    """The governance tables live in the case database (CASE_DB_URL, the same DSN on every service that needs them)."""
    s = get_settings()
    return os.getenv("CASE_DB_URL", s.case_db_url)


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False, "timeout": 30}, pool_pre_ping=True)
    return create_engine(url, pool_pre_ping=True, pool_size=5, max_overflow=10)


@lru_cache(maxsize=8)
def _engine_for(url: str) -> Engine:
    return make_engine(url)


def open_governance(url: str | None = None) -> GovernanceStore:
    return GovernanceStore(_engine_for(url or governance_db_url()))


def _insert_ignore(engine: Engine, table: Table):
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert as pg_insert
        return pg_insert(table).on_conflict_do_nothing()
    from sqlalchemy.dialects.sqlite import insert as sl_insert
    return sl_insert(table).on_conflict_do_nothing()


def _clean(v: Any) -> Any:
    """JSON cannot carry NaN/Infinity: store them as null so a missing value stays visible as missing."""
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


@dataclass(frozen=True)
class ActiveModel:
    entry_id: str
    bundle_version: str
    tau1: float
    tau2: float
    status: str
    kind: str


class GovernanceStore:
    def __init__(self, engine: Engine, clock: Callable[[], float] = time.time, create: bool = True):
        self.engine, self.clock = engine, clock
        if create:
            metadata.create_all(engine)

    # ── observations ────────────────────────────────────────────────────────────────────────────
    def record_observation(self, model_version: str, invoice_id: str, features: dict[str, Any], expected: list[str], route: str | None = None) -> bool:
        """Store the exact vector the model saw. First observation per (model, invoice) wins: a re-score of the same invoice is not new evidence."""
        schema_ok = int(set(features) == set(expected))
        row = dict(model_version=model_version, invoice_id=invoice_id, observed_at=self.clock(), features=json.dumps({k: _clean(v) for k, v in features.items()}),
                   schema_ok=schema_ok, route=route)
        with self.engine.begin() as c:
            return c.execute(_insert_ignore(self.engine, feature_observations).values(**row)).rowcount != 0

    def observations(self, model_version: str, since: float, until: float, limit: int) -> list[dict[str, Any]]:
        """The most recent `limit` observations in the window (newest first), as plain dicts."""
        with self.engine.connect() as c:
            rows = c.execute(select(feature_observations).where(feature_observations.c.model_version == model_version,
                                                                feature_observations.c.observed_at >= since, feature_observations.c.observed_at <= until)
                             .order_by(feature_observations.c.observed_at.desc()).limit(limit)).mappings().all()
        return [{"invoice_id": r["invoice_id"], "observed_at": r["observed_at"], "features": json.loads(r["features"]), "schema_ok": bool(r["schema_ok"]), "route": r["route"]} for r in rows]

    def observation_count(self, model_version: str, since: float, until: float) -> int:
        with self.engine.connect() as c:
            return int(c.execute(select(func.count()).select_from(feature_observations).where(
                feature_observations.c.model_version == model_version, feature_observations.c.observed_at >= since, feature_observations.c.observed_at <= until)).scalar() or 0)

    # ── drift evaluations / alerts ───────────────────────────────────────────────────────────────────
    def save_evaluation(self, model_version: str, state: str, max_psi: float | None, sample_size: int, detail: dict[str, Any], at: float | None = None) -> int:
        with self.engine.begin() as c:
            res = c.execute(insert(drift_evaluations).values(model_version=model_version, evaluated_at=at if at is not None else self.clock(), state=state,
                                                             max_psi=max_psi, sample_size=sample_size, detail=json.dumps(detail)))
            return int(res.inserted_primary_key[0])

    def latest_evaluation(self, model_version: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(drift_evaluations).where(drift_evaluations.c.model_version == model_version)
                          .order_by(drift_evaluations.c.evaluated_at.desc(), drift_evaluations.c.id.desc()).limit(1)).mappings().first()
        return self._evaluation(r) if r else None

    def evaluations(self, model_version: str | None = None, limit: int = 20) -> list[dict[str, Any]]:
        q = select(drift_evaluations).order_by(drift_evaluations.c.evaluated_at.desc(), drift_evaluations.c.id.desc()).limit(limit)
        if model_version:
            q = q.where(drift_evaluations.c.model_version == model_version)
        with self.engine.connect() as c:
            return [self._evaluation(r) for r in c.execute(q).mappings().all()]

    @staticmethod
    def _evaluation(r) -> dict[str, Any]:
        return {"id": r["id"], "model_version": r["model_version"], "evaluated_at": r["evaluated_at"], "state": r["state"], "max_psi": r["max_psi"],
                "sample_size": r["sample_size"], **json.loads(r["detail"])}

    def add_alert(self, model_version: str, severity: str, state: str, body: dict[str, Any], delivery: dict[str, Any] | None = None) -> int:
        with self.engine.begin() as c:
            res = c.execute(insert(drift_alerts).values(model_version=model_version, created_at=self.clock(), severity=severity, state=state, body=json.dumps(body),
                                                        delivery=json.dumps(delivery) if delivery else None))
            return int(res.inserted_primary_key[0])

    def alerts(self, limit: int = 20, model_version: str | None = None) -> list[dict[str, Any]]:
        q = select(drift_alerts).order_by(drift_alerts.c.created_at.desc(), drift_alerts.c.id.desc()).limit(limit)
        if model_version:
            q = q.where(drift_alerts.c.model_version == model_version)
        with self.engine.connect() as c:
            return [{"id": r["id"], "model_version": r["model_version"], "created_at": r["created_at"], "severity": r["severity"], "state": r["state"],
                     **json.loads(r["body"]), "delivery": json.loads(r["delivery"]) if r["delivery"] else None} for r in c.execute(q).mappings().all()]

    def set_alert_delivery(self, alert_id: int, delivery: dict[str, Any]) -> None:
        with self.engine.begin() as c:
            c.execute(update(drift_alerts).where(drift_alerts.c.id == alert_id).values(delivery=json.dumps(delivery)))

    # ── schedule lease ───────────────────────────────────────────────────────────────────────────────────
    def try_lease(self, name: str, interval_sec: float, owner: str) -> bool:
        """True for exactly one caller per interval: a compare-and-set on the time of the last start (works across processes and replicas)."""
        now = self.clock()
        with self.engine.begin() as c:
            c.execute(_insert_ignore(self.engine, drift_leases).values(name=name, owner=None, last_started_at=0.0))
            return c.execute(update(drift_leases).where(drift_leases.c.name == name, drift_leases.c.last_started_at <= now - interval_sec)
                             .values(owner=owner, last_started_at=now)).rowcount == 1

    def defer_lease(self, name: str, started_ago: float) -> None:
        """After a failed run: pretend the last start was `started_ago` seconds ago, so the next attempt comes sooner than a full interval."""
        with self.engine.begin() as c:
            c.execute(update(drift_leases).where(drift_leases.c.name == name).values(last_started_at=self.clock() - started_ago))

    def lease_info(self, name: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(drift_leases).where(drift_leases.c.name == name)).mappings().first()
        return dict(r) if r else None

    # ── model registry: nothing becomes the production model without a human risk owner ─────────────────────────
    @staticmethod
    def _entry(r) -> dict[str, Any]:
        d = dict(r)
        d["evidence"] = json.loads(d["evidence"]) if d.get("evidence") else {}
        return d

    def entries(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            return [self._entry(r) for r in c.execute(select(model_registry).order_by(model_registry.c.created_at.desc()).limit(limit)).mappings().all()]

    def entry(self, entry_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(model_registry).where(model_registry.c.entry_id == entry_id)).mappings().first()
        return self._entry(r) if r else None

    def active(self) -> ActiveModel | None:
        with self.engine.connect() as c:
            r = c.execute(select(model_registry).where(model_registry.c.status == PROMOTED).order_by(model_registry.c.decided_at.desc()).limit(1)).mappings().first()
        return ActiveModel(r["entry_id"], r["bundle_version"], r["tau1"], r["tau2"], r["status"], r["kind"]) if r else None

    def register_candidate(self, bundle_version: str, tau1: float, tau2: float, created_by: str, evidence: dict[str, Any] | None = None, *, kind: str = "MODEL",
                          entry_id: str | None = None) -> dict[str, Any]:
        _check_thresholds(tau1, tau2)
        entry_id = entry_id or (bundle_version if kind == "MODEL" else f"{bundle_version}-thresholds-{uuid.uuid4().hex[:8]}")
        with self.engine.begin() as c:
            c.execute(_insert_ignore(self.engine, model_registry).values(
                entry_id=entry_id, bundle_version=bundle_version, kind=kind, status=CANDIDATE, tau1=tau1, tau2=tau2, created_by=created_by, created_at=self.clock(),
                evidence=json.dumps(evidence or {})))
        return self.entry(entry_id)  # type: ignore[return-value]

    def propose_thresholds(self, tau1: float, tau2: float, proposed_by: str, evidence: dict[str, Any] | None = None) -> dict[str, Any]:
        """A recalibration of the thresholds of the model currently in production. Takes effect only once a risk owner approves it."""
        active = self.active()
        if active is None:
            raise GovernanceError(409, "no promoted model: thresholds can only be recalibrated for the model in production")
        if (tau1, tau2) == (active.tau1, active.tau2):
            raise GovernanceError(409, "the proposed thresholds equal the thresholds in production")
        try:
            return self.register_candidate(active.bundle_version, tau1, tau2, proposed_by,
                                          {**(evidence or {}), "previous": {"tau1": active.tau1, "tau2": active.tau2, "entry": active.entry_id}}, kind="THRESHOLDS")
        except ValueError as exc:
            raise GovernanceError(422, str(exc)) from exc

    def auto_promote_dev(self, entry_id: str) -> None:
        """Local development only: a training run promotes its own model so the demo works end to end. Refused in staging/prod, where only `decide` (a different human) can."""
        if get_settings().ENV != "dev":
            raise GovernanceError(403, "auto-promotion exists only in ENV=dev")
        with self.engine.begin() as c:
            c.execute(update(model_registry).where(model_registry.c.status == PROMOTED).values(status=SUPERSEDED))
            c.execute(update(model_registry).where(model_registry.c.entry_id == entry_id, model_registry.c.status == CANDIDATE)
                      .values(status=PROMOTED, decided_by="dev-auto-promote", decided_at=self.clock(), rationale="ENV=dev: automatic promotion by the training run"))

    def decide(self, entry_id: str, approve: bool, actor: str, rationale: str, audit: Callable[[Connection, dict[str, Any]], None] | None = None) -> dict[str, Any]:
        """Approve (promote) or reject a candidate. Four eyes: the person who created the candidate cannot decide it. The audit event, if any, is written in the same
        transaction as the status change, so a promotion without a ledger entry is impossible."""
        rationale = (rationale or "").strip()
        if len(rationale) < MIN_RATIONALE:
            raise GovernanceError(422, f"a rationale of at least {MIN_RATIONALE} characters is required")
        with self.engine.begin() as c:
            r = c.execute(select(model_registry).where(model_registry.c.entry_id == entry_id)).mappings().first()
            if r is None:
                raise GovernanceError(404, "no such registry entry")
            if r["status"] != CANDIDATE:
                raise GovernanceError(409, f"entry is {r['status']}, only a CANDIDATE can be decided")
            if r["created_by"] == actor:
                raise GovernanceError(403, "the creator of a candidate cannot approve or reject it (four-eyes)")
            now = self.clock()
            if approve:
                c.execute(update(model_registry).where(model_registry.c.status == PROMOTED).values(status=SUPERSEDED))
            c.execute(update(model_registry).where(model_registry.c.entry_id == entry_id, model_registry.c.status == CANDIDATE)
                      .values(status=PROMOTED if approve else REJECTED, decided_by=actor, decided_at=now, rationale=rationale))
            out = self._entry(c.execute(select(model_registry).where(model_registry.c.entry_id == entry_id)).mappings().first())
            if audit:
                audit(c, out)
        return out


def _check_thresholds(tau1: float, tau2: float) -> None:
    if not (0.0 < tau1 < tau2 < 1.0):
        raise ValueError(f"thresholds must satisfy 0 < tau1 < tau2 < 1 (got {tau1}, {tau2})")
