"""Durable state for the gateway: atomic per-invoice idempotency and a persistent investigation queue.

Both live in the gateway's database (SQLite locally, Cloud SQL PostgreSQL in production via ``DECISION_DB_URL``) next to the audit outbox, so a decision, its
audit event and its investigation job commit in ONE transaction.

Idempotency state machine (table ``invoice_requests``, one row per invoice, enforced by the primary key)::

    (no row) ──claim──▶ PROCESSING(owner, lease) ──decide──▶ DECIDED
                            │  ▲
                 lease expiry  └── takeover by another instance (compare-and-set on the lease)

* ``claim`` is a single ``INSERT … ON CONFLICT DO NOTHING``: exactly one of N concurrent requests (on any number of gateway instances) wins and does the work.
* The others wait for ``DECIDED`` and return the stored decision. If the owner dies, its lease expires and one waiter takes over.
* ``decide`` is a compare-and-set on ``(owner, PROCESSING)``; an owner that lost its lease cannot commit a second decision.

Investigation queue (table ``investigation_jobs``, one row per case)::

    PENDING ──claim(lease)──▶ RUNNING ──succeed──▶ SUCCEEDED
       ▲                        │   └──fail (retry, exponential back-off)──▶ PENDING
       └──requeue (operator)── DEAD ◀── attempts exhausted, or the worker died on its last attempt (dead-letter)

A job is claimed with a lease; a worker that is killed simply stops renewing it and any instance picks the job up after expiry. Every stage is idempotent: the
dossier attach is first-write-wins in the case service and the audit events carry deterministic event ids, so duplicate delivery produces neither a second
dossier nor a second ledger block.
"""
from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import structlog
from prometheus_client import Gauge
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
    delete,
    inspect,
    select,
    text,
    update,
)

from p2p.common.models import CaseDossier, Decision, InvestigationRequest
from p2p.common.outbox import AuditOutbox

log = structlog.get_logger(__name__)

PROCESSING, DECIDED = "PROCESSING", "DECIDED"
PENDING, RUNNING, SUCCEEDED, DEAD = "PENDING", "RUNNING", "SUCCEEDED", "DEAD"
TERMINAL = (SUCCEEDED, DEAD)
BACKOFF_CAP_SEC = 300.0

JOBS_BY_STATE = Gauge("p2p_investigation_jobs", "Tier-3 investigation jobs by state", ["state"])
JOBS_OLDEST_PENDING = Gauge("p2p_investigation_oldest_pending_seconds", "Age of the oldest job waiting to run")

metadata = MetaData()
invoice_requests = Table(
    "invoice_requests", metadata,
    Column("invoice_id", String(64), primary_key=True),
    Column("idempotency_key", String(64), nullable=False),
    Column("state", String(12), nullable=False),
    Column("owner", String(64)),
    Column("lease_until", Float, nullable=False),
    Column("claims", Integer, nullable=False, default=1),
    Column("decision", Text),
    Column("case_id", String(32)),
    Column("created_at", Float, nullable=False),
    Column("updated_at", Float, nullable=False),
)
investigation_jobs = Table(
    "investigation_jobs", metadata,
    Column("case_id", String(32), primary_key=True),
    Column("invoice_id", String(64), nullable=False, unique=True),  # one job per invoice, whatever the retries and replays
    Column("state", String(12), nullable=False, index=True),
    Column("attempts", Integer, nullable=False, default=0),
    Column("max_attempts", Integer, nullable=False),
    Column("generation", Integer, nullable=False, default=0),  # bumped by an operator requeue
    Column("owner", String(64)),
    Column("lease_until", Float, nullable=False, default=0.0),
    Column("next_attempt_at", Float, nullable=False),
    Column("last_error", Text),
    Column("dossier_ref", String(96)),
    Column("request", Text, nullable=False),
    Column("created_at", Float, nullable=False),
    Column("updated_at", Float, nullable=False),
    Column("finished_at", Float),
)


def audit_outbox_rows(engine: Engine) -> list[dict]:
    """All audit events in the outbox (tests and operators)."""
    from p2p.common.outbox import audit_outbox
    with engine.connect() as c:
        return [dict(r) for r in c.execute(select(audit_outbox).order_by(audit_outbox.c.created_at)).mappings()]


def instance_id() -> str:
    return f"{os.getenv('SERVICE_NAME', 'gateway')}-{os.getpid()}-{uuid.uuid4().hex[:6]}"


def _insert_ignore(engine: Engine, table: Table):
    """INSERT … ON CONFLICT DO NOTHING on both supported backends."""
    if engine.dialect.name == "postgresql":
        from sqlalchemy.dialects.postgresql import insert
    else:
        from sqlalchemy.dialects.sqlite import insert
    return insert(table).on_conflict_do_nothing()


def make_engine(url: str) -> Engine:
    if url.startswith("sqlite"):
        return create_engine(url, connect_args={"check_same_thread": False, "timeout": 30}, pool_pre_ping=True)
    return create_engine(url, pool_pre_ping=True, pool_size=10, max_overflow=20)


class DecisionStore:
    """Atomic idempotency store + the audit outbox, in one database."""

    def __init__(self, url: str | Engine, *, owner: str | None = None, lease_sec: float = 60.0, clock: Callable[[], float] = time.time):
        self.engine = make_engine(url) if isinstance(url, str) else url
        self.owner, self.lease_sec, self.clock = owner or instance_id(), lease_sec, clock
        metadata.create_all(self.engine, tables=[invoice_requests, investigation_jobs])
        self.outbox = AuditOutbox(self.engine, "gateway")
        self._migrate_legacy()

    def _migrate_legacy(self) -> None:
        """Databases written before the state machine have a plain ``decisions`` table: carry those decisions over as DECIDED."""
        if "decisions" not in inspect(self.engine).get_table_names():
            return
        now = self.clock()
        with self.engine.begin() as c:
            for inv, key, body in c.execute(text("SELECT invoice_id, key, body FROM decisions")).all():
                c.execute(_insert_ignore(self.engine, invoice_requests).values(
                    invoice_id=inv, idempotency_key=key, state=DECIDED, owner=None, lease_until=0.0, claims=1, decision=body,
                    case_id=(json.loads(body).get("case_id") if body else None), created_at=now, updated_at=now))

    # ── idempotent claim ──────────────────────────────────────────────────────
    def claim(self, invoice_id: str, key: str) -> tuple[str, Decision | None]:
        """→ ("OWNER", None) this caller must do the work; ("DECIDED", decision) replay; ("BUSY", None) another instance holds a live lease."""
        now = self.clock()
        with self.engine.begin() as c:
            res = c.execute(_insert_ignore(self.engine, invoice_requests).values(
                invoice_id=invoice_id, idempotency_key=key, state=PROCESSING, owner=self.owner, lease_until=now + self.lease_sec, claims=1,
                created_at=now, updated_at=now).returning(invoice_requests.c.invoice_id))
            if res.first() is not None:  # RETURNING yields a row only if our insert won (rowcount is not reliable for ON CONFLICT on every driver)
                return "OWNER", None
            row = c.execute(select(invoice_requests).where(invoice_requests.c.invoice_id == invoice_id)).mappings().first()
            if row is None:  # released between our insert and read: let the caller retry
                return "BUSY", None
            if row["state"] == DECIDED:
                return "DECIDED", Decision.model_validate_json(row["decision"])
            if row["owner"] == self.owner and row["lease_until"] >= now:
                return "BUSY", None
            took = c.execute(update(invoice_requests).where(
                invoice_requests.c.invoice_id == invoice_id, invoice_requests.c.state == PROCESSING, invoice_requests.c.lease_until < now,
                invoice_requests.c.claims == row["claims"]).values(owner=self.owner, lease_until=now + self.lease_sec, claims=row["claims"] + 1, updated_at=now))
            return ("OWNER", None) if took.rowcount == 1 else ("BUSY", None)

    def release(self, invoice_id: str) -> None:
        """The owner gave up (invoice unknown, upstream down): drop the claim so a retry can start at once instead of waiting for the lease."""
        with self.engine.begin() as c:
            c.execute(delete(invoice_requests).where(invoice_requests.c.invoice_id == invoice_id, invoice_requests.c.state == PROCESSING,
                                                     invoice_requests.c.owner == self.owner))

    def decide(self, d: Decision, events: list[dict], job: InvestigationRequest | None = None, *, max_attempts: int = 5) -> bool:
        """Commit decision + audit events + investigation job atomically, only if we still own the claim. False → somebody else decided; read theirs."""
        now = self.clock()
        with self.engine.begin() as c:
            won = c.execute(update(invoice_requests).where(
                invoice_requests.c.invoice_id == d.invoice_id, invoice_requests.c.state == PROCESSING, invoice_requests.c.owner == self.owner).values(
                state=DECIDED, decision=d.model_dump_json(), case_id=d.case_id, lease_until=0.0, updated_at=now))
            if won.rowcount != 1:
                return False
            for e in events:
                self.outbox.enqueue(c, **e)
            if job is not None and d.case_id:
                c.execute(_insert_ignore(self.engine, investigation_jobs).values(
                    case_id=d.case_id, invoice_id=d.invoice_id, state=PENDING, attempts=0, max_attempts=max_attempts, generation=0, lease_until=0.0,
                    next_attempt_at=now, request=job.model_dump_json(), created_at=now, updated_at=now))
            return True

    def get(self, invoice_id: str) -> Decision | None:
        with self.engine.connect() as c:
            r = c.execute(select(invoice_requests.c.decision).where(invoice_requests.c.invoice_id == invoice_id, invoice_requests.c.state == DECIDED)).first()
        return Decision.model_validate_json(r[0]) if r else None

    def on_published(self, conn, row: dict) -> None:
        """Runs in the transaction that marks a decision event published: record the verified audit hash on the decision."""
        if not row["event_type"].startswith("DECISION_"):
            return
        r = conn.execute(select(invoice_requests.c.decision).where(invoice_requests.c.invoice_id == row["record_id"], invoice_requests.c.state == DECIDED)).first()
        if r:
            d = Decision.model_validate_json(r[0]).with_audit(row["audit_hash"])
            conn.execute(update(invoice_requests).where(invoice_requests.c.invoice_id == row["record_id"]).values(decision=d.model_dump_json()))

    def counts(self) -> dict[str, int]:
        with self.engine.connect() as c:
            return {s: n for s, n in c.execute(text("SELECT state, COUNT(*) FROM invoice_requests GROUP BY state")).all()}


class InvestigationQueue:
    """The durable queue. All transitions are compare-and-set on (state, owner, lease) so any number of instances can poll it safely."""

    def __init__(self, store: DecisionStore, *, lease_sec: float = 180.0, backoff_sec: float = 2.0, clock: Callable[[], float] = time.time):
        self.engine, self.outbox, self.owner = store.engine, store.outbox, store.owner
        self.lease_sec, self.backoff_sec, self.clock = lease_sec, backoff_sec, clock

    # ── claim ────────────────────────────────────────────────────────────────
    def claim_due(self, limit: int = 4) -> tuple[list[dict], list[dict]]:
        """→ (jobs this instance now holds a lease on, jobs it just dead-lettered). A job whose worker died on its final attempt is dead-lettered, not retried
        forever (poison-pill protection)."""
        now = self.clock()
        j = investigation_jobs
        claimed, dead = [], []
        with self.engine.begin() as c:
            due = c.execute(select(j).where(((j.c.state == PENDING) & (j.c.next_attempt_at <= now)) | ((j.c.state == RUNNING) & (j.c.lease_until < now)))
                            .order_by(j.c.next_attempt_at).limit(limit)).mappings().all()
            for r in due:
                same = (j.c.case_id == r["case_id"], j.c.state == r["state"], j.c.attempts == r["attempts"], j.c.generation == r["generation"])
                if r["attempts"] >= r["max_attempts"]:
                    err = r["last_error"] or "worker lost its lease on the final attempt"
                    if c.execute(update(j).where(*same).values(state=DEAD, owner=None, last_error=err, updated_at=now, finished_at=now)).rowcount == 1:
                        self._dead_events(c, r, err)
                        dead.append({**r, "state": DEAD, "last_error": err})
                    continue
                if c.execute(update(j).where(*same).values(state=RUNNING, owner=self.owner, lease_until=now + self.lease_sec, attempts=r["attempts"] + 1,
                                                           updated_at=now)).rowcount == 1:
                    claimed.append({**r, "state": RUNNING, "owner": self.owner, "attempts": r["attempts"] + 1})
        return claimed, dead

    # ── settle ───────────────────────────────────────────────────────────────
    def succeed(self, case_id: str, dossier_ref: str, events: list[dict]) -> bool:
        now, j = self.clock(), investigation_jobs
        with self.engine.begin() as c:
            if c.execute(update(j).where(j.c.case_id == case_id, j.c.state == RUNNING, j.c.owner == self.owner).values(
                    state=SUCCEEDED, dossier_ref=dossier_ref, last_error=None, owner=None, updated_at=now, finished_at=now)).rowcount != 1:
                return False  # our lease expired and another worker owns the job: its (idempotent) result stands
            for e in events:
                self.outbox.enqueue(c, **e)
            return True

    def fail(self, case_id: str, error: str) -> str | None:
        """Record a failed attempt. → new state (PENDING = will retry, DEAD = dead-lettered) or None if we no longer own the job."""
        now, j = self.clock(), investigation_jobs
        with self.engine.begin() as c:
            r = c.execute(select(j).where(j.c.case_id == case_id, j.c.state == RUNNING, j.c.owner == self.owner)).mappings().first()
            if r is None:
                return None
            err = error[:2000]
            if r["attempts"] >= r["max_attempts"]:
                c.execute(update(j).where(j.c.case_id == case_id, j.c.owner == self.owner).values(state=DEAD, owner=None, last_error=err, updated_at=now, finished_at=now))
                self._dead_events(c, r, err)
                return DEAD
            delay = min(BACKOFF_CAP_SEC, self.backoff_sec * 2 ** (r["attempts"] - 1))
            c.execute(update(j).where(j.c.case_id == case_id, j.c.owner == self.owner).values(
                state=PENDING, owner=None, last_error=err, next_attempt_at=now + delay, updated_at=now))
            return PENDING

    def _dead_events(self, conn, r: Any, err: str) -> None:
        self.outbox.enqueue(conn, "INVESTIGATION_FAILED", r["case_id"], {"error": err, "attempts": r["attempts"], "max_attempts": r["max_attempts"], "dead_letter": True},
                            event_id=f"INVESTIGATION_FAILED:{r['case_id']}:{r['generation']}")

    def requeue(self, case_id: str) -> bool:
        """Operator recovery of a dead-lettered job: a fresh set of attempts (and, if it fails again, a fresh audit event)."""
        now, j = self.clock(), investigation_jobs
        with self.engine.begin() as c:
            return c.execute(update(j).where(j.c.case_id == case_id, j.c.state == DEAD).values(
                state=PENDING, attempts=0, generation=j.c.generation + 1, owner=None, next_attempt_at=now, finished_at=None, updated_at=now)).rowcount == 1

    # ── read ─────────────────────────────────────────────────────────────────
    def get(self, case_id: str) -> dict | None:
        with self.engine.connect() as c:
            r = c.execute(select(investigation_jobs).where(investigation_jobs.c.case_id == case_id)).mappings().first()
        return dict(r) if r else None

    def list_jobs(self, state: str | None = None, limit: int = 100) -> list[dict]:
        q = select(investigation_jobs).order_by(investigation_jobs.c.created_at.desc()).limit(limit)
        if state:
            q = q.where(investigation_jobs.c.state == state)
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(q).mappings()]

    def stats(self) -> dict[str, Any]:
        with self.engine.connect() as c:
            by_state = {s: n for s, n in c.execute(text("SELECT state, COUNT(*) FROM investigation_jobs GROUP BY state")).all()}
            oldest = c.execute(text("SELECT MIN(created_at) FROM investigation_jobs WHERE state IN ('PENDING','RUNNING')")).scalar()
        for s in (PENDING, RUNNING, SUCCEEDED, DEAD):
            JOBS_BY_STATE.labels(s).set(by_state.get(s, 0))
        age = round(self.clock() - oldest, 1) if oldest else 0.0
        JOBS_OLDEST_PENDING.set(age)
        return {"by_state": {s: by_state.get(s, 0) for s in (PENDING, RUNNING, SUCCEEDED, DEAD)}, "oldest_open_age_seconds": age, "dead_letter": by_state.get(DEAD, 0)}

    @staticmethod
    def public(job: dict | None) -> dict | None:
        if not job:
            return None
        return {k: job[k] for k in ("case_id", "state", "attempts", "max_attempts", "last_error", "dossier_ref", "next_attempt_at", "created_at", "finished_at")}


class CaseGateway(Protocol):
    """What the worker needs from the case service (all idempotent)."""

    async def get_case(self, case_id: str) -> dict | None: ...
    async def attach_dossier(self, case_id: str, dossier: CaseDossier) -> dict: ...
    async def set_investigation(self, case_id: str, status: str, error: str | None) -> None: ...


class InvestigationWorker:
    """Pulls due jobs from the queue and runs them. One of these runs in every gateway instance; the lease keeps them from stepping on each other."""

    def __init__(self, queue: InvestigationQueue, investigate: Callable[[InvestigationRequest], Awaitable[CaseDossier]], case: CaseGateway,
                 publish: Callable[[str], Awaitable[Any]], *, interval: float = 2.0, concurrency: int = 4):
        self.queue, self.investigate, self.case, self.publish = queue, investigate, case, publish
        self.interval, self.concurrency = interval, concurrency
        self.running: set[asyncio.Task] = set()
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._stop = False

    def start(self) -> None:
        self._stop = False
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        self._stop = True
        self._wake.set()
        if self._task:
            await self._task
        for t in list(self.running):
            t.cancel()  # the lease expires and another instance resumes the job
        await asyncio.gather(*self.running, return_exceptions=True)

    def wake(self) -> None:
        self._wake.set()

    async def _loop(self) -> None:
        while not self._stop:
            try:
                await self.drain_once()
            except Exception as exc:  # the loop must outlive a database blip
                log.error("investigation_worker_error", error=f"{type(exc).__name__}: {exc}")
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=self.interval)
            except TimeoutError:
                pass
            self._wake.clear()

    async def drain_once(self) -> int:
        """Claim up to the free concurrency slots and run those jobs to completion. Returns how many were run."""
        free = self.concurrency - len(self.running)
        claimed, dead = await asyncio.to_thread(self.queue.claim_due, max(free, 0)) if free > 0 else ([], [])
        for r in dead:
            await self._on_dead(r)
        tasks = [asyncio.create_task(self.run_job(r)) for r in claimed]
        self.running.update(tasks)
        for t in tasks:
            t.add_done_callback(self.running.discard)
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        return len(tasks)

    async def run_job(self, job: dict) -> None:
        case_id = job["case_id"]
        try:
            existing = await self.case.get_case(case_id)
            if existing and existing.get("dossier"):  # an earlier attempt got as far as attaching the dossier: do not investigate (or pay for it) twice
                dossier = CaseDossier.model_validate(existing["dossier"])
            else:
                req = InvestigationRequest.model_validate_json(job["request"])
                dossier = (await self.investigate(req)).model_copy(update={"case_id": case_id})
                await self.case.attach_dossier(case_id, dossier)  # first write wins in the case service
            event_id = f"CASE_DOSSIER_COMPILED:{case_id}"
            ok = await asyncio.to_thread(self.queue.succeed, case_id, f"case:{case_id}#dossier", [{
                "event_type": "CASE_DOSSIER_COMPILED", "record_id": case_id, "event_id": event_id, "payload": {
                    "action": dossier.recommended_action.value, "evidence": len(dossier.evidence_manifest), "guardrail_notes": dossier.guardrail_notes,
                    "llm": dossier.llm_provider}}])
            if ok:
                await self.publish(event_id)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            log.warning("investigation_attempt_failed", case_id=case_id, attempt=job["attempts"], max=job["max_attempts"], error=err)
            state = await asyncio.to_thread(self.queue.fail, case_id, err)
            if state == DEAD:
                await self._on_dead({**job, "last_error": err})

    async def _on_dead(self, job: dict) -> None:
        """Dead-lettered: make it visible (case flagged, audit event) and recoverable (operator requeue)."""
        log.error("investigation_dead_lettered", case_id=job["case_id"], error=job.get("last_error"))
        try:
            await self.case.set_investigation(job["case_id"], "INVESTIGATION_FAILED", job.get("last_error"))
        except Exception as exc:  # the case service may be down: reconciliation below retries
            log.warning("case_flag_failed", case_id=job["case_id"], error=str(exc))
        try:
            await self.publish(f"INVESTIGATION_FAILED:{job['case_id']}:{job['generation']}")
        except Exception as exc:
            log.warning("dead_letter_audit_publish_deferred", case_id=job["case_id"], error=str(exc))

    async def wait_for(self, case_id: str, timeout: float) -> dict | None:
        """Block until the job is terminal (SUCCEEDED / DEAD) or the timeout passes; used by callers that asked for wait_for_investigation."""
        deadline = time.monotonic() + timeout
        self.wake()
        while True:
            job = await asyncio.to_thread(self.queue.get, case_id)
            if job is None or job["state"] in TERMINAL or time.monotonic() >= deadline:
                return job
            await asyncio.sleep(0.1)
