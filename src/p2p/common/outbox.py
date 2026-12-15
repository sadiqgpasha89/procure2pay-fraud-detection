"""Transactional audit outbox.

A service that changes money-relevant state (a decision, a human disposition) writes the audit event into the **same database
transaction** as the state change. A dispatcher then publishes pending events to the audit service. Guarantees:

  * the state change and its audit event cannot diverge across a crash: both are committed together or neither is;
  * an event is never dropped: it stays PENDING (with attempts, last error and an exponential back-off) until the ledger acknowledges it;
  * an event is published at most once to the ledger: every event carries a stable ``event_id`` which the audit service de-duplicates on,
    so a crash between "ledger append" and "mark published" only causes a harmless re-publish that returns the original block;
  * an acknowledgement is verified before it is trusted: the returned block's hash is recomputed and its event id, type and record are checked.

Whoever needs the *result* of the audit append (a case becoming DISPOSED, a decision gaining its audit hash) supplies ``on_published``, which
runs inside the same transaction that marks the event published.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from collections.abc import Callable
from typing import Any

import structlog
from prometheus_client import Gauge
from sqlalchemy import Column, Engine, Float, Integer, MetaData, String, Table, Text, insert, select, update
from sqlalchemy.engine import Connection

from p2p.services.audit.ledger import block_hash

log = structlog.get_logger(__name__)

PENDING, PUBLISHED = "PENDING", "PUBLISHED"
BACKOFF_BASE_SEC, BACKOFF_CAP_SEC, LEASE_SEC = 1.0, 60.0, 30.0

OUTBOX_PENDING = Gauge("p2p_audit_outbox_pending", "Audit events not yet acknowledged by the ledger", ["service"])
OUTBOX_OLDEST_AGE = Gauge("p2p_audit_outbox_oldest_age_seconds", "Age of the oldest unacknowledged audit event", ["service"])

metadata = MetaData()
audit_outbox = Table(
    "audit_outbox", metadata,
    Column("event_id", String(96), primary_key=True),
    Column("event_type", String(64), nullable=False),
    Column("record_id", String(64), nullable=False, index=True),
    Column("actor", String(64), nullable=False),
    Column("payload", Text, nullable=False),
    Column("status", String(12), nullable=False, index=True),
    Column("attempts", Integer, nullable=False, default=0),
    Column("last_error", Text),
    Column("created_at", Float, nullable=False),
    Column("next_attempt_at", Float, nullable=False),
    Column("published_at", Float),
    Column("audit_hash", String(64)),
    Column("audit_index", Integer),
)


class AuditUnavailable(RuntimeError):
    """The ledger did not (verifiably) acknowledge the event. The event stays queued."""


def new_event_id(event_type: str, record_id: str) -> str:
    return f"{event_type}:{record_id}:{uuid.uuid4().hex[:12]}"


def verify_ack(row: dict[str, Any], resp: dict[str, Any]) -> tuple[str, int]:
    """Check that the audit service really recorded *this* event, and return (hash, index)."""
    block = resp.get("block")
    if not isinstance(block, dict) or not resp.get("hash"):
        raise AuditUnavailable("audit acknowledgement carries no block/hash")
    if block_hash(block) != block.get("hash") or block["hash"] != resp["hash"]:
        raise AuditUnavailable("audit acknowledgement failed hash verification")
    if (block.get("event_type"), block.get("record_id")) != (row["event_type"], row["record_id"]):
        raise AuditUnavailable("audit acknowledgement is for a different event")
    if (block.get("payload") or {}).get("_event_id") != row["event_id"]:
        raise AuditUnavailable("audit acknowledgement is for a different event id")
    return resp["hash"], int(block["index"])


class AuditOutbox:
    def __init__(self, engine: Engine, service: str):
        self.engine, self.service = engine, service
        metadata.create_all(engine, tables=[audit_outbox])

    # ── write side (participates in the caller's transaction) ───────────────────
    def enqueue(self, conn: Connection, event_type: str, record_id: str, payload: dict[str, Any], *, actor: str = "SYSTEM",
                event_id: str | None = None) -> str:
        """Insert the event using the caller's connection so it commits (or rolls back) together with the state change. Idempotent on event_id."""
        event_id = event_id or new_event_id(event_type, record_id)
        if conn.execute(select(audit_outbox.c.event_id).where(audit_outbox.c.event_id == event_id)).first():
            return event_id
        now = time.time()
        conn.execute(insert(audit_outbox).values(
            event_id=event_id, event_type=event_type, record_id=record_id, actor=actor, payload=json.dumps(payload, sort_keys=True, default=str),
            status=PENDING, attempts=0, created_at=now, next_attempt_at=now))
        return event_id

    # ── read side ────────────────────────────────────────────────────────────────
    def get(self, event_id: str) -> dict[str, Any] | None:
        with self.engine.connect() as c:
            r = c.execute(select(audit_outbox).where(audit_outbox.c.event_id == event_id)).mappings().first()
        return dict(r) if r else None

    def pending(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.engine.connect() as c:
            rows = c.execute(select(audit_outbox).where(audit_outbox.c.status == PENDING).order_by(audit_outbox.c.created_at).limit(limit)).mappings()
            return [dict(r) for r in rows]

    def stats(self, stuck_after_sec: float = 300.0) -> dict[str, Any]:
        rows = self.pending(limit=10_000)
        now = time.time()
        oldest = max((now - r["created_at"] for r in rows), default=0.0)
        out = {"pending": len(rows), "oldest_age_seconds": round(oldest, 1), "max_attempts": max((r["attempts"] for r in rows), default=0),
               "stuck": bool(rows) and oldest > stuck_after_sec}
        OUTBOX_PENDING.labels(self.service).set(out["pending"])
        OUTBOX_OLDEST_AGE.labels(self.service).set(out["oldest_age_seconds"])
        return out

    # ── claim / settle ───────────────────────────────────────────────────────────
    def claim(self, event_id: str, ignore_backoff: bool = False) -> bool:
        """Lease an event so concurrent dispatchers do not publish it at the same moment (the ledger de-duplicates regardless)."""
        now = time.time()
        cond = [audit_outbox.c.event_id == event_id, audit_outbox.c.status == PENDING]
        if not ignore_backoff:
            cond.append(audit_outbox.c.next_attempt_at <= now)
        with self.engine.begin() as c:
            res = c.execute(update(audit_outbox).where(*cond).values(next_attempt_at=now + LEASE_SEC))
        return res.rowcount == 1

    def mark_failed(self, event_id: str, error: str) -> None:
        with self.engine.begin() as c:
            attempts = (c.execute(select(audit_outbox.c.attempts).where(audit_outbox.c.event_id == event_id)).scalar() or 0) + 1
            delay = min(BACKOFF_CAP_SEC, BACKOFF_BASE_SEC * 2 ** min(attempts, 10))
            c.execute(update(audit_outbox).where(audit_outbox.c.event_id == event_id).values(attempts=attempts, last_error=error[:500],
                                                                                              next_attempt_at=time.time() + delay))

    def mark_published(self, row: dict[str, Any], audit_hash: str, audit_index: int, on_published: Callable[[Connection, dict], None] | None) -> None:
        with self.engine.begin() as c:
            c.execute(update(audit_outbox).where(audit_outbox.c.event_id == row["event_id"]).values(
                status=PUBLISHED, audit_hash=audit_hash, audit_index=audit_index, published_at=time.time(), last_error=None))
            if on_published:
                on_published(c, {**row, "audit_hash": audit_hash, "audit_index": audit_index})


class OutboxDispatcher:
    """Publishes pending events. ``client_factory`` returns an httpx.AsyncClient (authenticated); ``audit_url`` is read lazily so tests can repoint it."""

    def __init__(self, outbox: AuditOutbox, audit_url: Callable[[], str], client: Callable[[], Any],
                 on_published: Callable[[Connection, dict], None] | None = None, interval: float = 5.0, stuck_after_sec: float = 300.0):
        self.outbox, self.audit_url, self.client = outbox, audit_url, client
        self.on_published, self.interval, self.stuck_after_sec = on_published, interval, stuck_after_sec
        self._task: asyncio.Task | None = None

    async def publish(self, row: dict[str, Any], force: bool = False) -> dict[str, Any] | None:
        """One attempt. Returns the published row, or None if the ledger did not acknowledge (the event stays queued)."""
        if not self.outbox.claim(row["event_id"], ignore_backoff=force):
            return None
        body = {"event_type": row["event_type"], "record_id": row["record_id"], "actor": row["actor"], "event_id": row["event_id"],
                "payload": json.loads(row["payload"])}
        try:
            r = await self.client().post(f"{self.audit_url()}/v1/entries", json=body)
            r.raise_for_status()
            h, idx = verify_ack(row, r.json())
        except Exception as exc:  # noqa: BLE001  any failure, including a bad acknowledgement, leaves the event queued
            self.outbox.mark_failed(row["event_id"], f"{type(exc).__name__}: {exc}")
            log.warning("audit_publish_failed", event_id=row["event_id"], event_type=row["event_type"], record_id=row["record_id"], error=str(exc))
            return None
        self.outbox.mark_published(row, h, idx, self.on_published)
        return {**row, "status": PUBLISHED, "audit_hash": h, "audit_index": idx}

    async def publish_now(self, event_id: str) -> dict[str, Any] | None:
        row = self.outbox.get(event_id)
        if row is None:
            return None
        if row["status"] == PUBLISHED:
            return row
        return await self.publish(row, force=True)

    async def drain_once(self, force: bool = False) -> dict[str, Any]:
        """Publish every due event. ``force`` (operator reconcile) ignores the retry back-off."""
        published = failed = 0
        now = time.time()
        for row in self.outbox.pending(limit=200):
            if row["next_attempt_at"] > now and not force:
                continue
            if await self.publish(row, force=force):
                published += 1
            else:
                failed += 1
        st = self.outbox.stats(self.stuck_after_sec)
        if st["stuck"]:
            log.error("audit_outbox_stuck", service=self.outbox.service, **st)  # alert on this log / the p2p_audit_outbox_* gauges
        return {"published": published, "failed": failed, **st}

    def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while True:
            try:
                await self.drain_once()
            except Exception as exc:  # noqa: BLE001  the loop must survive anything
                log.error("audit_dispatcher_error", error=str(exc))
            await asyncio.sleep(self.interval)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None
