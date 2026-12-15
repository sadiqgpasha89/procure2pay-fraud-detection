"""Issue #5: atomic per-invoice idempotency and the durable Tier-3 investigation queue, on SQLite *and* PostgreSQL (the supported Cloud SQL backend).

Every "instance" below is a separate DecisionStore with its own engine/connection pool and owner id, exactly like separate gateway replicas sharing a database."""
from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest

from p2p.common.models import (
    Action,
    CaseDossier,
    Decision,
    GraphFindings,
    InvestigationRequest,
    RiskAssessment,
    RiskClass,
    Route,
    TransactionIdentifiers,
)
from p2p.services.gateway.jobs import (
    DEAD,
    PENDING,
    RUNNING,
    SUCCEEDED,
    DecisionStore,
    InvestigationQueue,
    InvestigationWorker,
    audit_outbox_rows,
)


class Clock:
    def __init__(self, t: float = 1_000_000.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def advance(self, s: float) -> None:
        self.t += s


@pytest.fixture(params=["sqlite", "postgres"])
def db_url(request, tmp_path):
    if request.param == "sqlite":
        return f"sqlite:///{tmp_path / 'gw.sqlite'}"
    return request.getfixturevalue("postgres").new_db()


@pytest.fixture()
def clock():
    return Clock()


def instances(url, clock, n=3, lease=60.0):
    return [DecisionStore(url, owner=f"gw-{i}", lease_sec=lease, clock=clock) for i in range(n)]


@pytest.fixture()
def sc(engine, by_type):
    return engine.score(by_type["SHELL_VENDOR"][1])


def decision(sc, case_id="CASE-T-1", key=None) -> Decision:
    return Decision(invoice_id=sc.invoice_id, vendor_id=sc.vendor_id, idempotency_key=key or str(uuid.uuid5(uuid.NAMESPACE_URL, sc.invoice_id)), final_action=Action.HOLD_PAYMENT,
                    route=Route.INVESTIGATE, scoring=sc, case_id=case_id, requires_human_signoff=True)


def job_req(sc, case_id="CASE-T-1") -> InvestigationRequest:
    return InvestigationRequest(case_id=case_id, invoice_id=sc.invoice_id, vendor_id=sc.vendor_id, amount=sc.amount, po_reference=sc.po_reference, scoring=sc)


def event(sc) -> dict:
    return {"event_type": "DECISION_INVESTIGATE", "record_id": sc.invoice_id, "event_id": f"DECISION:{sc.invoice_id}", "payload": {"action": "HOLD_PAYMENT"}}


def dossier(case_id, sc) -> CaseDossier:
    return CaseDossier(case_id=case_id, timestamp="2026-01-01T00:00:00Z", transaction_identifiers=TransactionIdentifiers(invoice_id=sc.invoice_id, vendor_id=sc.vendor_id),
                       risk_assessment=RiskAssessment(composite_risk_score=0.9, classification=RiskClass.HIGH), graph_findings=GraphFindings(), agent_narrative="n",
                       recommended_action=Action.HOLD_PAYMENT, llm_provider="stub")


# ── atomic claim ──────────────────────────────────────────────────────────────
def test_fifty_concurrent_requests_across_three_instances_yield_exactly_one_owner(db_url, clock, sc):
    stores = instances(db_url, clock)
    barrier = threading.Barrier(50)

    def request(i):
        barrier.wait()
        return i % 3, stores[i % 3].claim(sc.invoice_id, "k")[0]

    with ThreadPoolExecutor(50) as ex:
        results = list(ex.map(request, range(50)))
    outcomes = [o for _, o in results]
    assert outcomes.count("OWNER") == 1 and outcomes.count("BUSY") == 49
    owner = stores[next(i for i, o in results if o == "OWNER")]
    assert owner.decide(decision(sc), [event(sc)], job_req(sc)) is True
    after = [stores[i % 3].claim(sc.invoice_id, "k") for i in range(50)]
    assert {o for o, _ in after} == {"DECIDED"} and {d.idempotency_key for _, d in after} == {decision(sc).idempotency_key}
    assert stores[0].counts() == {"DECIDED": 1}
    assert len(stores[1].outbox.pending()) == 1 and len(InvestigationQueue(stores[2]).list_jobs()) == 1  # one decision event, one job


def test_only_the_owner_can_commit_and_commit_is_once(db_url, clock, sc):
    a, b, _ = instances(db_url, clock)
    assert a.claim(sc.invoice_id, "k")[0] == "OWNER"
    assert b.decide(decision(sc), [event(sc)], job_req(sc)) is False  # never claimed
    assert a.decide(decision(sc), [event(sc)], job_req(sc)) is True
    assert a.decide(decision(sc), [event(sc)], job_req(sc)) is False  # a second commit is refused, not duplicated
    assert len(a.outbox.pending()) == 1 and len(InvestigationQueue(a).list_jobs()) == 1


def test_owner_that_loses_its_lease_cannot_create_a_second_decision(db_url, clock, sc):
    a, b, _ = instances(db_url, clock, lease=60)
    assert a.claim(sc.invoice_id, "k")[0] == "OWNER"
    assert b.claim(sc.invoice_id, "k")[0] == "BUSY"
    clock.advance(61)  # owner stalls / is killed past its lease
    assert b.claim(sc.invoice_id, "k")[0] == "OWNER"  # a waiter takes over
    assert a.decide(decision(sc, "CASE-STALE"), [event(sc)], job_req(sc, "CASE-STALE")) is False
    assert b.decide(decision(sc), [event(sc)], job_req(sc)) is True
    assert [j["case_id"] for j in InvestigationQueue(a).list_jobs()] == ["CASE-T-1"] and a.get(sc.invoice_id).case_id == "CASE-T-1"


def test_takeover_race_has_one_winner(db_url, clock, sc):
    stores = instances(db_url, clock, n=5, lease=10)
    stores[0].claim(sc.invoice_id, "k")
    clock.advance(11)
    barrier = threading.Barrier(5)

    def go(s):
        barrier.wait()
        return s.claim(sc.invoice_id, "k")[0]

    with ThreadPoolExecutor(5) as ex:
        assert sorted(ex.map(go, stores)).count("OWNER") == 1


def test_release_frees_the_claim_only_for_its_owner(db_url, clock, sc):
    a, b, _ = instances(db_url, clock)
    a.claim(sc.invoice_id, "k")
    b.release(sc.invoice_id)  # not the owner: no effect
    assert b.claim(sc.invoice_id, "k")[0] == "BUSY"
    a.release(sc.invoice_id)
    assert b.claim(sc.invoice_id, "k")[0] == "OWNER"


# ── durable queue ───────────────────────────────────────────────────────────────
def committed(db_url, clock, sc, n=3, **kw):
    stores = instances(db_url, clock, n=n)
    stores[0].claim(sc.invoice_id, "k")
    assert stores[0].decide(decision(sc), [event(sc)], job_req(sc), **kw)
    return stores, [InvestigationQueue(s, lease_sec=100, backoff_sec=2, clock=clock) for s in stores]


def test_a_job_is_claimed_by_exactly_one_worker(db_url, clock, sc):
    _, qs = committed(db_url, clock, sc, n=4)
    barrier = threading.Barrier(4)

    def go(q):
        barrier.wait()
        return q.claim_due()[0]

    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(go, qs))
    assert sum(len(r) for r in results) == 1
    job = qs[0].get("CASE-T-1")
    assert job["state"] == RUNNING and job["attempts"] == 1


def test_killed_worker_job_is_recovered_by_another_instance_after_lease_expiry(db_url, clock, sc):
    _, (qa, qb, _q) = committed(db_url, clock, sc)
    (job,) = qa.claim_due()[0]
    assert qb.claim_due() == ([], [])  # still leased by A
    clock.advance(101)  # A was killed: its lease lapses
    (job2,) = qb.claim_due()[0]
    assert job2["owner"] == qb.owner and job2["attempts"] == 2
    assert qa.succeed("CASE-T-1", "ref", []) is False  # the zombie cannot overwrite the new owner's job
    assert qb.succeed("CASE-T-1", "ref", [{"event_type": "CASE_DOSSIER_COMPILED", "record_id": "CASE-T-1", "event_id": "CASE_DOSSIER_COMPILED:CASE-T-1", "payload": {}}]) is True
    assert qb.get("CASE-T-1")["state"] == SUCCEEDED and qb.claim_due() == ([], [])


def test_retry_backoff_then_dead_letter_then_operator_requeue(db_url, clock, sc):
    _, (q, *_r) = committed(db_url, clock, sc, max_attempts=3)
    assert q.claim_due()[0][0]["attempts"] == 1
    assert q.fail("CASE-T-1", "boom 1") == PENDING
    assert q.claim_due() == ([], [])  # backing off (2 s)
    clock.advance(2.1)
    assert q.claim_due()[0][0]["attempts"] == 2
    assert q.fail("CASE-T-1", "boom 2") == PENDING
    clock.advance(3)
    assert q.claim_due() == ([], [])  # 4 s now
    clock.advance(1.5)
    assert q.claim_due()[0][0]["attempts"] == 3
    assert q.fail("CASE-T-1", "boom 3") == DEAD  # attempts exhausted → dead letter
    j = q.get("CASE-T-1")
    assert j["state"] == DEAD and j["last_error"] == "boom 3" and j["finished_at"]
    assert q.claim_due() == ([], [])  # never retried on its own
    dead_events = [e for e in audit_outbox_rows(q.engine) if e["event_type"] == "INVESTIGATION_FAILED"]
    assert len(dead_events) == 1 and dead_events[0]["event_id"] == "INVESTIGATION_FAILED:CASE-T-1:0"
    assert q.requeue("CASE-T-1") is True and q.requeue("CASE-T-1") is False
    assert q.claim_due()[0][0]["attempts"] == 1 and q.get("CASE-T-1")["generation"] == 1


def test_a_worker_that_dies_on_its_last_attempt_is_dead_lettered_not_retried_forever(db_url, clock, sc):
    _, (qa, qb, _q) = committed(db_url, clock, sc, max_attempts=1)
    qa.claim_due()
    clock.advance(101)
    claimed, dead = qb.claim_due()
    assert claimed == [] and [d["case_id"] for d in dead] == ["CASE-T-1"] and qb.get("CASE-T-1")["state"] == DEAD
    assert len([e for e in audit_outbox_rows(qb.engine) if e["event_type"] == "INVESTIGATION_FAILED"]) == 1


# ── worker: duplicate delivery and idempotent stages ──────────────────────────────────
class FakeCase:
    """First-write-wins like the real case service, and counts what reaches it."""

    def __init__(self):
        self.dossiers, self.attach_calls, self.flags = {}, 0, []

    async def get_case(self, case_id):
        return {"case_id": case_id, "dossier": self.dossiers[case_id].model_dump(mode="json", by_alias=True)} if case_id in self.dossiers else {"case_id": case_id, "dossier": None}

    async def attach_dossier(self, case_id, d):
        self.attach_calls += 1
        self.dossiers.setdefault(case_id, d)
        return {}

    async def set_investigation(self, case_id, status, error):
        self.flags.append((case_id, status, error))


def make_worker(q, case, sc, calls, fail_times=0):
    async def investigate(req):
        calls.append(req.case_id)
        if len(calls) <= fail_times:
            raise RuntimeError("A2A transport error")
        return dossier(req.case_id, sc)

    published = []

    async def publish(event_id):
        published.append(event_id)

    return InvestigationWorker(q, investigate, case, publish, interval=0.05), published


def test_duplicate_delivery_after_a_crash_does_not_duplicate_the_dossier_or_the_audit_event(db_url, clock, sc):
    _, (qa, qb, _q) = committed(db_url, clock, sc)
    case, calls = FakeCase(), []

    async def scenario():
        wa, _pa = make_worker(qa, case, sc, calls)
        wb, _pb = make_worker(qb, case, sc, calls)
        (job_a,) = qa.claim_due()[0]
        await wa.case.attach_dossier("CASE-T-1", dossier("CASE-T-1", sc))  # A attached the dossier, then was killed before marking the job done
        clock.advance(101)
        (job_b,) = qb.claim_due()[0]
        await wb.run_job(job_b)  # redelivery to B
        await wa.run_job(job_a)  # the zombie A wakes up and also finishes: must be harmless

    asyncio.run(scenario())
    assert calls == []  # nobody paid for a second investigation: the stage already completed
    assert case.attach_calls == 1 and len(case.dossiers) == 1
    done = [e for e in audit_outbox_rows(qa.engine) if e["event_type"] == "CASE_DOSSIER_COMPILED"]
    assert len(done) == 1 and qa.get("CASE-T-1")["state"] == SUCCEEDED


def test_worker_retries_a_failing_investigation_then_succeeds(db_url, clock, sc):
    _, (q, *_r) = committed(db_url, clock, sc)
    case, calls = FakeCase(), []
    worker, published = make_worker(q, case, sc, calls, fail_times=2)

    async def scenario():
        for _ in range(3):
            assert await worker.drain_once() == 1
            clock.advance(10)

    asyncio.run(scenario())
    j = q.get("CASE-T-1")
    assert calls == ["CASE-T-1"] * 3 and j["state"] == SUCCEEDED and j["attempts"] == 3 and j["dossier_ref"] and published == ["CASE_DOSSIER_COMPILED:CASE-T-1"]
    assert len(case.dossiers) == 1


def test_exhausted_retries_flag_the_case_and_requeue_recovers_it(db_url, clock, sc):
    _, (q, *_r) = committed(db_url, clock, sc, max_attempts=2)
    case, calls = FakeCase(), []
    worker, published = make_worker(q, case, sc, calls, fail_times=2)

    async def scenario():
        for _ in range(2):
            await worker.drain_once()
            clock.advance(10)
        assert q.get("CASE-T-1")["state"] == DEAD
        assert case.flags == [("CASE-T-1", "INVESTIGATION_FAILED", "RuntimeError: A2A transport error")]
        assert "INVESTIGATION_FAILED:CASE-T-1:0" in published
        assert q.requeue("CASE-T-1")
        await worker.drain_once()

    asyncio.run(scenario())
    assert q.get("CASE-T-1")["state"] == SUCCEEDED and len(case.dossiers) == 1


def test_wait_for_returns_when_the_job_finishes(db_url, clock, sc):
    _, (q, *_r) = committed(db_url, clock, sc)
    worker, _p = make_worker(q, FakeCase(), sc, [])

    async def scenario():
        worker.start()
        try:
            return await worker.wait_for("CASE-T-1", 5)
        finally:
            await worker.stop()

    assert asyncio.run(scenario())["state"] == SUCCEEDED


def test_legacy_decisions_table_is_carried_over(db_url, clock, sc):
    import sqlalchemy as sa
    eng = sa.create_engine(db_url)
    with eng.begin() as c:
        c.execute(sa.text("CREATE TABLE decisions (invoice_id VARCHAR(64) PRIMARY KEY, key VARCHAR(64), body TEXT)"))
        c.execute(sa.text("INSERT INTO decisions VALUES (:i, :k, :b)"), {"i": sc.invoice_id, "k": "k", "b": decision(sc).model_dump_json()})
    eng.dispose()
    (store,) = instances(db_url, clock, n=1)
    out, d = store.claim(sc.invoice_id, "k")
    assert out == "DECIDED" and d.invoice_id == sc.invoice_id
