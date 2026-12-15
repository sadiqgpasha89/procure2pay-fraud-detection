"""Issue #9: the drift monitor is part of the running decision service, not a helper.

Stable, marginal and severe distributions are injected into the production feature feed and scored through the production path (ScoringEngine with governance on:
observation recording + drift gate), with the state shared through the database exactly as separate scoring instances share it."""
from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from pathlib import Path

import httpx
import numpy as np
import pytest

from p2p.common.models import Action, Decision, Route
from p2p.ml.drift import psi
from p2p.ml.drift_monitor import (
    DISABLING,
    AlertSink,
    DriftEvaluator,
    DriftGate,
    DriftPolicy,
    DriftScheduler,
    evaluate_window,
    input_problems,
    sampled_for_review,
)
from p2p.ml.governance import GovernanceStore, make_engine
from p2p.services.scoring.engine import ScoringEngine

FIXTURE = json.loads((Path(__file__).parent.parent / "fixtures" / "eval_report_drift.json").read_text())["report"]


# ── building blocks ───────────────────────────────────────────────────────────────────────────────────────────
def profile_values(baseline: dict, target_psi: float, n: int) -> np.ndarray:
    """n values for one feature whose PSI against `baseline` is `target_psi`: mass is moved from the training proportions towards the top bin until the PSI matches."""
    e = np.asarray(baseline["expected"], dtype=float)
    edges = np.asarray(baseline["edges"], dtype=float)
    k = len(e)
    u = np.zeros(k)
    u[-1] = 1.0

    def props(t: float) -> np.ndarray:
        return (1 - t) * e + t * u

    def rep(a: np.ndarray) -> np.ndarray:
        c = np.floor(a * n).astype(int)
        frac = a * n - c
        c[np.argsort(-frac)[: n - c.sum()]] += 1  # largest-remainder rounding: no bin absorbs the rounding error
        mids = np.concatenate([[edges[0] - 1.0], (edges[:-1] + edges[1:]) / 2.0, [edges[-1] + 1.0]]) if len(edges) else np.array([0.0])
        return np.repeat(mids, c)

    def measured(t: float) -> float:
        return psi(baseline, rep(props(t)))
    lo, hi = 0.0, 0.999
    if target_psi > 0:
        for _ in range(60):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if measured(mid) < target_psi else (lo, mid)
    return rep(props((lo + hi) / 2 if target_psi > 0 else 0.0))


def rows_for(bundle, n: int, shifts: dict[str, float] | None = None, seed: int = 1) -> list[dict[str, float]]:
    rng = np.random.default_rng(seed)
    cols = {}
    for f in bundle.feature_order:
        v = profile_values(bundle.baseline[f], (shifts or {}).get(f, 0.0), n)
        rng.shuffle(v)
        cols[f] = v
    return [{f: float(cols[f][i]) for f in bundle.feature_order} for i in range(n)]


def inject(store: GovernanceStore, bundle, rows: list[dict], prefix: str = "INJ") -> None:
    for i, r in enumerate(rows):
        store.record_observation(bundle.version, f"{prefix}-{i}", r, bundle.feature_order, "APPROVE")


def policy(**kw) -> DriftPolicy:
    return dataclasses.replace(DriftPolicy.from_settings(), state_ttl_sec=0.0, **kw)  # ttl 0: every decision reads the shared state, like a fresh instance


def evaluate(store, bundle, pol=None, **kw) -> dict:
    pol = pol or policy()
    return DriftEvaluator(store, bundle, pol, AlertSink(store), **kw).run()


@pytest.fixture(params=["sqlite", "postgres"])
def db_url(request, tmp_path):
    if request.param == "sqlite":
        return f"sqlite:///{tmp_path}/gov.sqlite"
    return request.getfixturevalue("postgres").new_db()


@pytest.fixture()
def gov(db_url) -> GovernanceStore:
    return GovernanceStore(make_engine(db_url))


def instance(db_url: str) -> GovernanceStore:
    """Another scoring instance (or a restarted one): its own engine and connections on the same database."""
    return GovernanceStore(make_engine(db_url))


@pytest.fixture(scope="module")
def bundle(engine):
    return engine.scorer.b


@pytest.fixture(scope="module")
def pools(engine, by_type):
    """Invoices the raw model auto-approves, and ones it blocks."""
    approve, block = [], []
    for iid in by_type["LEGIT"][:300]:
        r = engine.score(iid)
        if r.route is Route.APPROVE and len(approve) < 40:
            approve.append(iid)
    for kind, ids in by_type.items():
        if kind != "LEGIT":
            for iid in ids:
                if engine.score(iid).route is Route.BLOCK and len(block) < 10:
                    block.append(iid)
    assert len(approve) >= 25 and block, "the synthetic world must contain auto-approvable and blocked invoices"
    return approve, block


def production(engine, store: GovernanceStore, **pol) -> ScoringEngine:
    """A production-mode scoring engine (recording + drift gate) sharing the heavy warehouse/graph/model objects of the session engine."""
    e = ScoringEngine.__new__(ScoringEngine)
    e.__dict__.update({k: v for k, v in engine.__dict__.items() if k != "_release"})
    e.governance, e.drift_policy = store, policy(**pol)
    e._release = e._build_release(engine.scorer)
    return e


# ── the response policy, driven through the production scoring path ──────────────────────────────────────────────
def test_stable_distribution_keeps_normal_auto_approval_and_no_alert(engine, bundle, pools, gov):
    approve, _ = pools
    inject(gov, bundle, rows_for(bundle, 600))
    ev = evaluate(gov, bundle)
    assert ev["state"] == "STABLE" and ev["max_psi"] < 0.10 and ev["sample_size"] == 600 and gov.alerts() == []
    prod = production(engine, gov)
    out = [prod.score(i) for i in approve]
    assert all(r.route is Route.APPROVE and r.drift.state == "STABLE" and not r.drift.route_overridden for r in out)


def test_marginal_shift_alerts_and_sends_a_deterministic_share_to_shadow_review(engine, bundle, pools, gov):
    approve, block = pools
    inject(gov, bundle, rows_for(bundle, 600, {"rolling_7d_spend_ratio": 0.16}))
    ev = evaluate(gov, bundle)
    assert ev["state"] == "MARGINAL_SHIFT" and 0.10 <= ev["max_psi"] < 0.25 and ev["worst_feature"] == "rolling_7d_spend_ratio"
    assert [a["state"] for a in gov.alerts()] == ["MARGINAL_SHIFT"]
    prod = production(engine, gov, marginal_review_fraction=0.5)
    out = {i: prod.score(i) for i in approve}
    expected = {i for i in approve if sampled_for_review(bundle.version, i, 0.5)}
    assert 0 < len(expected) < len(approve), "the sample must be a real subset for this test to mean anything"
    assert {i for i, r in out.items() if r.route is Route.INVESTIGATE} == expected  # exactly the deterministic sample, on every instance
    assert all(r.drift.action == "SHADOW_REVIEW" and r.drift.route_overridden for i, r in out.items() if i in expected)
    assert all(r.route is Route.APPROVE and not r.drift.route_overridden for i, r in out.items() if i not in expected)
    assert all(prod.score(i).route is Route.BLOCK for i in block)  # drift never relaxes a block


def test_severe_drift_cannot_silently_continue_model_driven_auto_approval(engine, bundle, pools, gov):
    approve, block = pools
    inject(gov, bundle, rows_for(bundle, 600, {"approver_concentration": 0.43}))
    ev = evaluate(gov, bundle)
    assert ev["state"] == "SEVERE_DRIFT" and ev["max_psi"] >= 0.25 and ev["worst_feature"] == "approver_concentration"
    prod = production(engine, gov)
    out = [prod.score(i) for i in approve]
    assert all(r.route is Route.INVESTIGATE and r.drift.route_overridden and r.drift.action == "AUTO_APPROVAL_DISABLED" for r in out)
    assert "approver_concentration" in " ".join(out[0].drift.reasons) and out[0].drift.max_psi >= 0.25 and out[0].drift.policy_version == prod.drift_policy.version
    assert all(prod.score(i).route is Route.BLOCK for i in block)
    # the downstream decision cannot release payment: an overridden approval becomes a held payment with an investigation
    r = out[0]
    d = Decision(invoice_id=r.invoice_id, vendor_id=r.vendor_id, idempotency_key="k", final_action=Action.HOLD_PAYMENT, route=r.route, scoring=r, audit_hash="h", audit_status="RECORDED")
    assert not d.payment_release_allowed
    from p2p.services.gateway.app import decision_event
    assert decision_event(r, "k", Action.HOLD_PAYMENT)["payload"]["drift"]["state"] == "SEVERE_DRIFT"  # the audit record says why


def test_committed_evaluation_report_severe_drift_is_a_regression_fixture(engine, bundle, pools, gov):
    """docs/EVAL_REPORT.md reports SEVERE_DRIFT (max PSI 0.427) on the held-out period. That exact profile, replayed through the production path, must hold approvals."""
    doc = Path(__file__).parents[2] / "docs" / "EVAL_REPORT.md"
    reported = json.loads(re.search(r"## ML drift.*?```json\n(.*?)\n```", doc.read_text(), re.DOTALL).group(1))
    assert reported == FIXTURE, "the evaluation report and the regression fixture have diverged: re-record the fixture deliberately"
    assert FIXTURE["overall"] == "SEVERE_DRIFT" and FIXTURE["max_psi"] == 0.427 and FIXTURE["worst_feature"] == "approver_concentration"

    inject(gov, bundle, rows_for(bundle, 800, FIXTURE["features_marginal_or_severe"]))
    ev = evaluate(gov, bundle)
    assert ev["state"] == "SEVERE_DRIFT" and ev["worst_feature"] == FIXTURE["worst_feature"] and ev["max_psi"] == pytest.approx(FIXTURE["max_psi"], abs=0.01)
    for f, v in FIXTURE["features_marginal_or_severe"].items():
        assert ev["features"][f]["psi"] == pytest.approx(v, abs=0.01), f
    assert {f for f, r in ev["features"].items() if r["severity"] != "STABLE"} == set(FIXTURE["features_marginal_or_severe"])
    alert = gov.alerts()[0]
    assert alert["severity"] == "CRITICAL" and alert["action"] == "AUTO_APPROVAL_DISABLED"
    prod = production(engine, gov)
    assert all(prod.score(i).route is not Route.APPROVE for i in pools[0])


# ── shared state: restarts and multiple instances ───────────────────────────────────────────────────────────────────
def test_drift_state_survives_restart_and_is_consistent_across_instances(engine, bundle, pools, db_url):
    approve, _ = pools
    a = instance(db_url)
    inject(a, bundle, rows_for(bundle, 600, {"approver_concentration": 0.43}))
    evaluate(a, bundle)  # the job ran on instance A only
    # instance B, started independently, applies the same verdict without having run anything itself
    b = production(engine, instance(db_url))
    assert b.gate.state().state == "SEVERE_DRIFT" and all(b.score(i).route is Route.INVESTIGATE for i in approve[:10])
    # "restart": every in-memory object is gone; a new process on the same database
    del a, b
    c = production(engine, instance(db_url))
    st = c.gate.state()
    assert st.state == "SEVERE_DRIFT" and st.max_psi >= 0.25 and all(c.score(i).route is Route.INVESTIGATE for i in approve[:10])
    # recovery is also shared: a new evaluation on a healthy window clears the state for every instance
    fresh = instance(db_url)
    fresh.engine.dispose()
    healthy = GovernanceStore(make_engine(db_url))
    from sqlalchemy import delete

    from p2p.ml.governance import feature_observations
    with healthy.engine.begin() as cx:
        cx.execute(delete(feature_observations))
    inject(healthy, bundle, rows_for(bundle, 600))
    evaluate(healthy, bundle)
    assert c.gate.state().state == "STABLE" and all(c.score(i).route is Route.APPROVE for i in approve[:10])


def test_gate_fails_closed_when_the_monitor_stops_or_its_state_is_unreadable(bundle, gov):
    class Clock:
        t = 1_000_000.0

        def __call__(self):
            return self.t
    clk = Clock()
    gov.clock = clk
    pol = policy()
    gate = DriftGate(gov, bundle.version, pol, bundle.feature_order, clock=clk)
    assert gate.state().state == "UNEVALUATED" and gate.apply(Route.APPROVE, "X", {f: 0.0 for f in bundle.feature_order})[0] is Route.APPROVE  # nothing to judge yet
    inject_rows = rows_for(bundle, 300)
    inject(gov, bundle, inject_rows)
    DriftEvaluator(gov, bundle, pol, clock=clk).run()
    assert gate.state().state == "STABLE"
    clk.t += pol.state_max_age_sec + 60  # the scheduler died three days ago
    st = gate.state()
    assert st.state == "MONITOR_STALE" and st.action == "AUTO_APPROVAL_DISABLED"
    assert gate.apply(Route.APPROVE, "X", {f: 0.0 for f in bundle.feature_order})[0] is Route.INVESTIGATE

    class Broken:
        def latest_evaluation(self, mv):
            raise RuntimeError("database down")
    never_known = DriftGate(Broken(), bundle.version, pol, bundle.feature_order)  # type: ignore[arg-type]
    assert never_known.state().state == "MONITOR_UNAVAILABLE" and never_known.apply(Route.APPROVE, "X", {f: 0.0 for f in bundle.feature_order})[0] is Route.INVESTIGATE

    class Flaky:
        def __init__(self):
            self.ev, self.down = {"model_version": bundle.version, "state": "STABLE", "evaluated_at": clk.t, "max_psi": 0.0, "sample_size": 300, "features": {}, "quality": []}, False

        def latest_evaluation(self, mv):
            if self.down:
                raise RuntimeError("blip")
            return self.ev
    flaky = Flaky()
    g2 = DriftGate(flaky, bundle.version, pol, bundle.feature_order, clock=clk)  # type: ignore[arg-type]
    assert g2.state().state == "STABLE"
    flaky.down = True
    assert g2.state(force=True).state == "STABLE"  # a blip keeps the last known verdict (which still ages out as above)


def test_a_rollback_to_a_stable_window_never_loosens_blocks_or_investigations(engine, bundle, pools, gov):
    prod = production(engine, gov)
    inject(gov, bundle, rows_for(bundle, 300))
    evaluate(gov, bundle)
    for i in pools[1]:
        assert prod.score(i).route is Route.BLOCK
    assert DISABLING == {"SEVERE_DRIFT", "MONITOR_STALE", "MONITOR_UNAVAILABLE"}


# ── per-transaction data quality ──────────────────────────────────────────────────────────────────────────────────────
def test_a_vector_the_model_was_not_trained_on_is_never_auto_approved_even_when_drift_is_stable(engine, bundle, pools, gov, monkeypatch):
    approve, _ = pools
    inject(gov, bundle, rows_for(bundle, 300))
    evaluate(gov, bundle)
    prod = production(engine, gov)
    real = prod.builder.load

    def with_features(change):
        def load(iid):
            tx = real(iid)
            f = dict(tx.features)
            change(f)
            return dataclasses.replace(tx, features=f)
        return load
    for name, change, needle in [("missing", lambda f: f.pop("amount_zscore_vendor"), "FEATURE_SCHEMA_MISMATCH"), ("extra", lambda f: f.update(brand_new=1.0), "FEATURE_SCHEMA_MISMATCH"),
                                 ("nan", lambda f: f.update(amount_zscore_vendor=float("nan")), "NON_FINITE_FEATURES")]:
        monkeypatch.setattr(prod.builder, "load", with_features(change))
        r = prod.score(approve[0])
        assert r.route is Route.INVESTIGATE and r.drift.route_overridden and needle in " ".join(r.drift.reasons), name
    monkeypatch.setattr(prod.builder, "load", real)
    assert prod.score(approve[0]).route is Route.APPROVE
    assert input_problems({f: 1.0 for f in bundle.feature_order}, bundle.feature_order) == []


# ── the evaluation's own quality checks ───────────────────────────────────────────────────────────────────────────────────
def test_schema_change_in_the_feed_is_severe(bundle, gov):
    rows = rows_for(bundle, 300)
    for r in rows[:20]:
        r.pop("approver_concentration")
    inject(gov, bundle, rows)
    ev = evaluate(gov, bundle)
    q = next(q for q in ev["quality"] if q["kind"] == "SCHEMA_CHANGE")
    assert ev["state"] == "SEVERE_DRIFT" and q["count"] == 20 and q["missing_features"] == ["approver_concentration"]


def test_missing_values_above_the_limit_are_severe_and_below_it_are_not(bundle, gov, db_url):
    rows = rows_for(bundle, 400)
    for r in rows[:4]:  # 1%: tolerated
        r["unit_price_ratio_vendor_hist"] = float("nan")
    inject(gov, bundle, rows)
    assert evaluate(gov, bundle)["state"] == "STABLE"
    other = instance(db_url)
    rows = rows_for(bundle, 400, seed=2)
    for r in rows[:40]:  # 10%
        r["unit_price_ratio_vendor_hist"] = float("nan")
    bundle2 = dataclasses.replace(bundle, version=bundle.version + "-b")
    inject(other, bundle2, rows)
    ev = evaluate(other, bundle2)
    q = next(q for q in ev["quality"] if q["kind"] == "MISSING_VALUES")
    assert ev["state"] == "SEVERE_DRIFT" and q["features"][0] == {"feature": "unit_price_ratio_vendor_hist", "missing_rate": 0.1}


def test_feed_outage_and_partial_coverage_are_detected_from_decided_invoices(bundle, gov):
    inject(gov, bundle, rows_for(bundle, 300))
    ev = evaluate(gov, bundle, decided_count=lambda a, b: 1000)  # 1000 invoices decided, 300 observed
    assert ev["state"] == "MARGINAL_SHIFT" and ev["coverage"] == 0.3 and [q["kind"] for q in ev["quality"]] == ["FEED_COVERAGE"]
    assert evaluate(gov, bundle, decided_count=lambda a, b: 300)["state"] == "STABLE"
    empty = GovernanceStore(make_engine("sqlite://"))
    ev = evaluate(empty, bundle, decided_count=lambda a, b: 500)
    assert ev["state"] == "SEVERE_DRIFT" and ev["quality"][0]["kind"] == "FEED_OUTAGE"


def test_too_few_observations_gives_no_verdict_but_does_not_block(engine, bundle, pools, gov):
    inject(gov, bundle, rows_for(bundle, 50, {"approver_concentration": 0.5}))  # a tiny, shifted sample must not decide anything
    ev = evaluate(gov, bundle)
    assert ev["state"] == "INSUFFICIENT_DATA" and ev["max_psi"] is None and ev["features"] == {}
    assert production(engine, gov).score(pools[0][0]).route is Route.APPROVE


def test_the_window_and_the_model_version_scope_what_is_evaluated(bundle, gov):
    old = rows_for(bundle, 300, {"approver_concentration": 0.5})
    inject(gov, bundle, old)
    other = dataclasses.replace(bundle, version="other-model")
    inject(gov, other, rows_for(bundle, 300))
    assert evaluate(gov, other)["state"] == "STABLE"  # the other model's baseline and observations only
    assert evaluate(gov, bundle)["state"] == "SEVERE_DRIFT"
    ev = evaluate_window(gov, bundle, policy(), now=gov.clock() + 10 * 24 * 3600)  # ten days later the same observations are outside the 7-day window
    assert ev["sample_size"] == 0 and ev["state"] == "INSUFFICIENT_DATA"


# ── alerts ─────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_alert_carries_model_feature_psi_sample_size_and_window_and_is_delivered(bundle, gov):
    sent = []

    def handler(req: httpx.Request) -> httpx.Response:
        sent.append(json.loads(req.content))
        return httpx.Response(202)
    inject(gov, bundle, rows_for(bundle, 400, {"approver_concentration": 0.43, "unit_price_ratio_vendor_hist": 0.41}))
    sink = AlertSink(gov, "https://alerts.example/hook", http=lambda: httpx.Client(transport=httpx.MockTransport(handler)))
    ev = DriftEvaluator(gov, bundle, policy(), sink).run()
    (body,) = sent
    assert body["model_version"] == bundle.version and body["state"] == "SEVERE_DRIFT" and body["sample_size"] == 400 and body["severity"] == "CRITICAL"
    assert body["window_start"] < body["window_end"] and body["policy_version"] == policy().version and body["action"] == "AUTO_APPROVAL_DISABLED"
    top = body["features"][0]
    assert top["feature"] == "approver_concentration" and top["psi"] == pytest.approx(0.43, abs=0.01) and top["wasserstein"] >= 0 and top["n"] == 400
    assert {f["feature"] for f in body["features"]} >= {"approver_concentration", "unit_price_ratio_vendor_hist"}
    stored = gov.alerts()[0]
    assert stored["delivery"] == {"ok": True, "status": 202} and stored["id"] == ev["alert_id"] and stored["features"] == body["features"]


def test_a_dead_webhook_never_fails_the_evaluation_and_is_recorded(bundle, gov):
    def boom(req):
        raise httpx.ConnectError("no route")
    inject(gov, bundle, rows_for(bundle, 300, {"approver_concentration": 0.43}))
    ev = DriftEvaluator(gov, bundle, policy(), AlertSink(gov, "https://alerts.example/hook", http=lambda: httpx.Client(transport=httpx.MockTransport(boom)))).run()
    assert ev["state"] == "SEVERE_DRIFT" and gov.latest_evaluation(bundle.version)["state"] == "SEVERE_DRIFT"  # the verdict is saved and enforced regardless
    assert gov.alerts()[0]["delivery"]["ok"] is False and "no route" in gov.alerts()[0]["delivery"]["error"]


# ── the schedule ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_exactly_one_instance_runs_each_interval(bundle, db_url):
    class Clock:
        t = 5_000_000.0

        def __call__(self):
            return self.t
    clk = Clock()
    stores = [GovernanceStore(make_engine(db_url), clock=clk) for _ in range(3)]
    inject(stores[0], bundle, rows_for(bundle, 250))
    scheds = [DriftScheduler(s, DriftEvaluator(s, bundle, policy(), clock=clk), interval_sec=3600, tick_sec=1, owner=f"i{n}", retry_sec=60) for n, s in enumerate(stores)]
    ran = lambda: [sc.tick_once() is not None for sc in scheds]
    assert sum(ran()) == 1  # first tick ever: due immediately, and only one instance gets it
    clk.t += 1800
    assert sum(ran()) == 0  # half an interval later: nothing is due
    clk.t += 1801
    assert sum(ran()) == 1  # the next interval: again exactly one, whichever instance asks first
    assert len(stores[0].evaluations(bundle.version)) == 2
    assert {e["run_by"] for e in stores[0].evaluations(bundle.version)} <= {"i0", "i1", "i2"}


def test_a_failed_run_is_retried_soon_not_after_a_whole_interval(bundle, gov):
    class Clock:
        t = 5_000_000.0

        def __call__(self):
            return self.t
    clk = Clock()
    gov.clock = clk
    ev = DriftEvaluator(gov, bundle, policy(), clock=clk)
    calls = {"n": 0}
    real = ev.run

    def flaky(run_by="x"):
        calls["n"] += 1
        if calls["n"] == 1:
            raise RuntimeError("warehouse unavailable")
        return real(run_by)
    ev.run = flaky  # type: ignore[method-assign]
    sc = DriftScheduler(gov, ev, interval_sec=86400, tick_sec=1, owner="i", retry_sec=300)
    assert sc.tick_once() is None and sc.failures == 1
    clk.t += 120
    assert sc.tick_once() is None and calls["n"] == 1  # not yet: back-off
    clk.t += 200
    assert sc.tick_once() is not None and calls["n"] == 2  # five minutes after the failure, not a day


def test_the_background_schedule_runs_on_its_own_interval(bundle, db_url):
    store = instance(db_url)
    inject(store, bundle, rows_for(bundle, 250))
    sc = DriftScheduler(store, DriftEvaluator(store, bundle, policy(), AlertSink(store)), interval_sec=0.4, tick_sec=0.05, owner="bg")

    async def go():
        sc.start()
        await asyncio.sleep(1.5)
        await sc.stop()
    asyncio.run(go())
    n = len(store.evaluations(bundle.version))
    assert 2 <= n <= 5, n  # ~1.5 s / 0.4 s: runs repeat on the configured interval, never on every tick


# ── observations ─────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_every_production_score_records_the_vector_once_and_a_failing_store_never_breaks_scoring(engine, bundle, pools, gov):
    approve, _ = pools
    prod = production(engine, gov)
    for i in approve[:5]:
        prod.score(i)
        prod.score(i)  # a re-score is not new evidence
    obs = gov.observations(bundle.version, 0, 4e9, 100)
    assert sorted(o["invoice_id"] for o in obs) == sorted(approve[:5]) and all(o["schema_ok"] and set(o["features"]) == set(bundle.feature_order) for o in obs)

    class Broken(GovernanceStore):
        def record_observation(self, *a, **k):
            raise RuntimeError("disk full")
    from p2p.ml.drift_monitor import OBSERVATION_ERRORS, FeatureRecorder
    before = OBSERVATION_ERRORS._value.get()
    prod._release = (prod.scorer, prod.gate, FeatureRecorder(Broken(gov.engine), bundle.version, bundle.feature_order))
    assert prod.score(approve[6]).route is Route.APPROVE  # scoring is unaffected …
    assert OBSERVATION_ERRORS._value.get() == before + 1  # … and the loss is counted (the coverage check turns a sustained loss into an alert)


def test_the_unmonitored_engine_used_for_batch_evaluation_is_unchanged(engine, pools):
    assert engine.governance is None and engine.gate is None and engine.score(pools[0][0]).drift is None
