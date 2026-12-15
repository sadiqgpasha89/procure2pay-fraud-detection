"""Production drift monitoring and the response policy it drives (issue #9).

  record   the scoring service stores every feature vector it feeds the model (`GovernanceStore.record_observation`)
  evaluate a scheduled job compares the last DRIFT_WINDOW_HOURS of vectors with the exact bundle's training baseline (PSI + Wasserstein per feature) and runs
           data-quality checks (feature schema, missing values, observation coverage); the verdict is saved in the shared database, published as metrics, and
           alerted with model version, features, PSI, sample size and time window
  respond  every scoring instance reads that shared verdict (cached a few seconds) and applies the versioned response policy to each decision:

      STABLE / INSUFFICIENT_DATA / UNEVALUATED   normal routing
      MARGINAL_SHIFT                             a deterministic share of would-be auto-approvals goes to a human (shadow review) + alert
      SEVERE_DRIFT (PSI >= 0.25, schema change, missing data, no observations)   model-driven auto-approval is disabled: nothing is approved by the model
      MONITOR_STALE / MONITOR_UNAVAILABLE        the monitor stopped, or its state cannot be read and was never known: treated like SEVERE (fail closed)

  Tier-1 BLOCKs and Tier-2 INVESTIGATE routes are never relaxed by any drift state; the policy can only send more cases to a human.
"""
from __future__ import annotations

import asyncio
import hashlib
import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import httpx
import structlog
from prometheus_client import Counter, Gauge

from p2p.common.config import Settings, get_settings
from p2p.common.models import DriftDecision, Route
from p2p.ml.drift import MARGINAL_PSI, SEVERE_PSI, drift_report
from p2p.ml.governance import GovernanceStore

log = structlog.get_logger(__name__)

POLICY_NAME = "drift-policy-1"
STABLE, INSUFFICIENT, MARGINAL, SEVERE = "STABLE", "INSUFFICIENT_DATA", "MARGINAL_SHIFT", "SEVERE_DRIFT"
UNEVALUATED, STALE, UNAVAILABLE = "UNEVALUATED", "MONITOR_STALE", "MONITOR_UNAVAILABLE"
STATES = (STABLE, INSUFFICIENT, MARGINAL, SEVERE, UNEVALUATED, STALE, UNAVAILABLE)
_RANK = {STABLE: 1, MARGINAL: 2, SEVERE: 3}
DISABLING = {SEVERE, STALE, UNAVAILABLE}

DRIFT_STATUS = Gauge("p2p_drift_status", "1 for the current drift state of a model version", ["model_version", "state"])
DRIFT_PSI = Gauge("p2p_drift_psi", "Population stability index per feature (last evaluation)", ["model_version", "feature"])
DRIFT_MAX_PSI = Gauge("p2p_drift_max_psi", "Largest per-feature PSI (last evaluation)", ["model_version"])
DRIFT_SAMPLES = Gauge("p2p_drift_sample_size", "Observations used by the last evaluation", ["model_version"])
DRIFT_LAST_EVAL = Gauge("p2p_drift_last_evaluation_timestamp_seconds", "When the drift state was last evaluated", ["model_version"])
DRIFT_QUALITY = Gauge("p2p_drift_quality_issues", "Data-quality issues found by the last evaluation", ["model_version", "kind"])
DRIFT_GATE = Counter("p2p_drift_gate_total", "Drift response policy outcomes for would-be auto-approvals", ["action"])
OBSERVATION_ERRORS = Counter("p2p_drift_observation_errors_total", "Feature observations that could not be stored")
EVALUATION_RUNS = Counter("p2p_drift_evaluations_total", "Drift evaluations run", ["outcome"])


@dataclass(frozen=True)
class DriftPolicy:
    window_hours: float = 168.0
    min_samples: int = 200
    max_samples: int = 5000
    max_missing_rate: float = 0.02
    min_coverage: float = 0.9
    marginal_review_fraction: float = 0.10
    state_ttl_sec: float = 5.0
    state_max_age_sec: float = 259200.0

    @classmethod
    def from_settings(cls, s: Settings | None = None) -> DriftPolicy:
        s = s or get_settings()
        return cls(s.DRIFT_WINDOW_HOURS, s.DRIFT_MIN_SAMPLES, s.DRIFT_MAX_SAMPLES, s.DRIFT_MAX_MISSING_RATE, s.DRIFT_MIN_COVERAGE, s.DRIFT_MARGINAL_REVIEW_FRACTION,
                   s.DRIFT_STATE_TTL_SEC, s.DRIFT_STATE_MAX_AGE_SEC)

    @property
    def version(self) -> str:
        params = f"{MARGINAL_PSI}|{SEVERE_PSI}|{self.window_hours}|{self.min_samples}|{self.max_missing_rate}|{self.min_coverage}|{self.marginal_review_fraction}|{self.state_max_age_sec}"
        return f"{POLICY_NAME}+{hashlib.sha1(params.encode()).hexdigest()[:8]}"


def iso(ts: float | None) -> str | None:
    return datetime.fromtimestamp(ts, UTC).isoformat() if ts is not None else None


def _finite(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# ── evaluation ──────────────────────────────────────────────────────────────────────────────────────────
def evaluate_window(store: GovernanceStore, bundle, policy: DriftPolicy, now: float, decided_count: int | None = None) -> dict[str, Any]:
    """Compare recent production features with the bundle's own training baseline and check the data feeding the model. Pure: returns the verdict, writes nothing."""
    mv, order = bundle.version, list(bundle.feature_order)
    since = now - policy.window_hours * 3600.0
    in_window = store.observation_count(mv, since, now)
    obs = store.observations(mv, since, now, policy.max_samples)
    n = len(obs)
    quality: list[dict[str, Any]] = []

    bad = [o for o in obs if not o["schema_ok"]]
    if bad:
        seen = set().union(*[set(o["features"]) for o in bad])
        quality.append({"kind": "SCHEMA_CHANGE", "severity": SEVERE, "count": len(bad), "missing_features": sorted(set(order) - seen)[:20],
                        "unexpected_features": sorted(seen - set(order))[:20],
                        "detail": f"{len(bad)} of {n} observations do not carry exactly the features the model was trained on"})
    cols: dict[str, list[float]] = {f: [] for f in order}
    missing = {f: 0 for f in order}
    for o in obs:
        for f in order:
            v = o["features"].get(f)
            if _finite(v):
                cols[f].append(float(v))
            else:
                missing[f] += 1
    rates = {f: (missing[f] / n if n else 0.0) for f in order}
    over = sorted(((f, r) for f, r in rates.items() if r > policy.max_missing_rate), key=lambda x: -x[1])
    if over:
        quality.append({"kind": "MISSING_VALUES", "severity": SEVERE, "features": [{"feature": f, "missing_rate": round(r, 4)} for f, r in over[:10]],
                        "detail": f"{len(over)} feature(s) are missing or non-finite in more than {policy.max_missing_rate:.0%} of observations"})
    coverage = None
    if decided_count is not None and decided_count >= 50:
        coverage = in_window / decided_count
        if in_window == 0:
            quality.append({"kind": "FEED_OUTAGE", "severity": SEVERE, "detail": f"{decided_count} invoices were decided in the window but no feature observation was stored"})
        elif coverage < policy.min_coverage:
            quality.append({"kind": "FEED_COVERAGE", "severity": MARGINAL, "coverage": round(coverage, 4),
                            "detail": f"only {in_window} of {decided_count} decided invoices have an observation ({coverage:.0%} < {policy.min_coverage:.0%})"})

    features: dict[str, dict[str, Any]] = {}
    drift_state, max_psi, worst = INSUFFICIENT, None, ""
    if n >= policy.min_samples:
        rep = drift_report(bundle.baseline, cols)
        features = {f: {**row, "n": len(cols[f]), "missing_rate": round(rates[f], 4)} for f, row in rep.per_feature.items()}
        drift_state, max_psi, worst = rep.overall, rep.max_psi, rep.worst_feature

    state = drift_state
    for q in quality:
        if _RANK.get(q["severity"], 0) > _RANK.get(state, 0):
            state = q["severity"]
    reasons = [f"PSI {f} = {r['psi']} ({r['severity']})" for f, r in sorted(features.items(), key=lambda kv: -kv[1]["psi"]) if r["severity"] != STABLE][:10]
    reasons += [f"{q['kind']}: {q['detail']}" for q in quality]
    if state == INSUFFICIENT:
        reasons.append(f"only {n} observations in the window (< {policy.min_samples}): no drift verdict yet")
    return {"state": state, "drift_state": drift_state, "max_psi": max_psi, "worst_feature": worst or None, "sample_size": n, "observations_in_window": in_window,
            "decided_in_window": decided_count, "coverage": None if coverage is None else round(coverage, 4), "features": features, "quality": quality, "reasons": reasons,
            "window_start": iso(since), "window_end": iso(now), "window_hours": policy.window_hours, "model_version": mv, "policy_version": policy.version,
            "baseline_features": len(bundle.baseline)}


def action_for(state: str, policy: DriftPolicy) -> str:
    if state in DISABLING:
        return "AUTO_APPROVAL_DISABLED"
    if state == MARGINAL:
        return f"SHADOW_REVIEW:{policy.marginal_review_fraction:.0%}"
    return "NONE"


def publish_metrics(ev: dict[str, Any]) -> None:
    mv = ev["model_version"]
    for st in STATES:
        DRIFT_STATUS.labels(mv, st).set(1.0 if st == ev["state"] else 0.0)
    for f, row in (ev.get("features") or {}).items():
        DRIFT_PSI.labels(mv, f).set(row["psi"])
    DRIFT_MAX_PSI.labels(mv).set(ev.get("max_psi") or 0.0)
    DRIFT_SAMPLES.labels(mv).set(ev.get("sample_size") or 0)
    if ev.get("evaluated_at"):
        DRIFT_LAST_EVAL.labels(mv).set(ev["evaluated_at"])
    kinds = {q["kind"] for q in ev.get("quality") or []}
    for k in ("SCHEMA_CHANGE", "MISSING_VALUES", "FEED_OUTAGE", "FEED_COVERAGE"):
        DRIFT_QUALITY.labels(mv, k).set(1.0 if k in kinds else 0.0)


def build_alert(ev: dict[str, Any], policy: DriftPolicy) -> dict[str, Any]:
    affected = [{"feature": f, "psi": r["psi"], "wasserstein": r["wasserstein"], "severity": r["severity"], "n": r["n"]}
                for f, r in sorted((ev.get("features") or {}).items(), key=lambda kv: -kv[1]["psi"]) if r["severity"] != STABLE]
    return {"model_version": ev["model_version"], "state": ev["state"], "max_psi": ev["max_psi"], "worst_feature": ev["worst_feature"], "sample_size": ev["sample_size"],
            "window_start": ev["window_start"], "window_end": ev["window_end"], "features": affected, "quality": ev["quality"], "reasons": ev["reasons"],
            "policy_version": policy.version, "action": action_for(ev["state"], policy)}


class AlertSink:
    """An alert is stored (operator dashboard), logged at ERROR/WARNING with every field (a log-based alert in Cloud Monitoring picks it up) and, if configured, POSTed."""

    def __init__(self, store: GovernanceStore, webhook_url: str = "", http: Callable[[], httpx.Client] | None = None):
        self.store, self.webhook_url, self._http = store, webhook_url, http or (lambda: httpx.Client(timeout=5.0))

    def send(self, body: dict[str, Any]) -> int:
        severity = "CRITICAL" if body["state"] in DISABLING else "WARNING"
        alert_id = self.store.add_alert(body["model_version"], severity, body["state"], body)
        (log.error if severity == "CRITICAL" else log.warning)("drift_alert", alert_id=alert_id, severity=severity, **body)
        if self.webhook_url:
            delivery: dict[str, Any]
            try:
                with self._http() as c:
                    r = c.post(self.webhook_url, json={"alert_id": alert_id, "severity": severity, **body})
                delivery = {"ok": r.is_success, "status": r.status_code}
            except Exception as exc:  # noqa: BLE001 - the alert is already stored and logged; a dead webhook must not fail the evaluation
                delivery = {"ok": False, "error": str(exc)[:300]}
                log.error("drift_alert_delivery_failed", alert_id=alert_id, error=str(exc))
            self.store.set_alert_delivery(alert_id, delivery)
        return alert_id


class DriftEvaluator:
    def __init__(self, store: GovernanceStore, bundle, policy: DriftPolicy, sink: AlertSink | None = None, decided_count: Callable[[float, float], int | None] | None = None,
                 clock: Callable[[], float] = time.time):
        self.store, self.bundle, self.policy, self.sink, self.decided_count, self.clock = store, bundle, policy, sink, decided_count, clock

    def use_bundle(self, bundle) -> None:
        self.bundle = bundle

    def run(self, run_by: str = "scheduler") -> dict[str, Any]:
        now = self.clock()
        decided = None
        if self.decided_count:
            try:
                decided = self.decided_count(now - self.policy.window_hours * 3600.0, now - 600.0)  # the last minutes are still in flight
            except Exception as exc:  # noqa: BLE001
                log.warning("drift_decided_count_unavailable", error=str(exc))
        ev = evaluate_window(self.store, self.bundle, self.policy, now, decided)
        ev = {**ev, "run_by": run_by, "action": action_for(ev["state"], self.policy)}
        ev["id"] = self.store.save_evaluation(ev["model_version"], ev["state"], ev["max_psi"], ev["sample_size"], {k: v for k, v in ev.items() if k not in ("id",)}, at=now)
        ev["evaluated_at"] = now
        publish_metrics(ev)
        EVALUATION_RUNS.labels(ev["state"]).inc()
        log.info("drift_evaluated", model_version=ev["model_version"], state=ev["state"], max_psi=ev["max_psi"], sample_size=ev["sample_size"], action=ev["action"])
        if self.sink and ev["state"] in (MARGINAL, SEVERE):
            ev["alert_id"] = self.sink.send(build_alert(ev, self.policy))
        return ev


# ── response policy ────────────────────────────────────────────────────────────────────────────────────────────
def sampled_for_review(model_version: str, invoice_id: str, fraction: float) -> bool:
    """Deterministic, so every instance and every replay agrees on which invoices are in the shadow-review sample."""
    return int(hashlib.sha256(f"{model_version}:{invoice_id}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < fraction


def input_problems(features: dict[str, Any], expected: list[str]) -> list[str]:
    """Per-transaction guard: a vector the model was not trained on (a changed schema, a missing or non-finite value) is never auto-approved."""
    out: list[str] = []
    miss, extra = sorted(set(expected) - set(features)), sorted(set(features) - set(expected))
    if miss or extra:
        out.append(f"FEATURE_SCHEMA_MISMATCH missing={miss[:5]} unexpected={extra[:5]}")
    bad = sorted(k for k in expected if k in features and not _finite(features[k]))
    if bad:
        out.append(f"NON_FINITE_FEATURES {bad[:5]}")
    return out


class DriftGate:
    """Applies the response policy to one decision. State comes from the shared database (cached `state_ttl_sec`), so all instances agree and a restart changes nothing."""

    def __init__(self, store: GovernanceStore, model_version: str, policy: DriftPolicy, expected_features: list[str], clock: Callable[[], float] = time.time):
        self.store, self.mv, self.policy, self.expected, self.clock = store, model_version, policy, list(expected_features), clock
        self._ev: dict[str, Any] | None = None
        self._known, self._read_at = False, -1e18
        self._lock = threading.Lock()

    def _refresh(self, force: bool = False) -> None:
        now = self.clock()
        if not force and now - self._read_at < self.policy.state_ttl_sec:
            return
        with self._lock:
            if not force and self.clock() - self._read_at < self.policy.state_ttl_sec:
                return
            try:
                self._ev, self._known = self.store.latest_evaluation(self.mv), True
                if self._ev:
                    publish_metrics(self._ev)  # every instance reports the shared state, whichever instance ran the job
            except Exception as exc:  # noqa: BLE001
                log.error("drift_state_unreadable", model_version=self.mv, error=str(exc))
            self._read_at = self.clock()  # also after a failure: do not hammer a database that is down

    def state(self, force: bool = False) -> DriftDecision:
        self._refresh(force)
        base = dict(policy_version=self.policy.version, model_version=self.mv)
        if not self._known:
            return DriftDecision(state=UNAVAILABLE, action="AUTO_APPROVAL_DISABLED", reasons=["the drift state cannot be read and has never been known: auto-approval disabled"], **base)
        ev = self._ev
        if ev is None:
            return DriftDecision(state=UNEVALUATED, reasons=["no drift evaluation exists yet for this model version"], **base)
        age = self.clock() - ev["evaluated_at"]
        common = dict(evaluated_at=iso(ev["evaluated_at"]), max_psi=ev.get("max_psi"), worst_feature=ev.get("worst_feature"), sample_size=ev.get("sample_size"), **base)
        if age > self.policy.state_max_age_sec:
            return DriftDecision(state=STALE, action="AUTO_APPROVAL_DISABLED", reasons=[f"the last drift evaluation is {age / 3600:.1f} h old (limit {self.policy.state_max_age_sec / 3600:.0f} h): the monitor has stopped"], **common)
        return DriftDecision(state=ev["state"], action=action_for(ev["state"], self.policy), reasons=list(ev.get("reasons") or [])[:5], **common)

    def apply(self, route: Route, invoice_id: str, features: dict[str, Any]) -> tuple[Route, DriftDecision]:
        d = self.state()
        problems = input_problems(features, self.expected)
        if route is not Route.APPROVE:
            return route, d.model_copy(update={"reasons": d.reasons + problems}) if problems else d
        if problems:
            DRIFT_GATE.labels("INPUT_QUALITY_HOLD").inc()
            return Route.INVESTIGATE, d.model_copy(update={"action": "AUTO_APPROVAL_DISABLED", "route_overridden": True, "reasons": problems + d.reasons})
        if d.state in DISABLING:
            DRIFT_GATE.labels("AUTO_APPROVAL_DISABLED").inc()
            return Route.INVESTIGATE, d.model_copy(update={"route_overridden": True})
        if d.state == MARGINAL and sampled_for_review(self.mv, invoice_id, self.policy.marginal_review_fraction):
            DRIFT_GATE.labels("SHADOW_REVIEW").inc()
            return Route.INVESTIGATE, d.model_copy(update={"route_overridden": True, "action": "SHADOW_REVIEW"})
        DRIFT_GATE.labels("PASS").inc()
        return route, d


class FeatureRecorder:
    """Stores the vector the model saw. Never raises into the scoring path; failures are counted and the drift job's coverage check turns a sustained loss into an alert."""

    def __init__(self, store: GovernanceStore, model_version: str, expected_features: list[str]):
        self.store, self.mv, self.expected = store, model_version, list(expected_features)

    def __call__(self, invoice_id: str, features: dict[str, Any], route: Route) -> None:
        try:
            self.store.record_observation(self.mv, invoice_id, features, self.expected, route.value)
        except Exception as exc:  # noqa: BLE001
            OBSERVATION_ERRORS.inc()
            log.error("drift_observation_failed", invoice_id=invoice_id, error=str(exc))


class DriftScheduler:
    """Runs the evaluation on the configured schedule. Every scoring instance ticks, the database lease lets exactly one of them run each interval; a failed run is
    retried after `retry_sec` instead of waiting a whole interval."""

    def __init__(self, store: GovernanceStore, evaluator: DriftEvaluator, interval_sec: float, tick_sec: float, owner: str, retry_sec: float = 300.0,
                 before_tick: Callable[[], Any] | None = None):
        self.store, self.evaluator, self.interval, self.tick, self.owner, self.retry = store, evaluator, interval_sec, tick_sec, owner, retry_sec
        self.before_tick = before_tick
        self._task: asyncio.Task | None = None
        self.runs, self.failures = 0, 0

    @property
    def name(self) -> str:  # one schedule per model version: a promoted model is evaluated on its own clock
        return f"drift-evaluation:{self.evaluator.bundle.version}"

    def tick_once(self) -> dict[str, Any] | None:
        if self.before_tick:
            self.before_tick()
        if not self.store.try_lease(self.name, self.interval, self.owner):
            return None
        try:
            ev = self.evaluator.run(run_by=self.owner)
            self.runs += 1
            return ev
        except Exception as exc:  # noqa: BLE001
            self.failures += 1
            EVALUATION_RUNS.labels("FAILED").inc()
            log.error("drift_evaluation_failed", error=str(exc))
            self.store.defer_lease(self.name, self.interval - self.retry)  # run again in `retry_sec`
            return None

    def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def _loop(self) -> None:
        while True:
            try:
                await asyncio.to_thread(self.tick_once)
            except Exception as exc:  # noqa: BLE001 - a database blip must not end the schedule
                log.error("drift_scheduler_error", error=str(exc))
            await asyncio.sleep(self.tick)

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
