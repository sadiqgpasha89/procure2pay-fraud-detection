"""Scoring engine = feature assembly + Tier 1 rules + Tier 2 models. Framework-free so it can be unit-tested,
embedded in a Beam/Dataflow DoFn, or packaged as a Vertex AI custom prediction container unchanged."""
from __future__ import annotations

import time

import structlog

from p2p.common.config import get_settings
from p2p.common.models import RiskClass, Route, ScoringResult
from p2p.common.ops import CircuitBreaker
from p2p.data.repository import Warehouse, open_warehouse
from p2p.features.builder import FeatureBuilder
from p2p.features.graph import KnowledgeGraph
from p2p.ml.drift_monitor import DriftGate, DriftPolicy, FeatureRecorder
from p2p.ml.governance import GovernanceStore
from p2p.ml.scorer import Tier2Scorer
from p2p.rules.engine import RuleEngine

log = structlog.get_logger(__name__)


def route_for(t1, t2) -> Route:
    """The one routing decision, shared by online scoring, batch replay and training/evaluation: only a clean Tier 1 and a LOW Tier 2 may auto-approve."""
    if t1.is_blocked:
        return Route.BLOCK
    if t1.incomplete or t2 is None or t2.classification is not RiskClass.LOW:
        return Route.INVESTIGATE
    return Route.APPROVE


class ScoringEngine:
    def __init__(self, wh: Warehouse | None = None, scorer: Tier2Scorer | None = None, governance: GovernanceStore | None = None, drift_policy: DriftPolicy | None = None):
        """`governance` switches on production behaviour: every scored vector is recorded for the drift job and every decision passes the drift response policy.
        Batch evaluation, training and benchmarks leave it off and measure the raw model."""
        s = get_settings()
        self.wh = wh or open_warehouse()
        self.builder = FeatureBuilder(self.wh, KnowledgeGraph.from_warehouse(self.wh))
        self.rules = RuleEngine()
        self.governance, self.drift_policy = governance, drift_policy or DriftPolicy.from_settings(s)
        self._release = self._build_release(scorer or Tier2Scorer.load(store=governance))
        self.breaker = CircuitBreaker("external_verification", s.CIRCUIT_FAIL_MAX, s.CIRCUIT_RESET_SEC, s.FALLBACK_RISK_PENALTY)
        self.simulate_outage = False  # test hook for spec edge case 8 (third-party API downtime)

    # The scorer, its drift gate and its observation recorder belong to one model release and are swapped together, so a request never mixes two releases.
    def _build_release(self, scorer: Tier2Scorer) -> tuple:
        if self.governance is None:
            return scorer, None, None
        order = scorer.b.feature_order
        return scorer, DriftGate(self.governance, scorer.b.version, self.drift_policy, order), FeatureRecorder(self.governance, scorer.b.version, order)

    @property
    def scorer(self) -> Tier2Scorer:
        return self._release[0]

    @property
    def gate(self) -> DriftGate | None:
        return self._release[1]

    @property
    def recorder(self) -> FeatureRecorder | None:
        return self._release[2]

    def refresh_release(self) -> bool:
        """Pick up a model or threshold set a risk owner has promoted since this instance loaded its release (governed environments only). True if the release changed."""
        if self.governance is None or get_settings().ENV == "dev":
            return False
        active = self.governance.active()
        if active is None or active.entry_id == self.scorer.entry_id:
            return False
        self._release = self._build_release(Tier2Scorer.load(store=self.governance))
        log.info("model_release_changed", entry=active.entry_id, bundle=active.bundle_version, tau1=active.tau1, tau2=active.tau2)
        return True

    def _external_bank_verification(self, vendor_id: str) -> bool:
        """Stand-in for a bank-validation / registry API call, protected by the circuit breaker."""
        if self.simulate_outage:
            raise TimeoutError("bank verification API timed out")
        return True

    def score(self, invoice_id: str) -> ScoringResult | None:
        t0 = time.perf_counter()
        tx = self.builder.load(invoice_id)
        if tx is None:
            return None
        self.breaker.call(self._external_bank_verification, tx.vendor.vendor_id, fallback=lambda *_: True)
        t1 = self.rules.evaluate(tx)
        scorer, gate, recorder = self._release
        t2 = scorer.score(tx.features, fallback_penalty=self.breaker.risk_penalty())
        route = route_for(t1, t2)
        drift = None
        if gate is not None:
            route, drift = gate.apply(route, invoice_id, tx.features)  # model drift / bad inputs can only send more cases to a human, never fewer
            recorder(invoice_id, tx.features, route)
        n = tx.norm
        return ScoringResult(invoice_id=invoice_id, vendor_id=tx.vendor.vendor_id, amount=n.invoice.base_amount if n and n.invoice and n.ok else 0.0,
                             currency=n.base_currency if n else tx.invoice.currency, original_amount=tx.invoice.total_amount, original_currency=tx.invoice.currency,
                             normalisation=n, po_reference=tx.invoice.po_id, route=route, tier1=t1, tier2=t2, features=tx.features, drift=drift,
                             total_latency_ms=round((time.perf_counter() - t0) * 1000, 3))
