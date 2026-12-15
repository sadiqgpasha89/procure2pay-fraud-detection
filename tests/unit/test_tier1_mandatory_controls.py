"""Issue #1: three-way match and segregation-of-duties are non-waivable Tier-1 controls, and a rule that cannot run never produces a pass."""
from __future__ import annotations

import dataclasses
from datetime import timedelta

import pytest

from p2p.common.models import Route
from p2p.features.builder import FeatureBuilder
from p2p.features.graph import KnowledgeGraph
from p2p.rules.engine import (
    DualApproval,
    GoodsReceiptThreeWayMatch,
    PurchaseOrderApproval,
    PurchaseOrderRequired,
    PurchaseOrderValid,
    RuleEngine,
    default_rules,
    policy_version,
)
from p2p.services.scoring.engine import ScoringEngine, route_for


@pytest.fixture(scope="module")
def builder(wh):
    return FeatureBuilder(wh, KnowledgeGraph.from_warehouse(wh))


@pytest.fixture(scope="module")
def clean(wh, builder, by_type):
    """A legit invoice that passes every Tier-1 control (the baseline each test mutates)."""
    eng = RuleEngine()
    for iid in by_type["LEGIT"]:
        tx = builder.load(iid)
        if not eng.evaluate(tx).is_blocked and tx.invoice.total_amount < 40_000:
            return tx
    pytest.fail("no clean legit invoice in the synthetic world")


def renorm(tx):
    """Tests mutate a built TxContext; the base-currency view must follow the mutation exactly as the builder would have produced it."""
    from p2p.common.fx import get_doa, get_normaliser
    return dataclasses.replace(tx, norm=get_normaliser().normalise(tx.invoice, tx.po, tx.gr, get_doa()))


def _viol(tx):
    return set(RuleEngine().evaluate(renorm(tx)).violations)


def test_clean_invoice_passes(clean):
    r = RuleEngine().evaluate(clean)
    assert not r.is_blocked and not r.incomplete and not r.errors and r.policy_version


def test_missing_po_is_blocked(clean):
    tx = dataclasses.replace(clean, invoice=clean.invoice.model_copy(update={"po_id": None}), po=None, gr=None)
    assert "PO_MISSING" in _viol(tx)


def test_unknown_po_vendor_mismatch_future_po_and_bad_amount(clean):
    inv = clean.invoice
    assert "PO_INVALID" in _viol(dataclasses.replace(clean, po=None))
    assert "PO_INVALID" in _viol(dataclasses.replace(clean, po=clean.po.model_copy(update={"vendor_id": "V-OTHER"})))
    assert "PO_INVALID" in _viol(dataclasses.replace(clean, po=clean.po.model_copy(update={"issued_at": inv.invoice_date + timedelta(days=1)})))
    assert "PO_INVALID" in _viol(dataclasses.replace(clean, po=clean.po.model_copy(update={"amount": 0.0})))
    assert "CURRENCY_MISMATCH" in _viol(dataclasses.replace(clean, po=clean.po.model_copy(update={"currency": "EUR"})))  # was PO_INVALID: now its own control, with the economic variance


def test_missing_late_and_short_goods_receipt(clean):
    code = "GOODS_RECEIPT_MISSING_LATE_OR_SHORT"
    assert code in _viol(dataclasses.replace(clean, gr=None))
    late = dataclasses.replace(clean, gr=None, gr_late=clean.gr.model_copy(update={"received_at": clean.invoice.invoice_date + timedelta(days=2)}))
    r = RuleEngine().evaluate(renorm(late))
    assert code in r.violations and "after the invoice date" in " ".join(r.messages)
    short = dataclasses.replace(clean, gr=clean.gr.model_copy(update={"received_amount": clean.invoice.total_amount * 0.80}))
    assert code in _viol(short)


@pytest.mark.parametrize("coverage,blocked", [(0.949, True), (0.95, False), (1.0, False)])
def test_gr_coverage_boundary(clean, coverage, blocked):
    tx = dataclasses.replace(clean, gr=clean.gr.model_copy(update={"received_amount": clean.invoice.total_amount * coverage}))
    assert ("GOODS_RECEIPT_MISSING_LATE_OR_SHORT" in _viol(tx)) is blocked


def test_creator_equals_approver_and_missing_approver(clean):
    sod = "PO_NOT_APPROVED_OR_SOD_VIOLATION"
    assert sod in _viol(dataclasses.replace(clean, po=clean.po.model_copy(update={"approved_by": clean.po.created_by})))
    assert sod in _viol(dataclasses.replace(clean, po=clean.po.model_copy(update={"approved_by": None})))


@pytest.mark.parametrize("amount,second,blocked", [(49_999.99, None, False), (50_000.0, None, True), (50_000.0, "EMP-X", False), (120_000.0, None, True)])
def test_dual_approval_boundary(clean, amount, second, blocked):
    po = clean.po.model_copy(update={"amount": amount, "second_approved_by": second, "approved_by": "EMP-A", "created_by": "EMP-C"})
    inv = clean.invoice.model_copy(update={"total_amount": amount})
    tx = dataclasses.replace(clean, po=po, invoice=inv, gr=clean.gr.model_copy(update={"received_amount": amount}))
    assert ("DUAL_APPROVAL_REQUIRED" in _viol(tx)) is blocked


def test_second_approver_must_be_independent(clean):
    po = clean.po.model_copy(update={"amount": 80_000.0, "approved_by": "EMP-A", "created_by": "EMP-C", "second_approved_by": "EMP-A"})
    assert "DUAL_APPROVAL_REQUIRED" in _viol(dataclasses.replace(clean, po=po, invoice=clean.invoice.model_copy(update={"total_amount": 80_000.0})))


@pytest.mark.parametrize("rule_cls", [PurchaseOrderRequired, PurchaseOrderValid, GoodsReceiptThreeWayMatch, PurchaseOrderApproval, DualApproval])
def test_a_crashing_mandatory_rule_fails_closed(clean, rule_cls, monkeypatch):
    def boom(self, tx):
        raise RuntimeError("dependency down")
    monkeypatch.setattr(rule_cls, "check", boom)
    r = RuleEngine().evaluate(clean)
    assert r.incomplete and not r.is_blocked
    assert rule_cls().name in r.errors and r.manual_review_required
    assert any("could not be evaluated" in m for m in r.messages)


def test_one_crashing_rule_does_not_hide_other_violations(clean, monkeypatch):
    monkeypatch.setattr(PurchaseOrderRequired, "check", lambda self, tx: (_ for _ in ()).throw(ValueError("x")))
    tx = dataclasses.replace(clean, po=clean.po.model_copy(update={"approved_by": clean.po.created_by}))
    r = RuleEngine().evaluate(renorm(tx))
    assert r.incomplete and r.is_blocked and "PO_NOT_APPROVED_OR_SOD_VIOLATION" in r.violations


class _T2:
    def __init__(self, cls):
        self.classification = cls


def test_route_never_approves_unless_tier1_is_clean_and_complete(clean):
    from p2p.common.models import RiskClass, Tier1Result
    low = _T2(RiskClass.LOW)
    assert route_for(Tier1Result(), low) is Route.APPROVE
    assert route_for(Tier1Result(is_blocked=True), low) is Route.BLOCK
    assert route_for(Tier1Result(incomplete=True, errors=["X"]), low) is Route.INVESTIGATE
    assert route_for(Tier1Result(), None) is Route.INVESTIGATE


@pytest.mark.parametrize("kind", ["PHANTOM_DELIVERY", "SHELL_VENDOR", "COLLUSION"])
def test_online_scoring_blocks_control_failures_regardless_of_tier2(world, by_type, kind):
    eng = ScoringEngine()
    for iid in by_type[kind]:
        res = eng.score(iid)
        assert res.route is Route.BLOCK, (iid, res.tier1.violations)


def test_online_scoring_cannot_approve_a_blocked_invoice_even_with_low_tier2(world, by_type, monkeypatch):
    eng = ScoringEngine()
    iid = by_type["PHANTOM_DELIVERY"][0]
    from p2p.common.models import RiskClass
    real = eng.scorer.score

    def low(features, **kw):
        t2 = real(features, **kw)
        return t2.model_copy(update={"composite_score": 0.0, "classification": RiskClass.LOW})
    monkeypatch.setattr(eng.scorer, "score", low)
    assert eng.score(iid).route is Route.BLOCK


def test_crashing_rule_in_online_scoring_never_auto_approves(world, by_type, monkeypatch):
    eng = ScoringEngine()
    monkeypatch.setattr(DualApproval, "check", lambda self, tx: (_ for _ in ()).throw(RuntimeError("down")))
    for iid in by_type["LEGIT"][:60]:
        res = eng.score(iid)
        assert res.tier1.incomplete
        assert res.route is not Route.APPROVE


def test_policy_version_changes_with_parameters_and_is_stamped(clean):
    from p2p.common.config import Settings
    a = policy_version(default_rules(Settings(GR_MIN_COVERAGE=0.95)))
    b = policy_version(default_rules(Settings(GR_MIN_COVERAGE=0.90)))
    assert a != b and a.startswith("p2p-tier1-")
    assert RuleEngine().evaluate(clean).policy_version == RuleEngine().version


def test_generator_records_second_approver_for_large_pos(wh):
    from datetime import datetime
    far = datetime(2100, 1, 1)
    big = [p for v in wh.vendors() for p in wh.vendor_pos(v.vendor_id, far) if p.amount >= 50_000]
    assert big and all(p.second_approved_by and p.second_approved_by not in (p.approved_by, p.created_by) for p in big)
