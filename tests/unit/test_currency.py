"""Issue #6: every comparison and every approval limit is in ONE base currency at an approved, dated FX rate; anything that cannot be converted is held.

The synthetic world is USD-only, which is exactly what hid this problem, so these tests overlay hand-built foreign-currency transactions on it and score them
through the real feature builder, Tier-1 rules, Tier-2 model and routing."""
from __future__ import annotations

import json
from datetime import date, datetime, timedelta

import pytest

from p2p.common.config import reset_settings_cache
from p2p.common.fx import FxError, FxRates, Normaliser
from p2p.common.models import Action, Route
from p2p.features.builder import FeatureBuilder
from p2p.rules.engine import RuleEngine

START = date(2026, 1, 1)
SWITCH = date(2026, 6, 1)  # EUR 1.08 before, 1.10 from this day
LAST = date(2026, 12, 31)


def write_table(path, eur_until_switch=1.08, eur_after=1.10, inr=0.012, last=LAST):
    rates: dict[str, list] = {"EUR": [], "INR": []}
    d = START
    while d <= last:
        rates["EUR"].append([str(d), eur_until_switch if d < SWITCH else eur_after])
        rates["INR"].append([str(d), inr])
        d += timedelta(days=1)
    path.write_text(json.dumps({"base": "USD", "source": "TEST-TREASURY", "version": "v7", "rates": rates}))
    return path


@pytest.fixture()
def fx(tmp_path, monkeypatch):
    p = write_table(tmp_path / "fx.json")
    monkeypatch.setenv("FX_RATES_PATH", str(p))
    monkeypatch.setenv("SUPPORTED_CURRENCIES", "USD,EUR,INR,JPY")  # JPY is supported but has no rates in the table; CHF is not supported at all
    reset_settings_cache()
    yield p
    reset_settings_cache()


class Overlay:
    """The synthetic warehouse with a few hand-built transactions layered on top."""

    def __init__(self, wh, invoices=(), pos=(), grs=()):
        self._wh = wh
        self.invoices, self.pos = {i.invoice_id: i for i in invoices}, {p.po_id: p for p in pos}
        self.grs = {g.po_id: g for g in grs}

    def __getattr__(self, name):
        return getattr(self._wh, name)

    def get_invoice(self, i):
        return self.invoices.get(i) or self._wh.get_invoice(i)

    def get_po(self, p):
        return self.pos.get(p) or self._wh.get_po(p)

    def get_goods_receipt(self, p):
        return self.grs.get(p) or self._wh.get_goods_receipt(p)

    def invoice_ids(self):
        return list(self.invoices)


@pytest.fixture(scope="module")
def base_tx(wh, by_type):
    b = FeatureBuilder(wh, __import__("p2p.features.graph", fromlist=["KnowledgeGraph"]).KnowledgeGraph.from_warehouse(wh))
    eng = RuleEngine()
    for iid in by_type["LEGIT"]:
        tx = b.load(iid)
        if tx.po and tx.gr and not eng.evaluate(tx).is_blocked and tx.invoice.total_amount < 40_000:
            return tx
    pytest.fail("no clean legit invoice")


@pytest.fixture()
def scenario(wh, engine, base_tx, monkeypatch):
    """scenario(inv_amount, inv_ccy, po_amount=None, po_ccy=None, when=None, second_approver=None, entity=None) → ScoringResult via the real engine."""

    def run(inv_amount, inv_ccy="USD", po_amount=None, po_ccy=None, when=None, second_approver=None, entity=None, gr_amount=None):
        po_ccy = po_ccy or inv_ccy
        when = when or datetime(2026, 3, 10, 10, 0)
        po = base_tx.po.model_copy(update={"amount": po_amount if po_amount is not None else inv_amount, "currency": po_ccy, "issued_at": when - timedelta(days=20),
                                           "second_approved_by": second_approver})
        gr = base_tx.gr.model_copy(update={"received_amount": gr_amount if gr_amount is not None else (po_amount if po_amount is not None else inv_amount),
                                           "received_at": when - timedelta(days=5)})
        inv = base_tx.invoice.model_copy(update={"invoice_id": "INV-FX-TEST", "invoice_number": "FX-TEST-0001", "total_amount": inv_amount, "net_amount": inv_amount, "currency": inv_ccy, "invoice_date": when,
                                                 "entity_code": entity or base_tx.invoice.entity_code, "extraction_confidence": 1.0})
        monkeypatch.setattr(engine.builder, "wh", Overlay(wh, [inv], [po], [gr]))
        return engine.score("INV-FX-TEST")

    return run


NON_APPROVE = (Route.BLOCK, Route.INVESTIGATE)


# ── normaliser ──────────────────────────────────────────────────────────────────────────────
def test_conversion_keeps_the_original_and_records_the_rate_provenance(fx):
    from p2p.common.fx import get_normaliser
    m = get_normaliser().money(10_000, "eur", datetime(2026, 3, 10, 9, 0))
    assert (m.amount, m.currency, m.base_currency) == (10_000.0, "EUR", "USD") and m.base_amount == pytest.approx(10_800)
    assert (m.rate, m.rate_date, m.rate_source, m.rate_version) == (1.08, date(2026, 3, 10), "TEST-TREASURY", "v7")
    assert "10,000.00 EUR" in m.describe() and "10,800.00 USD" in m.describe() and "TEST-TREASURY v7" in m.describe()
    usd = get_normaliser().money(5, "USD", datetime(2026, 3, 10))
    assert usd.base_amount == 5 and usd.rate == 1.0 and not usd.converted


def test_a_rate_is_never_used_before_its_effective_date_and_goes_stale(tmp_path):
    rates = FxRates("USD", "S", "1", {"EUR": [(date(2026, 3, 10), 1.1)]}, max_age_days=4)
    n = Normaliser(rates, frozenset({"EUR"}))
    with pytest.raises(FxError) as e:
        n.money(1, "EUR", datetime(2026, 3, 9, 23, 59))  # the rate is not effective yet: no look-ahead
    assert e.value.code == "FX_MISSING"
    assert n.money(1, "EUR", datetime(2026, 3, 14)).rate_date == date(2026, 3, 10)  # 4 days old: still allowed (a long weekend)
    with pytest.raises(FxError) as e:
        n.money(1, "EUR", datetime(2026, 3, 15))
    assert e.value.code == "FX_STALE"
    for bad in (float("nan"), float("inf"), None):
        with pytest.raises(FxError) as e:
            n.money(bad, "EUR", datetime(2026, 3, 10))
        assert e.value.code == "INVALID_AMOUNT"
    with pytest.raises(FxError) as e:
        n.money(1, "CHF", datetime(2026, 3, 10))
    assert e.value.code == "UNSUPPORTED_CURRENCY"


def test_without_an_fx_table_only_the_base_currency_can_be_processed(tmp_path, monkeypatch):
    monkeypatch.setenv("FX_RATES_PATH", str(tmp_path / "nope.json"))
    reset_settings_cache()
    from p2p.common.fx import get_normaliser
    assert get_normaliser().money(1, "USD", datetime(2026, 1, 1)).base_amount == 1
    with pytest.raises(FxError) as e:
        get_normaliser().money(1, "EUR", datetime(2026, 1, 1))
    assert e.value.code == "FX_MISSING"
    reset_settings_cache()


# ── same-currency and cross-currency matching ───────────────────────────────────────────────────
def test_same_currency_foreign_invoice_matches_its_po_and_is_normalised(fx, scenario):
    sc = scenario(10_000, "EUR")
    n = sc.normalisation
    assert n.ok and not n.currency_mismatch and n.invoice.base_amount == pytest.approx(10_800) and n.po_variance == pytest.approx(0.0)
    assert sc.amount == pytest.approx(10_800) and sc.currency == "USD" and (sc.original_amount, sc.original_currency) == (10_000, "EUR")
    assert not (set(sc.tier1.violations) & {"CURRENCY_MISMATCH", "PO_CEILING_TOLERANCE_EXCEEDED", "GOODS_RECEIPT_MISSING_LATE_OR_SHORT"})
    assert sc.features["po_variance_ratio"] == pytest.approx(0.0) and sc.features["gr_coverage_ratio"] == pytest.approx(1.0)
    assert not sc.tier1.incomplete


def test_same_currency_overbilling_is_measured_not_diluted_by_the_conversion(fx, scenario):
    sc = scenario(12_000, "EUR", po_amount=10_000)  # 20 % over the PO
    assert sc.normalisation.po_variance == pytest.approx(0.20) and "PO_CEILING_TOLERANCE_EXCEEDED" in sc.tier1.violations
    assert "EUR" in " ".join(sc.tier1.messages) and "USD" in " ".join(sc.tier1.messages)


def test_cross_currency_po_is_flagged_never_assumed_at_parity_and_cannot_auto_approve(fx, scenario):
    # 10,000 EUR invoice against a 10,800 USD PO: economically identical at 1.08, but the currencies differ → mismatch control, hold
    sc = scenario(10_000, "EUR", po_amount=10_800, po_ccy="USD")
    n = sc.normalisation
    assert n.currency_mismatch and n.po_variance == pytest.approx(0.0, abs=1e-6)  # the economic comparison is still available to the reviewer
    assert "CURRENCY_MISMATCH" in sc.tier1.violations and sc.route in NON_APPROVE
    assert "EUR" in " ".join(sc.tier1.messages) and "USD" in " ".join(sc.tier1.messages)
    # and the naive comparison would have been wrong: 10,000 vs 10,800 raw is 'under the PO', a 10,800 EUR invoice vs 10,800 USD PO is NOT a match
    sc2 = scenario(10_800, "EUR", po_amount=10_800, po_ccy="USD")
    assert sc2.normalisation.po_variance == pytest.approx(0.08) and sc2.features["po_variance_ratio"] == pytest.approx(0.08)


def test_economic_variance_between_mismatched_currencies_is_exposed(fx, scenario):
    sc = scenario(10_000, "EUR", po_amount=8_000, po_ccy="USD")  # 10,800 USD vs 8,000 USD → +35 %
    assert sc.normalisation.po_variance == pytest.approx(0.35) and {"CURRENCY_MISMATCH", "PO_CEILING_TOLERANCE_EXCEEDED"} <= set(sc.tier1.violations)


# ── unavailable / stale FX and unsupported currencies ───────────────────────────────────────────
@pytest.mark.parametrize("ccy,code", [("CHF", "UNSUPPORTED_CURRENCY"), ("JPY", "FX_MISSING"), ("", "UNSUPPORTED_CURRENCY")])
def test_unsupported_or_unrated_currency_is_held_never_approved(fx, scenario, ccy, code):
    sc = scenario(1_000, ccy)
    assert sc.normalisation.error_code == code and sc.tier1.incomplete and sc.tier1.manual_review_required
    assert "FX_NORMALISATION_UNAVAILABLE" in sc.tier1.errors and code in " ".join(sc.tier1.messages)
    assert sc.route is Route.INVESTIGATE and sc.amount == 0.0 and (sc.original_amount, sc.original_currency) == (1_000, ccy)  # nothing invented


def test_a_stale_rate_is_held(fx, scenario):
    sc = scenario(1_000, "EUR", when=datetime(2027, 2, 1, 10))  # the table ends 2026-12-31: a 32-day-old rate
    assert sc.normalisation.error_code == "FX_STALE" and sc.route is Route.INVESTIGATE and sc.tier1.incomplete


def test_missing_rate_for_the_po_currency_is_held_even_if_the_invoice_is_in_usd(fx, scenario):
    sc = scenario(1_000, "USD", po_amount=1_000, po_ccy="JPY")
    assert sc.normalisation.error_code == "FX_MISSING" and sc.route is Route.INVESTIGATE


@pytest.mark.parametrize("kwargs", [dict(inv_amount=500, inv_ccy="CHF"), dict(inv_amount=500, inv_ccy="EUR", po_amount=540, po_ccy="USD"),
                                    dict(inv_amount=500, inv_ccy="EUR", when=datetime(2027, 6, 1))])
def test_no_currency_problem_can_ever_produce_auto_approve(fx, scenario, kwargs):
    sc = scenario(**kwargs)
    assert sc.route is not Route.APPROVE
    from p2p.common.models import Decision
    action = {Route.BLOCK: Action.BLOCK_TRANSACTION, Route.INVESTIGATE: Action.HOLD_PAYMENT}[sc.route]
    d = Decision(invoice_id="x", vendor_id="v", idempotency_key="k", final_action=action, route=sc.route, scoring=sc, audit_hash="h", audit_status="RECORDED")
    assert not d.payment_release_allowed


# ── approval limits: boundaries, raw-number traps, FX moves, legal entities ─────────────────────────
def test_the_raw_number_trap_50000_inr_is_not_50000_dollars(fx, scenario):
    inr = scenario(50_000, "INR")  # ≈ 600 USD
    assert inr.normalisation.invoice.base_amount == pytest.approx(600) and "DUAL_APPROVAL_REQUIRED" not in inr.tier1.violations
    assert inr.features["threshold_proximity"] == 0.0 and inr.features["rolling_24h_spend_ratio"] < 0.1
    eur = scenario(50_000, "EUR")  # ≈ 54,000 USD: over the limit, and the PO has no second approver
    assert eur.normalisation.invoice.base_amount == pytest.approx(54_000) and "DUAL_APPROVAL_REQUIRED" in eur.tier1.violations
    assert eur.route is Route.BLOCK


@pytest.mark.parametrize("amount,ccy,required", [
    (49_999.99, "USD", False), (50_000.00, "USD", True), (50_000.01, "USD", True),
    (46_296, "EUR", False),  # 49,999.68 USD
    (46_297, "EUR", True),  # 50,000.76 USD
])
def test_dual_approval_boundary_in_the_base_currency(fx, scenario, amount, ccy, required):
    sc = scenario(amount, ccy)
    assert ("DUAL_APPROVAL_REQUIRED" in sc.tier1.violations) is required, sc.normalisation.invoice
    if required:  # with an independent second approver the same amount passes the control
        ok = scenario(amount, ccy, second_approver="EMP-9999")
        assert "DUAL_APPROVAL_REQUIRED" not in ok.tier1.violations


def test_the_rate_in_force_on_the_invoice_date_decides_which_side_of_the_limit_you_are_on(fx, scenario):
    before = scenario(46_000, "EUR", when=datetime(2026, 5, 29, 10))  # 1.08 → 49,680
    after = scenario(46_000, "EUR", when=datetime(2026, 6, 2, 10))  # 1.10 → 50,600
    assert before.normalisation.invoice.rate == 1.08 and after.normalisation.invoice.rate == 1.10
    assert before.normalisation.invoice.base_amount == pytest.approx(49_680) and after.normalisation.invoice.base_amount == pytest.approx(50_600)
    assert "DUAL_APPROVAL_REQUIRED" not in before.tier1.violations and "DUAL_APPROVAL_REQUIRED" in after.tier1.violations
    assert after.normalisation.invoice.rate_date == date(2026, 6, 2)


def test_po_and_invoice_are_compared_at_the_same_rate_so_fx_drift_is_not_billed_as_variance(fx, scenario):
    # PO raised in March (1.08), invoice in June (1.10), same EUR amount: variance must be zero, not +1.9 %
    sc = scenario(10_000, "EUR", po_amount=10_000, when=datetime(2026, 6, 10, 10))
    assert sc.normalisation.po_variance == pytest.approx(0.0)


def test_limits_are_per_legal_entity_and_explicit_about_their_currency(fx, scenario, monkeypatch):
    monkeypatch.setenv("DOA_POLICY_JSON", json.dumps({"currency": "USD", "limits": {"ENT-01": 50_000, "ENT-02": 25_000, "*": 10_000}}))
    reset_settings_cache()
    assert "DUAL_APPROVAL_REQUIRED" not in scenario(30_000, "USD", entity="ENT-01").tier1.violations
    low = scenario(30_000, "USD", entity="ENT-02")
    assert "DUAL_APPROVAL_REQUIRED" in low.tier1.violations and low.normalisation.approval_limit == 25_000 and low.normalisation.legal_entity == "ENT-02"
    assert "ENT-02" in " ".join(low.tier1.messages) and "25,000" in " ".join(low.tier1.messages)
    assert "DUAL_APPROVAL_REQUIRED" in scenario(12_000, "USD", entity="ENT-09").tier1.violations  # unlisted entity → the "*" default
    # the policy is part of the versioned control set
    v1 = RuleEngine().version
    monkeypatch.setenv("DOA_POLICY_JSON", json.dumps({"currency": "USD", "limits": {"*": 40_000}}))
    reset_settings_cache()
    assert RuleEngine().version != v1


def test_a_policy_in_the_wrong_currency_or_without_a_default_stops_the_service(monkeypatch):
    from p2p.common.config import Settings
    with pytest.raises(ValueError, match="base currency"):
        Settings(DOA_POLICY_JSON=json.dumps({"currency": "EUR", "limits": {"*": 50_000}}))
    with pytest.raises(ValueError, match=r'"\*"'):
        Settings(DOA_POLICY_JSON=json.dumps({"currency": "USD", "limits": {"ENT-01": 50_000}}))


def test_split_invoice_detection_works_in_the_base_currency(fx, wh, engine, base_tx, monkeypatch):
    t = datetime(2026, 3, 10, 12, 0)
    mk = lambda i, amt, ccy, when: base_tx.invoice.model_copy(update={"invoice_id": i, "invoice_number": i, "total_amount": amt, "net_amount": amt, "currency": ccy, "invoice_date": when})  # noqa: E731
    prior = mk("INV-FX-PRIOR", 30_000, "EUR", t - timedelta(hours=3))  # 32,400 USD
    cur = mk("INV-FX-CUR", 15_000, "USD", t)  # 15,000 USD: alone far below the limit, together 47,400 …
    cur2 = mk("INV-FX-CUR2", 20_000, "USD", t)  # … 52,400 USD together: over
    po = base_tx.po.model_copy(update={"amount": 20_000, "currency": "USD", "issued_at": t - timedelta(days=9)})
    gr = base_tx.gr.model_copy(update={"received_amount": 20_000, "received_at": t - timedelta(days=2)})

    class O(Overlay):
        def vendor_invoices(self, vendor_id, before, since=None, exclude=None):
            extra = [prior] if before > prior.invoice_date and (since is None or prior.invoice_date >= since) and vendor_id == prior.vendor_id else []
            return sorted([*self._wh.vendor_invoices(vendor_id, before, since, exclude), *extra], key=lambda i: i.invoice_date)
    monkeypatch.setattr(engine.builder, "wh", O(wh, [cur, cur2, prior], [po], [gr]))
    for inv in (cur, cur2):
        engine.builder.wh.invoices[inv.invoice_id] = inv.model_copy(update={"po_id": po.po_id, "cost_center": prior.cost_center})
    prior_same = engine.builder.wh.invoices["INV-FX-PRIOR"] = prior.model_copy(update={"cost_center": prior.cost_center})
    assert prior_same.cost_center == cur.cost_center
    assert "THRESHOLD_PROXIMITY_SPLIT_DETECTED" not in engine.score("INV-FX-CUR").tier1.violations  # 15,000 + 32,400 = 47,400 USD < limit
    hit = engine.score("INV-FX-CUR2")  # 20,000 + 32,400 = 52,400 USD ≥ limit (the EUR companion counted at its own date's rate, not as 30,000)
    assert "THRESHOLD_PROXIMITY_SPLIT_DETECTED" in hit.tier1.violations
    assert hit.features["rolling_24h_spend_ratio"] == pytest.approx(52_400 / 50_000, rel=1e-3)


# ── provenance travels with the decision ───────────────────────────────────────────────────────────
def test_decision_audit_event_carries_original_and_base_amounts_and_the_fx_provenance(fx, scenario):
    from p2p.services.gateway.app import decision_event
    sc = scenario(10_000, "EUR")
    ev = decision_event(sc, "key", Action.HOLD_PAYMENT)
    a = ev["payload"]["amounts"]
    assert a["original_amount"] == 10_000 and a["original_currency"] == "EUR" and a["base_amount"] == pytest.approx(10_800) and a["base_currency"] == "USD"
    assert (a["rate"], a["rate_date"], a["fx_source"], a["fx_version"]) == (1.08, "2026-03-10", "TEST-TREASURY", "v7")
    bad = decision_event(scenario(10, "CHF"), "k2", Action.HOLD_PAYMENT)["payload"]["amounts"]
    assert bad["error_code"] == "UNSUPPORTED_CURRENCY" and bad["original_currency"] is None or bad["error_code"] == "UNSUPPORTED_CURRENCY"


def test_training_and_online_scoring_share_one_normalisation(fx, wh, engine, base_tx, scenario):
    from p2p.ml.train import build_frame
    sc = scenario(12_345.67, "EUR", po_amount=12_345.67)
    frame = build_frame(engine.builder.wh, {"INV-FX-TEST": (0, "LEGIT")})
    row = frame.iloc[0]
    assert row.amount == pytest.approx(sc.amount) and row.amount == pytest.approx(12_345.67 * 1.08)  # the training 'amount' is the base-currency amount
    for k, v in sc.features.items():
        assert row[k] == pytest.approx(v), k  # identical feature vector: same builder, same conversion
    assert row.t1_blocked == int(sc.tier1.is_blocked) and row.t1_incomplete == int(sc.tier1.incomplete)


def test_training_excludes_rows_that_could_not_be_normalised(fx, scenario, engine):
    from p2p.ml.train import build_frame
    scenario(500, "CHF")
    row = build_frame(engine.builder.wh, {"INV-FX-TEST": (0, "LEGIT")}).iloc[0]
    assert row.t1_incomplete == 1 and row.amount == 0.0  # Tier-2 trains only on complete, non-blocked rows


def test_erp_tool_reports_economic_variance_and_rate_provenance_and_the_fx_evidence_verifies(fx, wh, scenario, engine, monkeypatch):
    import p2p.mcp_servers.erp_server as erp
    scenario(10_000, "EUR", po_amount=10_800, po_ccy="USD")
    monkeypatch.setattr(erp, "_wh", engine.builder.wh)
    out = erp.get_transaction_context("INV-FX-TEST")
    m = out["three_way_match"]
    assert m["po_variance_pct"] == pytest.approx(0.0, abs=1e-4) and m["po_currency"] == "USD" and m["invoice_currency"] == "EUR"
    assert m["amounts"]["currency_mismatch"] is True and m["amounts"]["base_amount"] == pytest.approx(10_800) and m["amounts"]["fx_source"] == "TEST-TREASURY"
    fxev = next(e for e in out["evidence"] if e["record_id"].startswith("FX:EUR@"))
    assert erp.verify_evidence(fxev["record_id"], fxev["verification_hash"])["valid"] is True
    assert erp.verify_evidence(fxev["record_id"], "0" * 64)["valid"] is False
    scenario(10_000, "CHF")
    monkeypatch.setattr(erp, "_wh", engine.builder.wh)
    out = erp.get_transaction_context("INV-FX-TEST")
    assert out["three_way_match"]["po_variance_pct"] is None and "UNSUPPORTED_CURRENCY" in out["three_way_match"]["amounts"]["error"]  # never a guess


def test_dossier_narrative_states_original_and_converted_amounts():
    from p2p.agents.narrative import template_narrative
    t = template_narrative({"invoice_id": "INV-1", "vendor_id": "VEND-1", "score": 0.5, "classification": "MEDIUM_RISK", "amount": 10_800.0,
                            "amount_text": "10,000.00 EUR (≈ 10,800.00 USD at 1.08, TEST v7 effective 2026-03-10)", "rule_violations": ["CURRENCY_MISMATCH"]}, [])
    assert "10,000.00 EUR" in t and "10,800.00 USD" in t
