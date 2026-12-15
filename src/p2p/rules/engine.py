"""Tier 1 — deterministic policy engine. Pure functions over (entities, features); ~microseconds.

Two kinds of rule live here, all mandatory (a failure blocks, and a rule that cannot be evaluated forces manual review, never a pass):
  * fraud signals: exact duplicate, bank-change freeze, sanctions, PO ceiling, split invoices (all amounts compared in the base currency at an approved FX rate)
  * non-waivable P2P controls (POL-001, POL-002): purchase order required and valid, approved by someone other than its creator, goods receipt
    present, posted before the invoice and covering the invoice, and two approvers at or above the dual-approval limit

Rules are classes returned by `default_rules()`. The effective rule set and parameters are hashed into `policy_version`, which every
result carries, so a changed pack is visible in the audit trail. Changing a control means changing this module or its bounded settings through
a reviewed pull request; there is no runtime override and none of these controls can be switched off by configuration.
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from typing import Protocol

import structlog

from p2p.common.config import Settings, get_settings
from p2p.common.fx import DoaPolicy, Money
from p2p.common.models import Tier1Result
from p2p.features.builder import TxContext

log = structlog.get_logger(__name__)


class ControlUnavailable(Exception):
    """A control cannot be evaluated for a known, specific reason (e.g. no approved FX rate). The result is `incomplete`: held for manual review,
    never treated as a pass, and the reason is reported to the reviewer as is."""


def _m(m: Money | None) -> str:
    return m.describe() if m else "n/a"


class Rule(Protocol):
    name: str
    description: str

    def check(self, tx: TxContext) -> str | None: ...


@dataclass
class ExactDuplicateInvoice:
    name: str = "EXACT_DUPLICATE_INVOICE"
    description: str = "Same vendor and invoice number already submitted."

    def check(self, tx: TxContext) -> str | None:
        n = int(tx.features["exact_duplicate_count"])
        return f"Invoice number {tx.invoice.invoice_number} was already submitted by {tx.invoice.vendor_id} ({n} earlier)." if n else None


@dataclass
class BankChangeFreeze:
    hours: int = 72
    name: str = "BANK_MODIFIED_WITHIN_72_HOURS"
    description: str = "Vendor bank details changed inside the mandatory freeze window."

    def check(self, tx: TxContext) -> str | None:
        if tx.features["bank_changed_within_72h"]:
            return (f"Settlement bank account changed {tx.features['bank_age_days'] * 24:.1f}h before this invoice "
                    f"(freeze {self.hours}h); out-of-band dual authorisation required.")
        return None


@dataclass
class SanctionsHit:
    name: str = "SANCTIONS_OFAC_HIT"
    description: str = "Vendor appears on a sanctions / PEP watchlist."

    def check(self, tx: TxContext) -> str | None:
        v = tx.vendor
        return f"Vendor {v.vendor_id} ({v.legal_name}) is on an active sanctions watchlist." if v.is_sanctioned else None


@dataclass
class PoCeiling:
    tolerance: float = 0.10
    name: str = "PO_CEILING_TOLERANCE_EXCEEDED"
    description: str = "Invoice exceeds PO amount by more than the hard tolerance."

    def check(self, tx: TxContext) -> str | None:
        n = tx.norm
        if not (tx.po and n and n.ok and n.po_variance is not None):
            return None  # not computable: reported by FX_NORMALISATION_UNAVAILABLE / PO_MISSING
        if n.po_variance > self.tolerance:
            return (f"Invoice {_m(n.invoice)} exceeds PO {tx.po.po_id} ({_m(n.purchase_order)}) by {n.po_variance:.1%} in {n.base_currency} "
                    f"(ceiling {self.tolerance:.0%}).")
        return None


@dataclass
class SplitInvoice:
    doa: DoaPolicy = field(default_factory=DoaPolicy)  # limits are per legal entity, in the base currency
    name: str = "THRESHOLD_PROXIMITY_SPLIT_DETECTED"
    description: str = "Invoice sits under the dual-approval limit but same-day companions push the total over it."

    def check(self, tx: TxContext) -> str | None:
        n = tx.norm
        if n and n.ok and tx.features["smurfing_pattern"]:
            return (f"Invoice {_m(n.invoice)} is below the {n.legal_entity} approval limit of {n.approval_limit:,.0f} {n.base_currency}, but 24h spend for this "
                    f"vendor/cost-centre is {tx.features['rolling_24h_spend_ratio'] * n.approval_limit:,.2f} {n.base_currency}.")
        return None


@dataclass
class PurchaseOrderRequired:
    name: str = "PO_MISSING"
    description: str = "Every invoice must reference a purchase order (POL-001)."

    def check(self, tx: TxContext) -> str | None:
        if not tx.invoice.po_id:
            return f"Invoice {tx.invoice.invoice_id} carries no purchase order reference; a PO is required before payment."
        return None


@dataclass
class PurchaseOrderValid:
    name: str = "PO_INVALID"
    description: str = "The referenced purchase order must exist, belong to the invoiced vendor, be dated before the invoice and carry a positive amount."

    def check(self, tx: TxContext) -> str | None:
        inv, po = tx.invoice, tx.po
        if not inv.po_id:
            return None  # reported by PO_MISSING
        if po is None:
            return f"Invoice references purchase order {inv.po_id}, which does not exist."
        problems = []
        if po.vendor_id != inv.vendor_id:
            problems.append(f"PO vendor {po.vendor_id} differs from invoice vendor {inv.vendor_id}")
        if not po.amount or po.amount <= 0:
            problems.append(f"PO amount {po.amount!r} is not positive")
        if po.issued_at > inv.invoice_date:
            problems.append(f"PO issued {po.issued_at:%Y-%m-%d} after the invoice date {inv.invoice_date:%Y-%m-%d}")
        return f"Purchase order {po.po_id} is not valid for this invoice: " + "; ".join(problems) + "." if problems else None


@dataclass
class GoodsReceiptThreeWayMatch:
    min_coverage: float = 0.95
    name: str = "GOODS_RECEIPT_MISSING_LATE_OR_SHORT"
    description: str = "A signed goods receipt posted before the invoice and covering its value must exist (POL-001)."

    def check(self, tx: TxContext) -> str | None:
        inv, po = tx.invoice, tx.po
        if po is None:
            return None  # reported by PO_MISSING / PO_INVALID; there is nothing to receive against
        if tx.gr is None:
            if tx.gr_late is not None:
                return f"Goods receipt {tx.gr_late.gr_id} was posted {tx.gr_late.received_at:%Y-%m-%d}, after the invoice date {inv.invoice_date:%Y-%m-%d}."
            return f"No goods receipt exists for purchase order {po.po_id}; the invoice must be held until receipt is confirmed."
        n = tx.norm
        if n and n.ok and n.goods_receipt and n.invoice.base_amount > 0 and n.goods_receipt.base_amount / n.invoice.base_amount < self.min_coverage:
            cov = n.goods_receipt.base_amount / n.invoice.base_amount
            return (f"Goods receipt {tx.gr.gr_id} covers {_m(n.goods_receipt)} of a {_m(n.invoice)} invoice ({cov:.0%}; minimum {self.min_coverage:.0%}).")
        return None


@dataclass
class PurchaseOrderApproval:
    name: str = "PO_NOT_APPROVED_OR_SOD_VIOLATION"
    description: str = "The purchase order must be approved by someone other than its creator (POL-002)."

    def check(self, tx: TxContext) -> str | None:
        po = tx.po
        if po is None:
            return None
        if not po.approved_by:
            return f"Purchase order {po.po_id} has no recorded approver."
        if po.approved_by == po.created_by:
            return f"Purchase order {po.po_id} was created and approved by the same person ({po.created_by}); segregation of duties violated."
        return None


@dataclass
class DualApproval:
    doa: DoaPolicy = field(default_factory=DoaPolicy)  # limit per legal entity, in the base currency
    name: str = "DUAL_APPROVAL_REQUIRED"
    description: str = "Payments at or above the limit need two distinct approvers, neither of them the PO creator (POL-002)."

    def check(self, tx: TxContext) -> str | None:
        po, n = tx.po, tx.norm
        if po is None or n is None or not n.ok:
            return None  # no PO: PO_MISSING; no usable amounts: FX_NORMALISATION_UNAVAILABLE
        biggest = max(n.invoice.base_amount, n.purchase_order.base_amount if n.purchase_order else 0.0)
        if biggest < n.approval_limit:
            return None
        first, second = po.approved_by, po.second_approved_by
        if not second:
            return (f"Amount {biggest:,.2f} {n.base_currency} ({_m(n.invoice)}) is at or above the {n.legal_entity} approval limit of {n.approval_limit:,.0f} {n.base_currency} "
                    f"but purchase order {po.po_id} records no second approver.")
        if second == first or second == po.created_by:
            return f"Second approver {second} of purchase order {po.po_id} is not independent of the first approver or the creator."
        return None


@dataclass
class FxNormalisation:
    """Every amount comparison and approval limit needs the invoice, its PO and its history in the base currency at an approved, current rate.
    If that is impossible (unsupported currency, missing or stale rate) the control cannot run: the transaction is held, never approved at assumed parity."""

    base_currency: str = "USD"
    supported: tuple = ()
    max_age_days: int = 4
    name: str = "FX_NORMALISATION_UNAVAILABLE"
    description: str = "Amounts must be convertible to the base currency at an approved, current FX rate (unsupported currency, missing or stale rate → hold)."

    def check(self, tx: TxContext) -> str | None:
        n = tx.norm
        if n is None:
            raise ControlUnavailable("no currency normalisation was computed for this transaction")
        if n.error_code:
            raise ControlUnavailable(f"{n.error_code}: {n.error}. Amounts cannot be compared with the PO or approval limits in {n.base_currency}; manual review required.")
        return None


@dataclass
class CurrencyMismatch:
    name: str = "CURRENCY_MISMATCH"
    description: str = "The purchase order and the invoice must be in the same currency; parity is never assumed."

    def check(self, tx: TxContext) -> str | None:
        n = tx.norm
        if n and n.currency_mismatch and n.invoice and n.purchase_order:
            var = f"; at the approved rate the invoice differs from the PO by {n.po_variance:+.1%}" if n.po_variance is not None else ""
            return f"Invoice is in {n.invoice.currency} but purchase order {tx.po.po_id} is in {n.purchase_order.currency}{var}."
        return None


def default_rules(s: Settings | None = None) -> list[Rule]:
    s = s or get_settings()
    return [ExactDuplicateInvoice(), BankChangeFreeze(s.BANK_FREEZE_HOURS), SanctionsHit(),
            PoCeiling(s.PO_VARIANCE_TOLERANCE), SplitInvoice(s.doa_policy),
            PurchaseOrderRequired(), PurchaseOrderValid(), GoodsReceiptThreeWayMatch(s.GR_MIN_COVERAGE),
            PurchaseOrderApproval(), DualApproval(s.doa_policy),
            FxNormalisation(s.BASE_CURRENCY.upper(), tuple(sorted(c.strip().upper() for c in s.SUPPORTED_CURRENCIES.split(",") if c.strip())), s.FX_MAX_AGE_DAYS),
            CurrencyMismatch()]


POLICY_PACK = "p2p-tier1-2026.1"


def policy_version(rules: list[Rule]) -> str:
    """Pack id plus a hash of the rule names and parameters, so any change to the live controls changes the version recorded on every decision."""
    desc = [{"rule": r.name, **{k: v for k, v in vars(r).items() if k not in ("name", "description")}} for r in rules]
    return f"{POLICY_PACK}+{hashlib.sha256(json.dumps(desc, sort_keys=True, default=str).encode()).hexdigest()[:10]}"


class RuleEngine:
    """Runs every rule. A rule that raises is reported in ``errors`` and makes the result ``incomplete``: callers must treat that as a hold for manual
    review, never as a clean result, so a crashing control can never let an invoice through."""

    def __init__(self, rules: list[Rule] | None = None):
        self.rules = rules if rules is not None else default_rules()
        self.version = policy_version(self.rules)

    def evaluate(self, tx: TxContext) -> Tier1Result:
        t0 = time.perf_counter()
        names, msgs, errors = [], [], []
        for r in self.rules:
            try:
                if (m := r.check(tx)):
                    names.append(r.name)
                    msgs.append(m)
            except ControlUnavailable as exc:  # a known reason this control cannot run: held for review, with the reason shown to the reviewer
                errors.append(r.name)
                msgs.append(str(exc))
            except Exception as exc:  # noqa: BLE001  fail closed: this control did not run, so the invoice cannot be called compliant
                log.error("rule_error", rule=r.name, error=str(exc))
                errors.append(r.name)
                msgs.append(f"Control {r.name} could not be evaluated ({type(exc).__name__}); manual review required.")
        return Tier1Result(is_blocked=bool(names), violations=names, messages=msgs, incomplete=bool(errors), errors=errors, policy_version=self.version,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 3))
