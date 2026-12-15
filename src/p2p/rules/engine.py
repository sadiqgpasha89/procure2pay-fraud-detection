"""Tier 1 — deterministic policy engine. Pure functions over (entities, features); ~microseconds.

Two kinds of rule live here, all mandatory (a failure blocks, and a rule that cannot be evaluated forces manual review, never a pass):
  * fraud signals: exact duplicate, bank-change freeze, sanctions, PO ceiling, split invoices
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
from dataclasses import dataclass
from typing import Protocol

import structlog

from p2p.common.config import Settings, get_settings
from p2p.common.models import Tier1Result
from p2p.features.builder import TxContext

log = structlog.get_logger(__name__)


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
        v = tx.features["po_variance_ratio"]
        if tx.po and v > self.tolerance:
            return (f"Invoice ${tx.invoice.total_amount:,.2f} exceeds PO {tx.po.po_id} (${tx.po.amount:,.2f}) by {v:.1%} "
                    f"(ceiling {self.tolerance:.0%}).")
        return None


@dataclass
class SplitInvoice:
    limit: float = 50_000.0
    name: str = "THRESHOLD_PROXIMITY_SPLIT_DETECTED"
    description: str = "Invoice sits under the dual-approval limit but same-day companions push the total over it."

    def check(self, tx: TxContext) -> str | None:
        if tx.features["smurfing_pattern"]:
            return (f"Invoice ${tx.invoice.total_amount:,.2f} is below ${self.limit:,.0f}, but 24h spend for this vendor/cost-centre is "
                    f"${tx.features['rolling_24h_spend_ratio'] * self.limit:,.2f}.")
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
        if po.currency != inv.currency:
            problems.append(f"PO currency {po.currency} differs from invoice currency {inv.currency}")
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
        if inv.total_amount > 0 and tx.gr.received_amount / inv.total_amount < self.min_coverage:
            return (f"Goods receipt {tx.gr.gr_id} covers ${tx.gr.received_amount:,.2f} of a ${inv.total_amount:,.2f} invoice "
                    f"({tx.gr.received_amount / inv.total_amount:.0%}; minimum {self.min_coverage:.0%}).")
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
    limit: float = 50_000.0
    name: str = "DUAL_APPROVAL_REQUIRED"
    description: str = "Payments at or above the limit need two distinct approvers, neither of them the PO creator (POL-002)."

    def check(self, tx: TxContext) -> str | None:
        po, inv = tx.po, tx.invoice
        if po is None or max(inv.total_amount, po.amount or 0.0) < self.limit:
            return None
        first, second = po.approved_by, po.second_approved_by
        if not second:
            return f"Amount ${max(inv.total_amount, po.amount or 0.0):,.2f} is at or above ${self.limit:,.0f} but purchase order {po.po_id} records no second approver."
        if second == first or second == po.created_by:
            return f"Second approver {second} of purchase order {po.po_id} is not independent of the first approver or the creator."
        return None


def default_rules(s: Settings | None = None) -> list[Rule]:
    s = s or get_settings()
    return [ExactDuplicateInvoice(), BankChangeFreeze(s.BANK_FREEZE_HOURS), SanctionsHit(),
            PoCeiling(s.PO_VARIANCE_TOLERANCE), SplitInvoice(s.DUAL_APPROVAL_LIMIT),
            PurchaseOrderRequired(), PurchaseOrderValid(), GoodsReceiptThreeWayMatch(s.GR_MIN_COVERAGE),
            PurchaseOrderApproval(), DualApproval(s.DUAL_APPROVAL_LIMIT)]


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
            except Exception as exc:  # noqa: BLE001  fail closed: this control did not run, so the invoice cannot be called compliant
                log.error("rule_error", rule=r.name, error=str(exc))
                errors.append(r.name)
                msgs.append(f"Control {r.name} could not be evaluated ({type(exc).__name__}); manual review required.")
        return Tier1Result(is_blocked=bool(names), violations=names, messages=msgs, incomplete=bool(errors), errors=errors, policy_version=self.version,
                           latency_ms=round((time.perf_counter() - t0) * 1000, 3))
