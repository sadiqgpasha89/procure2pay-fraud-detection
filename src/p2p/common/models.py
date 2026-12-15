"""Domain entities and cross-service contracts.

Everything that crosses a process boundary (REST, MCP, A2A) is one of these pydantic models,
so every service validates the same schema. The Case Dossier follows the Appendix of the spec.
"""
from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Literal, Any

from pydantic import BaseModel, ConfigDict, Field, computed_field

from p2p.common.fx import Normalisation


# ── enums ────────────────────────────────────────────────────────────────────
class RiskClass(str, Enum):
    LOW = "LOW_RISK"
    MEDIUM = "MEDIUM_RISK"
    HIGH = "HIGH_RISK"


class Action(str, Enum):
    """The only actions the platform can recommend. Agents never emit free-form actions."""

    AUTO_APPROVE = "AUTO_APPROVE"
    REQUEST_MANUAL_KYC = "REQUEST_MANUAL_KYC"
    HOLD_PAYMENT = "HOLD_PAYMENT"
    HOLD_PAYMENT_AND_INITIATE_INDEPENDENT_AUDIT = "HOLD_PAYMENT_AND_INITIATE_INDEPENDENT_AUDIT"
    FREEZE_VENDOR = "FREEZE_VENDOR"
    BLOCK_TRANSACTION = "BLOCK_TRANSACTION"


class Route(str, Enum):
    """Where the scoring service sends a transaction next."""

    APPROVE = "APPROVE"  # Tier 2 low risk
    INVESTIGATE = "INVESTIGATE"  # Tier 2 medium/high → Tier 3
    BLOCK = "BLOCK"  # Tier 1 hard violation


class CaseStatus(str, Enum):
    INVESTIGATING = "INVESTIGATING"
    INVESTIGATION_FAILED = "INVESTIGATION_FAILED"  # the investigation job was dead-lettered; an operator can requeue it
    PENDING_REVIEW = "PENDING_REVIEW"
    AUDIT_PENDING = "AUDIT_PENDING"  # an analyst has decided, but the ledger has not yet acknowledged it: not yet a completed disposition
    DISPOSED = "DISPOSED"


# ── master / transactional data ──────────────────────────────────────────────
class _Entity(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Vendor(_Entity):
    vendor_id: str
    legal_name: str
    tax_id: str
    jurisdiction: str = "US-TX"
    bank_iban: str
    bank_account_updated_at: datetime
    registration_date: datetime
    address: str
    phone: str | None = None
    email_domain: str | None = None
    directors: list[str] = Field(default_factory=list)
    is_sanctioned: bool = False
    is_active: bool = True


class Employee(_Entity):
    employee_id: str
    name: str
    role: str  # BUYER | AP_CLERK | APPROVER | WAREHOUSE
    address: str
    phone: str | None = None
    department: str = "PROCUREMENT"


class PurchaseOrder(_Entity):
    po_id: str
    vendor_id: str
    amount: float
    currency: str = "USD"
    issued_at: datetime
    created_by: str
    approved_by: str | None = None
    second_approved_by: str | None = None  # second approver, required at/above the dual-approval limit (POL-002)
    cost_center: str = "CC-100"
    category: str = "GENERAL"
    item_code: str = "ITEM-GEN"
    quantity: float = 1.0
    unit_price: float = 0.0


class GoodsReceipt(_Entity):
    gr_id: str
    po_id: str
    vendor_id: str
    received_at: datetime
    received_by: str
    received_amount: float
    delivery_note_id: str | None = None


class InvoiceLine(_Entity):
    item_code: str
    quantity: float
    unit_price: float
    amount: float


class Invoice(_Entity):
    invoice_id: str
    invoice_number: str  # vendor-facing number printed on the document
    vendor_id: str
    po_id: str | None = None
    invoice_date: datetime
    net_amount: float
    tax_amount: float = 0.0
    total_amount: float
    currency: str = "USD"
    bank_iban: str | None = None
    vendor_tax_id: str | None = None
    lines: list[InvoiceLine] = Field(default_factory=list)
    extraction_confidence: float = 1.0  # Ce from OCR / Document AI
    entity_code: str = "ENT-01"
    cost_center: str = "CC-100"
    category: str = "GENERAL"
    submitted_by: str | None = None  # AP clerk who keyed/approved the invoice


class BankChange(_Entity):
    change_id: str
    vendor_id: str
    changed_at: datetime
    old_iban: str
    new_iban: str
    requested_via: str = "VENDOR_PORTAL"  # VENDOR_PORTAL | EMAIL | PHONE
    requested_from: str | None = None


class Document(_Entity):
    doc_id: str
    doc_type: str  # CONTRACT | POLICY | EMAIL | DOCKET
    vendor_id: str | None = None
    title: str
    text: str
    created_at: datetime | None = None


# ── evidence & dossier ───────────────────────────────────────────────────────
class Evidence(BaseModel):
    """A verifiable pointer to a source record: sha256 of the canonical record at read time."""

    source: str  # ERP | GRAPH_DB | KNOWLEDGE_BASE
    record_id: str
    verification_hash: str


class ShapContribution(BaseModel):
    feature: str
    value: float
    shap_value: float


class Tier1Result(BaseModel):
    is_blocked: bool = False  # at least one mandatory control or hard rule failed
    violations: list[str] = Field(default_factory=list)  # rule names
    messages: list[str] = Field(default_factory=list)
    incomplete: bool = False  # a mandatory rule could not be evaluated (exception): never treated as a clean pass
    errors: list[str] = Field(default_factory=list)  # names of the rules that failed to evaluate
    policy_version: str = ""  # version and parameter hash of the Tier-1 policy pack that produced this result
    latency_ms: float = 0.0

    @property
    def manual_review_required(self) -> bool:
        return self.is_blocked or self.incomplete


class Tier2Result(BaseModel):
    composite_score: float = Field(ge=0.0, le=1.0)
    supervised_score: float = 0.0
    anomaly_score: float = 0.0
    graph_score: float = 0.0
    classification: RiskClass
    contributions: list[ShapContribution] = Field(default_factory=list)
    fallback_penalty: float = 0.0
    model_version: str = ""
    tau1: float | None = None  # the thresholds this classification used (they are part of the approved model release, not a free setting)
    tau2: float | None = None
    latency_ms: float = 0.0


class DriftDecision(BaseModel):
    """What the drift monitor said about the model that scored this invoice, and what the response policy did about it."""

    state: str  # STABLE | INSUFFICIENT_DATA | MARGINAL_SHIFT | SEVERE_DRIFT | UNEVALUATED | MONITOR_STALE | MONITOR_UNAVAILABLE
    action: str = "NONE"  # NONE | SHADOW_REVIEW | AUTO_APPROVAL_DISABLED
    route_overridden: bool = False  # the model said APPROVE, the drift policy sent it to a human
    policy_version: str = ""
    model_version: str = ""
    evaluated_at: str | None = None
    max_psi: float | None = None
    worst_feature: str | None = None
    sample_size: int | None = None
    reasons: list[str] = Field(default_factory=list)


class ScoringResult(BaseModel):
    """Output of the scoring microservice (Tier 1 + Tier 2)."""

    invoice_id: str
    vendor_id: str
    amount: float = 0.0  # in `currency` (the base currency); 0.0 when the invoice could not be normalised: see `normalisation` and `original_*`
    currency: str = "USD"
    original_amount: float | None = None  # as invoiced
    original_currency: str | None = None
    normalisation: Normalisation | None = None  # original + base amounts, FX rate, source and version, PO currency check, approval limit, any error
    po_reference: str | None = None
    route: Route
    tier1: Tier1Result
    tier2: Tier2Result | None = None
    features: dict[str, float] = Field(default_factory=dict)
    drift: DriftDecision | None = None
    total_latency_ms: float = 0.0


class GraphFindings(BaseModel):
    entity_conflicts_detected: bool = False
    details: str = "No conflicting graph linkages detected."
    collusion_nodes: list[str] = Field(default_factory=list)


class TransactionIdentifiers(BaseModel):
    invoice_id: str
    po_reference: str | None = None
    vendor_id: str


class RiskAssessment(BaseModel):
    composite_risk_score: float = Field(ge=0.0, le=1.0)
    classification: RiskClass
    rule_violations: list[str] = Field(default_factory=list)
    top_contributing_factors: list[ShapContribution] = Field(default_factory=list)


class CaseDossier(BaseModel):
    """Automated Triage Output Schema (Appendix of the specification)."""

    model_config = ConfigDict(populate_by_name=True)

    schema_uri: str = Field(default="https://json-schema.org/draft/2020-12/schema", alias="$schema")
    case_id: str
    timestamp: str
    transaction_identifiers: TransactionIdentifiers
    risk_assessment: RiskAssessment
    graph_findings: GraphFindings
    document_findings: list[str] = Field(default_factory=list)
    agent_narrative: str
    recommended_action: Action
    requires_human_signoff: bool = True
    evidence_manifest: list[Evidence] = Field(default_factory=list)
    guardrail_notes: list[str] = Field(default_factory=list)
    llm_provider: str = ""
    synthesis_latency_sec: float = 0.0
    normalisation: Normalisation | None = None  # original amount/currency, base-currency equivalent, rate, source and version


class InvestigationRequest(BaseModel):
    """Message the gateway sends to the investigator agent over A2A."""

    case_id: str
    invoice_id: str
    vendor_id: str
    amount: float  # base currency
    po_reference: str | None = None
    scoring: ScoringResult


class Decision(BaseModel):
    """What the gateway returns to the caller (ERP / payment run)."""

    invoice_id: str
    vendor_id: str
    idempotency_key: str
    final_action: Action
    route: Route
    scoring: ScoringResult
    case_id: str | None = None
    dossier: CaseDossier | None = None  # populated when wait_for_investigation=true and ready
    investigation: dict | None = None  # current Tier-3 job state for this case (PENDING | RUNNING | SUCCEEDED | DEAD, attempts, last error): replays show live status
    requires_human_signoff: bool = False
    audit_hash: str = ""
    audit_status: Literal["PENDING", "RECORDED"] = "PENDING"  # RECORDED only once the ledger has acknowledged (and we verified) the decision event
    total_latency_ms: float = 0.0

    @computed_field  # type: ignore[prop-decorator]
    @property
    def payment_release_allowed(self) -> bool:
        """The ERP may release payment only for an AUTO_APPROVE whose audit record is durable and verified. Holds and blocks never release."""
        return self.final_action is Action.AUTO_APPROVE and self.audit_status == "RECORDED" and bool(self.audit_hash)

    def with_audit(self, audit_hash: str) -> "Decision":
        return self.model_copy(update={"audit_hash": audit_hash, "audit_status": "RECORDED"})


class Disposition(BaseModel):
    decision: str  # CONFIRMED_FRAUD | FALSE_POSITIVE | OVERRIDDEN
    analyst_id: str | None = Field(default=None, max_length=254)  # ignored for identity: the actor is the authenticated operator. Accepted only if it equals that operator (never a way to act as someone else)
    rationale: str = Field(max_length=2000)
    accepted_recommendation: bool = True
