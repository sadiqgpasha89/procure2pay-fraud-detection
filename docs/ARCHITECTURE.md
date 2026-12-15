# Architecture notes

## 1. Request lifecycle

```mermaid
sequenceDiagram
  participant ERP as ERP / payment run
  participant GW as gateway
  participant SC as scoring (Tier 1+2)
  participant AU as audit (hash chain)
  participant CS as case-service
  participant INV as investigator (ADK)
  participant GA as graph-analyst
  participant DA as doc-auditor
  participant MCP as MCP servers (erp, graph, knowledge)
  ERP->>GW: POST /v1/evaluate {invoice_id}
  GW->>SC: score(invoice_id)
  SC-->>GW: route + tier1 + tier2 (SHAP)
  GW->>AU: DECISION_<route>
  alt APPROVE
    GW-->>ERP: AUTO_APPROVE
  else BLOCK / INVESTIGATE
    GW->>CS: open case
    GW-->>ERP: BLOCK_TRANSACTION / HOLD_PAYMENT  (sub-second)
    GW-)INV: A2A message (async, off hot path)
    par independent corroboration (ids only, no ML score)
      INV->>GA: A2A
      GA->>MCP: get_entity_links
    and
      INV->>DA: A2A
      DA->>MCP: ERP tools + search_documents (RAG)
    end
    INV->>MCP: verify_evidence(record_id, hash) for every citation
    INV->>INV: narrator LLM → guardrails → deterministic policy
    INV-->>GW: CaseDossier
    GW->>CS: attach dossier
    GW->>AU: CASE_DOSSIER_COMPILED
    CS->>AU: HUMAN_DISPOSITION (analyst sign-off)
  end
```

## 2. Evidence protocol

`Evidence = (source, record_id, sha256(canonical_json(record)))`, minted by the tool server that read the record. The investigator groups a report's citations by source, opens one MCP session per source and calls `verify_evidence`, which re-reads the record and re-hashes it. Then:

- invalid citation → removed; a claim left with no valid citation → removed (except `NO_ANOMALY`);
- the narrator sees **only** verified findings; its output must cite only manifest record ids and may only contain IDs and dollar amounts present in the facts/findings (`agents/narrative.py`), otherwise a deterministic template replaces it;
- the dossier's `guardrail_notes` list every intervention.

What this does *not* prove: that the model's reading of a genuine record is correct (see README, real-LLM findings).

## 3. Failure modes (what happens, and that it fails safe)

| failure | behaviour |
|---|---|
| specialist returns malformed / truncated JSON | tolerant parse → bracket repair → per-finding coercion (`OTHER_ANOMALY`); if unusable, dossier marked incomplete, action ≥ `REQUEST_MANUAL_KYC` |
| MCP tool errors | surfaced as `TOOL_ERRORS`, dossier incomplete — never read as "no anomaly" |
| model fabricates a citation / hash | dropped by hash re-verification |
| model invents an ID or amount in prose | narrative rejected, template used |
| prompt injection in a retrieved document | stripped at the MCP boundary, reported as `PROMPT_INJECTION_DETECTED` → audit hold |
| investigator unreachable / times out | 2 attempts, `INVESTIGATION_FAILED` ledger entry; case stays `INVESTIGATING`; payment already held |
| audit service down | `AUTO_APPROVE` is **not** returned: the gateway answers `503 AUDIT_PENDING` (retryable) and nothing is releasable. Holds/blocks are returned with `audit_status=PENDING`. A human disposition becomes `AUDIT_PENDING` (HTTP 202) and is not counted as complete. Everything queues in the outbox (§4c) and is reconciled when the ledger returns |
| bank/registry verification API down | circuit breaker opens, +0.15 risk penalty, cached/fallback verification |
| duplicate delivery of the same invoice | idempotent: same decision, same UUIDv5 key |
| scoring model missing | scoring service fails its startup — no silent default model |

## 4. Why these boundaries

- **scoring** is CPU-bound, latency-critical and stateless → scales on CPU, min instances ≥ 1, never calls an LLM.
- **investigator + specialists** are I/O- and LLM-bound, slow, bursty → scale to zero, separate A2A services so each can use a different model, prompt and tool allow-list, and can be redeployed independently.
- **MCP servers** isolate data access: the only code that touches the warehouse on behalf of an LLM is ~250 lines of typed, read-only, parameterised, PII-masking functions.
- **audit** has exactly one writer because a hash chain needs a total order.
- **case** owns human state and KPIs; **gateway** owns idempotency and routing.

## 4b. Tier-1 controls (non-waivable)

Tier 1 is the only place a payment policy is enforced. Every rule below is mandatory: there is no flag that disables one, and Tier 2 cannot override a Tier-1 result.

| Rule | Blocks when | Policy |
|---|---|---|
| `PO_MISSING` | the invoice has no PO reference | POL-001 |
| `PO_INVALID` | the PO does not exist, belongs to another vendor, has a non-positive amount, a different currency, or was issued after the invoice | POL-001 |
| `GOODS_RECEIPT_MISSING_LATE_OR_SHORT` | no goods receipt, one posted after the invoice date, or one covering less than `GR_MIN_COVERAGE` (0.95) of the invoice | POL-001 |
| `PO_NOT_APPROVED_OR_SOD_VIOLATION` | the PO has no approver, or creator == approver | POL-002 |
| `DUAL_APPROVAL_REQUIRED` | invoice or PO ≥ `DUAL_APPROVAL_LIMIT` ($50k) without a second approver independent of the first and of the creator | POL-002 |
| `EXACT_DUPLICATE_INVOICE`, `BANK_MODIFIED_WITHIN_72_HOURS`, `SANCTIONS_OFAC_HIT`, `PO_CEILING_TOLERANCE_EXCEEDED`, `THRESHOLD_PROXIMITY_SPLIT_DETECTED` | fraud signals | various |

Fail-closed behaviour: if a rule raises, `RuleEngine` records its name in `Tier1Result.errors`, sets `incomplete=True` and adds a message. `route_for` (shared by online scoring, training/evaluation and replay) never returns `APPROVE` for an incomplete or blocked Tier 1; an incomplete result routes to `INVESTIGATE`, and `decide_action` turns it into `HOLD_PAYMENT`. Every result carries `policy_version` (pack id plus a hash of the rules and their parameters) so a changed control is visible in the audit trail. Changing a control means a reviewed code change; `GR_MIN_COVERAGE` and `DUAL_APPROVAL_LIMIT` are the only tunable parameters.

Data note: `PurchaseOrder.second_approved_by` is a new optional field. Records ingested without it will fail `DUAL_APPROVAL_REQUIRED` above the limit, which is intended. The synthetic generator fills it deterministically (no RNG draws, so seeds keep their data).

## 4c. Audit guarantees

- **Atomic state + event.** The gateway (decision) and case service (disposition) write the audit event into an `audit_outbox` table in the *same database transaction* as the state change (`common/outbox.py`). A crash can neither lose the event nor leave it without its state.
- **Acknowledgement before finality.** A decision is `audit_status=RECORDED` (and `payment_release_allowed=true` for an approval) only after the audit service returns the ledger block and the client has recomputed its hash and checked event type, record and event id. A case moves `PENDING_REVIEW → AUDIT_PENDING → DISPOSED` only on that verified acknowledgement; both flips happen in the transaction that marks the outbox row published.
- **Exactly once in the chain.** Every event has a stable `event_id` (`DECISION:<idempotency key>`, `HUMAN_DISPOSITION:<case>`, or a generated id for dossier events) stored inside the hashed payload. The ledger returns the original block for a repeated `event_id`, including after a restart, so a crash between "ledger append" and "mark published" only causes a harmless re-publish.
- **Never silently discarded.** Pending events retry with exponential back-off (1 s → 60 s) from a dispatcher that also runs once at start-up (crash recovery). Operators see them at `GET /v1/audit/outbox`, can reconcile with `POST /v1/audit/outbox/drain` (which also verifies the whole chain), and are alerted by the `p2p_audit_outbox_pending` / `p2p_audit_outbox_oldest_age_seconds` gauges, the `audit_outbox_stuck` log (older than `AUDIT_OUTBOX_ALERT_SEC`) and `/health` reporting `degraded`.
- **Single writer preserved.** Only the audit service appends; callers only submit events.
- **Production sink.** `ENV=staging|prod` refuses to start unless `AUDIT_SINK=gcs` with a bucket. Terraform `environment` (default `prod`) makes the plan fail unless `lock_audit_retention=true` and retention ≥ `min_audit_retention_days` (7 years). Note: the Terraform change has not been run through `terraform validate` here (no binary available); review the plan.

## 5. ML notes

- Temporal split 65/15/20 after a 90-day history warm-up; Tier 2 is trained and scored only on invoices that pass a complete Tier 1 (not blocked, no rule error).
- LightGBM (`scale_pos_weight`, Platt-calibrated on the validation slice) + Isolation Forest (top-5% tail) + graph-link score, combined as a noisy-OR so independent signals only add evidence; TreeSHAP from `pred_contrib`.
- Single-row inference was the latency bottleneck: sklearn's Isolation Forest costs ~53 ms/row (per-tree joblib overhead); `ml/fast_iforest.py` precomputes node tables and is numerically identical (tested), ~1.2 ms/row. LightGBM is pinned to one thread.
- Drift: PSI with stored bin proportions (not re-derived from quantiles — that is wrong for tied/capped features) + Wasserstein, per feature.

## 6. Security

Bearer token between all services (REST, MCP, A2A); `/health`, `/metrics` and agent cards stay open. PII (tax id, IBAN, phone) is masked in tool output; graph results redact shared values for employee links. Tool allow-lists per agent plus a `before_tool_callback` audit log. Production hardening path: Cloud Run internal ingress + Direct VPC egress + OIDC identity tokens (`roles/run.invoker` per caller), Secret Manager rotation, IAP in front of the console.

## 7. Scaling notes

Hot path is stateless except SQLite (read-only) → horizontal. Replace `Warehouse` with BigQuery for history and Memorystore/Bigtable for online aggregates before exceeding a single node's page cache. Ingest from Pub/Sub by publishing invoice events to the gateway (or a push subscription). For >1 gateway instance set `DECISION_DB_URL` to Cloud SQL (already supported). Audit is intentionally a singleton; shard by entity code if one chain becomes the bottleneck.
