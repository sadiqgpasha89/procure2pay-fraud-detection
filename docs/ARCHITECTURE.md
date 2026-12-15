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

## 4d. Idempotency and the Tier-3 queue
The gateway's idempotency is a database state machine, not a cache (`services/gateway/jobs.py`, tables `invoice_requests` and `investigation_jobs` in the shared Cloud SQL database, next to the audit outbox):

```
invoice:  (none) ─claim─▶ PROCESSING(owner, lease) ─decide─▶ DECIDED          job:  PENDING ─claim(lease)─▶ RUNNING ─▶ SUCCEEDED
                              │ lease expires → another replica takes over            ▲  └─ fail → back-off → PENDING        └─ attempts exhausted → DEAD (dead letter)
                              └ owner that lost its lease cannot commit                └───────────── operator requeue ────────────────┘
```
* **Claim**: one `INSERT … ON CONFLICT DO NOTHING … RETURNING` on the invoice's primary key. Of N concurrent requests on any number of replicas exactly one becomes the owner; the others poll for `DECIDED` and return the owner's decision (or 503 `PROCESSING`, retryable, after `IDEMPOTENCY_WAIT_SEC`). If the owner dies, its lease (`IDEMPOTENCY_LEASE_SEC`) lapses and one waiter takes over (compare-and-set).
* **Decide**: a compare-and-set on `(owner, PROCESSING)` that, in the same transaction, stores the decision, enqueues the audit event and inserts the investigation job (unique per invoice). A crash leaves either nothing (the claim expires and is redone; case creation is idempotent per invoice) or all three.
* **Investigation queue**: durable rows, claimed with a lease by whichever replica's worker polls first (`INVESTIGATION_POLL_SEC`, woken immediately after a decision). A killed worker simply stops holding the lease; another replica resumes the job. Failures retry with exponential back-off up to `INVESTIGATION_MAX_ATTEMPTS`, then the job is **dead-lettered**: the case is flagged `INVESTIGATION_FAILED`, an `INVESTIGATION_FAILED` audit event is written, `/health` reports `degraded`, and `POST /v1/investigations/{case_id}/requeue` (approver/administrator) restarts it. A worker that dies on its final attempt is dead-lettered rather than retried forever.
* **Idempotent stages**: the dossier attach is first-write-wins in the case service; a retry first checks whether the dossier already exists and skips the (paid) investigation if so; audit events use deterministic ids (`CASE_DOSSIER_COMPILED:<case>`, `INVESTIGATION_FAILED:<case>:<generation>`), so duplicate delivery produces no second dossier and no second ledger block. Case creation is race-safe (unique `invoice_id`; the loser returns the winner's case).
* **Observability**: `GET /v1/investigations` (state, attempts, last error, dossier reference), `/v1/pending`, Prometheus `p2p_investigation_jobs{state}` and `p2p_investigation_oldest_pending_seconds`. Replays of `/v1/evaluate` return the current job status in `investigation`.
* **Why not Cloud Tasks / Pub/Sub?** The queue lives in the database the decision already commits to, which is what makes "decision + audit event + job" atomic without a distributed transaction; the lease/ack/retry/dead-letter semantics are the same ones a broker gives. Moving dispatch to Cloud Tasks later only changes who calls `claim_due`; the job table stays the source of truth. Cloud Run gateways run with CPU always allocated (and `min=1`) so workers keep running between requests.
* Tests: `tests/unit/test_idempotency_queue.py` (SQLite and PostgreSQL: 50-way claim race over three store instances, lease takeover, zombie owner, retry/back-off/dead-letter/requeue, poison pill, duplicate delivery) and `tests/e2e/test_ha_postgres.py` (real stack on PostgreSQL + three gateway processes: 50 concurrent requests → one decision, one case, one job, one dossier, one audit block each; SIGKILL of the replica running an investigation → another replica completes it).

## 4e. Currency normalisation and approval limits
Every amount comparison, every feature and every approval limit is evaluated in ONE base currency (`BASE_CURRENCY`, default USD). `common/fx.py` is the only place that converts; the feature builder, the Tier-1 rules, the ERP tools, the investigator and the training pipeline all go through it, so training and online scoring cannot diverge.

* **Rates.** Approved daily rates with an effective date, a source and a version (`FX_RATES_PATH`, loaded once per process). The rate used is the latest one effective ON OR BEFORE the transaction date (no look-ahead) and no older than `FX_MAX_AGE_DAYS` (a long weekend passes; a dead feed does not). Invoice and PO are converted at the invoice date's rate so FX drift between PO and invoice is not billed as price variance; history is converted at each invoice's own date; the goods receipt is in the PO currency.
* **Fail closed.** An unsupported currency (`SUPPORTED_CURRENCIES`), a currency with no rate, a stale rate or a non-finite amount raises `FxError`. The Tier-1 rule `FxNormalisation` turns that into an **incomplete** control (`FX_NORMALISATION_UNAVAILABLE`): the case is held for manual review, the base amount is reported as 0 rather than guessed, and no route can be APPROVE. Parity is never assumed.
* **PO/invoice currency mismatch** is its own non-waivable violation (`CURRENCY_MISMATCH`). The economic variance (both sides in base currency) is still computed and shown to the reviewer, but the case cannot auto-approve.
* **Approval limits** come from the delegation-of-authority policy (`DOA_POLICY_JSON`: `{"currency": "USD", "limits": {"ENT-01": 50000, "*": 50000}}`). The policy must be stated in the base currency and have a `"*"` default; both are checked at start-up. The limit is per legal entity, and the policy is part of the versioned control set. `DUAL_APPROVAL_LIMIT` remains the default for `"*"`.
* **Provenance** travels with the decision: `ScoringResult` keeps the original amount/currency, the base amount, the rate, its date, source and version; the audit event payload carries the same `amounts` block; the ERP tools return it and a verifiable `FX:<ccy>@<date>` evidence record; the dossier and the console show "10,000.00 EUR ≈ 10,800.00 USD (rate 1.08 effective 2026-03-10, SOURCE vN)" with the limit and legal entity applied.
* **The rate feed is external.** The shipped `fx_rates.json` is a deterministic synthetic reference table (source `SYNTH-REFERENCE`) so the demo and tests run offline; production must point `FX_RATES_PATH` at the treasury-approved table (or replace `FxRates.load`). That feed, and the approved currency list and DOA table, are business decisions this repository cannot make.
* Tests: `tests/unit/test_currency.py` (same-currency, cross-currency, missing/stale/unsupported FX, raw-number trap, dual-approval boundaries in USD and EUR, rate change across the invoice date, per-entity limits, split-invoice in base currency, audit payload, training/online parity, ERP evidence), plus the Tier-1 suite and a browser test for the amount line.

## 4f. Model drift: monitoring, response policy and promotion control
Drift is enforced by the running decision service, not reported after the fact (`ml/drift_monitor.py`, `ml/governance.py`).

```
scoring instance ──record every feature vector──▶ feature_observations ─┐
                                                                        ▼
 scheduler (lease: exactly one instance per interval) ─▶ evaluate(window vs the exact bundle's training baseline) ─▶ drift_evaluations ──▶ every instance's DriftGate
                                                                        │ PSI + Wasserstein per feature, schema / missing-value / coverage checks            (cached DRIFT_STATE_TTL_SEC)
                                                                        └▶ drift_alerts + ERROR log + optional webhook + Prometheus gauges
```
* **State is shared, not local.** Verdicts live in the case database (`CASE_DB_URL`). Every instance reads the latest verdict for its model version, so all instances agree and a restart loses nothing. The schedule is a database lease per model version: every instance ticks (`DRIFT_TICK_SEC`), exactly one wins each `DRIFT_INTERVAL_SEC`; a failed run is retried after five minutes. `POST /v1/drift/evaluate` (identity `ops`; Cloud Scheduler) runs one on demand.
* **Response policy** (`drift-policy-1+<hash of its parameters>`, recorded on every decision and audit event). Only `Route.APPROVE` can be changed, only towards a human: Tier-1 blocks and Tier-2 investigations are never relaxed.

  | state | what drives it | response |
  |---|---|---|
  | `STABLE`, `INSUFFICIENT_DATA` (< `DRIFT_MIN_SAMPLES`), `UNEVALUATED` | all PSI < 0.10 / no verdict possible yet | normal routing |
  | `MARGINAL_SHIFT` | max PSI 0.10–0.25, or observation coverage < `DRIFT_MIN_COVERAGE` | alert; a deterministic `DRIFT_MARGINAL_REVIEW_FRACTION` of would-be auto-approvals goes to an analyst (shadow review) |
  | `SEVERE_DRIFT` | max PSI ≥ 0.25, a feature-schema change, a feature missing/non-finite in > `DRIFT_MAX_MISSING_RATE` of observations, or no observations at all | alert; **model-driven auto-approval is disabled** (every approval becomes an investigation) |
  | `MONITOR_STALE`, `MONITOR_UNAVAILABLE` | the last verdict is older than `DRIFT_STATE_MAX_AGE_SEC`, or the state was never readable | treated as severe (fail closed) |

  The PSI thresholds are constants, not settings. Independently of any verdict, a single vector with a missing/extra feature or a non-finite value is never auto-approved.
* **Alerts** carry model version, affected features (PSI, Wasserstein, sample size), sample size and window start/end; they are stored (operator console, `GET /v1/drift`), logged at ERROR (`drift_alert`, picked up by the Terraform log metric and alert policy) and POSTed to `DRIFT_ALERT_WEBHOOK_URL` if set. Metrics: `p2p_drift_status`, `p2p_drift_psi`, `p2p_drift_max_psi`, `p2p_drift_sample_size`, `p2p_drift_last_evaluation_timestamp_seconds`, `p2p_drift_quality_issues`, `p2p_drift_gate_total`, `p2p_drift_observation_errors_total`.
* **Promotion needs a human.** A training run registers a `CANDIDATE` in `model_registry` and does not write `current`. In staging/prod the scorer loads only the entry a person with the `risk_owner` role approved (`POST /v1/models/<id>/approve`, with a written rationale); the creator of a candidate can never approve it (four eyes), the decision and its audit event commit in one transaction, and scoring instances switch within one tick. Thresholds (`tau1`/`tau2`) are part of the release: a recalibration is `POST /v1/models/thresholds`, a candidate like any other, and the `TAU_*` settings do not apply in staging/prod. `ENV=dev` promotes itself so the local demo works.
* **Regression fixture.** `tests/fixtures/eval_report_drift.json` records the SEVERE_DRIFT the committed evaluation report already shows (max PSI 0.427, `approver_concentration`); the test replays that profile through the production path and asserts no auto-approval, and fails if the report and the fixture diverge.
* **What this does not do.** It does not retrain by itself, and "shadow review" means a human looks at a sample of approvals; measuring their outcome against the model is the analyst process, not code here. The shipped model is trained on synthetic data, which is why the committed report already shows severe drift on its own held-out period.

## 5. ML notes

- Temporal split 65/15/20 after a 90-day history warm-up; Tier 2 is trained and scored only on invoices that pass a complete Tier 1 (not blocked, no rule error).
- LightGBM (`scale_pos_weight`, Platt-calibrated on the validation slice) + Isolation Forest (top-5% tail) + graph-link score, combined as a noisy-OR so independent signals only add evidence; TreeSHAP from `pred_contrib`.
- Single-row inference was the latency bottleneck: sklearn's Isolation Forest costs ~53 ms/row (per-tree joblib overhead); `ml/fast_iforest.py` precomputes node tables and is numerically identical (tested), ~1.2 ms/row. LightGBM is pinned to one thread.
- Drift: PSI with stored bin proportions (not re-derived from quantiles — that is wrong for tied/capped features) + Wasserstein, per feature.

## 6. Security

**Identity, not a shared secret.** `p2p/common/identity.py` puts one fail-closed gate (`IdentityMiddleware`) in front of every service, including the MCP and A2A transports. Only `/health`, `/metrics` and the public agent card are open. Every other route must match a rule in `POLICY` (callee → method/path → allowed *service identities* and *operator roles*); a route with no rule is denied even to authenticated callers, and a test enumerates the real routes of every app to prove it.

| Caller → callee | Credential | Checked |
|---|---|---|
| service → service | `AUTH_MODE=jwt`: Ed25519 JWT signed with the caller's own key; `oidc` (GCP): Google ID token of the caller's service account | issuer is a registered service, audience = *this* callee, `exp`/`iat`/`jti` present, lifetime ≤ 5 min, algorithm pinned (no `none`/HS*), then the per-route allow-list |
| operator → console | `OPERATOR_AUTH=iap` (Cloud IAP) or `jwt` (any OIDC IdP) | signature, issuer, audience, expiry; roles from the token or `OPERATOR_ROLES_JSON` |

- A service holds only **its own** private key; tokens are minted per request (cached ≤ 60 s) and bound to one callee, so a stolen token is useless elsewhere and a compromised service can only call what the table lists for it. In particular only `gateway` and `case` can write the audit ledger (`POST /v1/entries`); no human and no other service can.
- **Operators.** Roles: `analyst`, `investigator`, `approver`, `auditor`, `administrator`. Analysts read; investigators/approvers dispose; **overriding a recommendation needs `approver`**; the outbox/reconciliation views are `auditor`/`administrator`. The actor of a disposition and of its audit event is the verified principal. `analyst_id` in a body is accepted only if it equals that principal (otherwise 403), so nobody can act as someone else.
- **The console** is served only to an authenticated operator and never contains a service credential; the browser does not send an actor.
- **Startup guard.** `ENV=staging|prod` refuses to start unless `AUTH_MODE` is `jwt`/`oidc` (so an empty or placeholder `SERVICE_TOKEN`, or any shared bearer secret, fails), `OPERATOR_AUTH` is `iap`/`jwt` with its settings, `SERVICE_TOKEN` is unset, and the audit sink is the GCS WORM bucket.
- **Development only.** `AUTH_MODE=off|shared` and `OPERATOR_AUTH=dev` (no login; dev principal with all roles, or `X-Operator-Id`/`X-Operator-Roles` headers) exist so the stack runs on a laptop. `Settings` rejects all three outside `ENV=dev`, and every service logs `auth_weak` at start-up while they are active. For a realistic local run: `python -m p2p.common.identity gen-keys DIR`, then `AUTH_MODE=jwt SERVICE_KEY_DIR=DIR SERVICE_PUBLIC_KEYS_JSON=$(cat DIR/public-keys.json) python -m p2p.stack up` (each process is handed only its own key; see `tests/e2e/test_full_stack_jwt.py`).
- **GCP.** Terraform no longer provisions a shared secret or binds any public principal: each service runs as its own service account in `AUTH_MODE=oidc`, `roles/run.invoker` is granted per caller (`local.callers`, mirroring `POLICY`), non-edge services use internal-only ingress, the gateway and console sit behind a load balancer (the console behind IAP). Not run through `terraform validate` here (no binary available): review the plan. **Credentials are never in Terraform state**: the database users and the `p2p-state-dsn` secret *version* are created out of band by `python -m p2p.ops.rotate_db_credentials` (Terraform owns only the secret container, IAM and references), and state lives in a private, versioned, CMEK-encrypted remote bucket; see `docs/OPERATIONS.md`.
- PII (tax id, IBAN, phone) is masked in tool output; graph results redact shared values for employee links. Tool allow-lists per agent plus a `before_tool_callback` audit log.

### Investigator console (browser)
ERP-, dossier- and request-derived strings are attacker-influenced, so the console never treats them as markup:
- It renders only through DOM APIs (`createElement`, `textContent`, text nodes). The `el()` helper accepts no arbitrary attributes, and there is no `innerHTML`, no inline handler and no inline script or style (`static/console.{html,js,css}`).
- Every response carries `Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; connect-src 'self'; ... frame-ancestors 'none'; require-trusted-types-for 'script'`, plus `nosniff`, `no-referrer` and `no-store`. A missed sink therefore fails closed in the browser.
- `invoice_id` / `vendor_id` must match `^[A-Za-z0-9][A-Za-z0-9._:/-]{0,63}$` and rationale/analyst lengths are capped at the API boundary.
- `tests/unit/test_console_xss.py` drives the real console in Chrome/Chromium (playwright; skipped if none is installed, set `P2P_CHROME`) with hostile identifiers, dossier fields, evidence claims, actors and server errors, and asserts nothing executes and no injected nodes exist.

## 7. Scaling notes

Hot path is stateless except SQLite (read-only) → horizontal. Replace `Warehouse` with BigQuery for history and Memorystore/Bigtable for online aggregates before exceeding a single node's page cache. Ingest from Pub/Sub by publishing invoice events to the gateway (or a push subscription). For >1 gateway instance set `DECISION_DB_URL` to Cloud SQL (already supported). Audit is intentionally a singleton; shard by entity code if one chain becomes the bottleneck.
