"""Single source of runtime configuration (12-factor: everything is an env var).

Defaults describe the *open-stack* deployment (SQLite, NumPy vector store, Ollama or offline
reference model, JSONL ledger) so the whole system runs on a laptop for ~zero cost. Setting the
`*_PROVIDER` / `*_BACKEND` variables switches individual components to Google Cloud services.
"""
from __future__ import annotations

from functools import cached_property, lru_cache
from pathlib import Path
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


PLACEHOLDER_TOKENS = {"", "changeme", "change-me", "change_me", "dev", "dev-token", "devtoken", "secret", "s3cret", "password", "token", "test", "example", "default", "admin", "123456"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ── runtime ────────────────────────────────────────────────────────────────
    ENV: Literal["dev", "staging", "prod"] = "dev"
    LOG_LEVEL: str = "INFO"
    DATA_DIR: Path = Path("data/runtime")  # sqlite warehouse, vector index, models, ledger
    SERVICE_TOKEN: str = ""  # shared bearer token for service-to-service calls — AUTH_MODE=shared, development only
    # ── identity (see p2p.common.identity) ────────────────────────────────────
    # auto = "shared" if SERVICE_TOKEN is set else "off". staging/prod must use jwt or oidc: the other two are local-development modes.
    AUTH_MODE: Literal["auto", "off", "shared", "jwt", "oidc"] = "auto"
    SERVICE_NAME: str = ""  # this process's service identity (gateway, case, ...); set by p2p.serve
    SERVICE_PRIVATE_KEY: str = ""  # jwt: this service's own Ed25519 key (PEM, or a path to a mounted secret); no other service's key is ever needed
    SERVICE_PUBLIC_KEYS_JSON: str = ""  # jwt: {"gateway": "<PEM public key>", ...}; public, safe to ship in config
    SERVICE_ACCOUNTS_JSON: str = ""  # oidc: {"gateway": "gateway@project.iam.gserviceaccount.com", ...}
    OPERATOR_AUTH: Literal["dev", "jwt", "iap"] = "dev"  # who may use the console: dev (no login; ENV=dev only), a signed JWT, or Cloud IAP
    OPERATOR_PUBLIC_KEY: str = ""  # jwt: identity provider's public key (PEM or path)
    OPERATOR_ISSUER: str = ""
    OPERATOR_AUDIENCE: str = ""
    IAP_AUDIENCE: str = ""  # iap: /projects/<number>/global/backendServices/<id>
    OPERATOR_ROLES_JSON: str = ""  # {"alice@corp.com": ["investigator"], ...}; overrides the token's own roles claim

    # ── service topology (override per environment; on Cloud Run these are service URLs) ──
    SCORING_URL: str = "http://127.0.0.1:8101"
    CASE_URL: str = "http://127.0.0.1:8102"
    AUDIT_URL: str = "http://127.0.0.1:8103"
    GATEWAY_URL: str = "http://127.0.0.1:8100"
    MCP_ERP_URL: str = "http://127.0.0.1:8201/mcp"
    MCP_GRAPH_URL: str = "http://127.0.0.1:8202/mcp"
    MCP_KNOWLEDGE_URL: str = "http://127.0.0.1:8203/mcp"
    GRAPH_ANALYST_URL: str = "http://127.0.0.1:8301"
    DOC_AUDITOR_URL: str = "http://127.0.0.1:8302"
    INVESTIGATOR_URL: str = "http://127.0.0.1:8300"

    # ── decision policy (Tier 1/2) ─────────────────────────────────────────────
    TAU_1: float = 0.35  # below → auto-approve
    TAU_2: float = 0.70  # at/above → high risk
    BANK_FREEZE_HOURS: int = 72
    PO_VARIANCE_TOLERANCE: float = 0.10
    DUAL_APPROVAL_LIMIT: float = 50_000.0  # default delegation-of-authority limit, in BASE_CURRENCY (see DOA_POLICY_JSON for per-legal-entity limits)
    # ── currency: every comparison and every limit is in ONE base currency, using an approved FX table (see p2p.common.fx) ──
    BASE_CURRENCY: str = "USD"
    SUPPORTED_CURRENCIES: str = "USD,EUR,GBP,INR,JPY"  # comma-separated ISO codes; anything else is held, never assumed to be at parity
    FX_RATES_PATH: str = ""  # approved rate table written by the treasury feed (default DATA_DIR/fx_rates.json)
    FX_MAX_AGE_DAYS: int = 4  # a rate older than this on the transaction date is stale: hold for review (4 covers a long weekend)
    DOA_POLICY_JSON: str = ""  # {"currency": "USD", "limits": {"ENT-01": 50000, "ENT-02": 25000, "*": 50000}}; limits are in the base currency, per legal entity
    GR_MIN_COVERAGE: float = 0.95  # goods receipt value must cover at least this share of the invoice total (3-way match)
    OCR_CONFIDENCE_MIN: float = 0.85
    FALLBACK_RISK_PENALTY: float = 0.15
    CIRCUIT_FAIL_MAX: int = 5
    CIRCUIT_RESET_SEC: float = 30.0

    # ── Tier 3 LLM ─────────────────────────────────────────────────────────────
    # offline : deterministic reference model, no network / no key (CI, demos, cold-start)
    # ollama  : open-weights model via LiteLLM (cheapest "real" LLM)
    # vertex  : Gemini on Vertex AI
    LLM_PROVIDER: Literal["offline", "ollama", "vertex"] = "offline"
    GEMINI_MODEL: str = "gemini-3.5-flash"
    OLLAMA_MODEL: str = "ollama_chat/gemma3:12b"
    OLLAMA_API_BASE: str = "http://127.0.0.1:11434"
    OLLAMA_THINK: bool = False  # reasoning/"thinking" mode burns the output-token budget and truncates JSON (measured 15s→2.5s per call with it off)
    # Forced first-hop tool calls issued by a callback instead of the model. Small open models often skip tools when thinking is off;
    # the first hop is deterministic anyway (same ERP/graph lookups for every invoice), so the LLM only has to interpret results.
    # auto = on for ollama, off for vertex (Gemini plans tool use reliably)
    TOOL_PREFETCH: Literal["auto", "on", "off"] = "auto"
    INVESTIGATION_TIMEOUT_SEC: float = 60.0

    # ── RAG ────────────────────────────────────────────────────────────────────
    EMBEDDING_PROVIDER: Literal["lexical", "ollama", "vertex"] = "lexical"
    OLLAMA_EMBED_MODEL: str = "nomic-embed-text"
    VERTEX_EMBED_MODEL: str = "text-embedding-005"
    RAG_TOP_K: int = 4

    # ── GCP (only read when a *_BACKEND is switched to gcp) ───────────────────────
    GOOGLE_CLOUD_PROJECT: str = ""
    GOOGLE_CLOUD_LOCATION: str = "us-central1"
    AUDIT_SINK: Literal["file", "gcs"] = "file"
    AUDIT_GCS_BUCKET: str = ""
    AUDIT_BQ_TABLE: str = ""  # project.dataset.table, optional analytics sink

    # ── audit outbox (decisions and dispositions are only final once the ledger has acknowledged them) ──
    IDEMPOTENCY_LEASE_SEC: float = 60.0  # how long one gateway instance may hold the claim on an invoice before another may take it over
    IDEMPOTENCY_WAIT_SEC: float = 30.0  # a concurrent duplicate waits this long for the owner's decision before answering 503 PROCESSING (retryable)
    INVESTIGATION_LEASE_SEC: float = 180.0  # a worker that stops renewing for this long (killed, scaled down) loses the job to another instance
    INVESTIGATION_MAX_ATTEMPTS: int = 5  # then the job is dead-lettered, the case is flagged INVESTIGATION_FAILED and an operator can requeue it
    INVESTIGATION_BACKOFF_SEC: float = 2.0  # exponential: 2, 4, 8, 16 … (capped at 5 min)
    INVESTIGATION_POLL_SEC: float = 2.0
    INVESTIGATION_CONCURRENCY: int = 4
    # ── model drift monitoring (see p2p.ml.drift_monitor): PSI >= 0.25 disables model-driven auto-approval until a human re-qualifies the model ──
    DRIFT_INTERVAL_SEC: float = 86400.0  # one evaluation per interval, run by whichever scoring instance claims it (a lease in the database)
    DRIFT_TICK_SEC: float = 30.0  # how often an instance checks whether an evaluation is due
    DRIFT_WINDOW_HOURS: float = 168.0  # recent production feature vectors compared with the bundle's training baseline
    DRIFT_MIN_SAMPLES: int = 200  # fewer observations than this in the window: INSUFFICIENT_DATA (no drift verdict, quality checks still run)
    DRIFT_MAX_SAMPLES: int = 5000
    DRIFT_MAX_MISSING_RATE: float = 0.02  # a feature missing/NaN in more than this share of observations is a data-quality failure (treated as severe)
    DRIFT_MIN_COVERAGE: float = 0.9  # observations / decided invoices below this = the observation feed is losing data (marginal; none at all = severe)
    DRIFT_MARGINAL_REVIEW_FRACTION: float = 0.10  # MARGINAL_SHIFT: this deterministic share of would-be auto-approvals goes to a human as a shadow review
    DRIFT_STATE_TTL_SEC: float = 5.0  # how long a scoring instance caches the shared drift state
    DRIFT_STATE_MAX_AGE_SEC: float = 259200.0  # a drift state older than this means the monitor stopped: auto-approval is disabled (fail closed)
    DRIFT_ALERT_WEBHOOK_URL: str = ""  # optional: POST the alert JSON here (https in staging/prod); alerts are always logged at ERROR and stored
    AUDIT_OUTBOX_INTERVAL_SEC: float = 5.0  # dispatcher / reconciliation cadence
    AUDIT_OUTBOX_ALERT_SEC: float = 300.0  # an unacknowledged event older than this is reported as stuck (log + gauge + /health)

    @property
    def auth_mode(self) -> str:
        return ("shared" if self.SERVICE_TOKEN else "off") if self.AUTH_MODE == "auto" else self.AUTH_MODE

    @model_validator(mode="after")
    def _production_guards(self) -> "Settings":
        """Shared environments must be configured securely, or not start at all."""
        errs: list[str] = []
        shared_env = self.ENV in ("staging", "prod")
        mode = self.auth_mode
        if shared_env:
            if self.AUDIT_SINK != "gcs" or not self.AUDIT_GCS_BUCKET:
                errs.append("AUDIT_SINK=gcs with AUDIT_GCS_BUCKET (a WORM bucket) is required; the local file ledger is dev-only")
            if mode in ("off", "shared"):
                why = "SERVICE_TOKEN is empty" if not self.SERVICE_TOKEN else ("SERVICE_TOKEN is a development placeholder" if self.SERVICE_TOKEN.strip().lower() in PLACEHOLDER_TOKENS
                                                                                 else "a shared bearer secret gives every service the same authority")
                errs.append(f"AUTH_MODE must be jwt or oidc (effective mode is '{mode}': {why})")
            elif self.SERVICE_TOKEN:
                errs.append("SERVICE_TOKEN must not be set outside ENV=dev")
            if self.OPERATOR_AUTH == "dev":
                errs.append("OPERATOR_AUTH must be jwt or iap (the dev operator mode has no login)")
        if mode == "jwt" and not self.SERVICE_PUBLIC_KEYS_JSON:
            errs.append("AUTH_MODE=jwt requires SERVICE_PUBLIC_KEYS_JSON")
        if mode == "oidc" and not self.SERVICE_ACCOUNTS_JSON:
            errs.append("AUTH_MODE=oidc requires SERVICE_ACCOUNTS_JSON")
        if self.OPERATOR_AUTH == "jwt" and not (self.OPERATOR_PUBLIC_KEY and self.OPERATOR_ISSUER and self.OPERATOR_AUDIENCE):
            errs.append("OPERATOR_AUTH=jwt requires OPERATOR_PUBLIC_KEY, OPERATOR_ISSUER and OPERATOR_AUDIENCE")
        if self.OPERATOR_AUTH == "iap" and not self.IAP_AUDIENCE:
            errs.append("OPERATOR_AUTH=iap requires IAP_AUDIENCE")
        if self.DRIFT_STATE_MAX_AGE_SEC < 2 * self.DRIFT_INTERVAL_SEC:
            errs.append("DRIFT_STATE_MAX_AGE_SEC must be at least twice DRIFT_INTERVAL_SEC (otherwise a healthy monitor would look stale)")
        if not 0.0 <= self.DRIFT_MARGINAL_REVIEW_FRACTION <= 1.0:
            errs.append("DRIFT_MARGINAL_REVIEW_FRACTION must be between 0 and 1")
        if shared_env and self.DRIFT_ALERT_WEBHOOK_URL and not self.DRIFT_ALERT_WEBHOOK_URL.startswith("https://"):
            errs.append("DRIFT_ALERT_WEBHOOK_URL must be https")
        try:
            self.doa_policy  # parse now: a bad or wrongly-denominated approval-limit policy must stop the service, not surface mid-payment-run
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f"invalid DOA_POLICY_JSON: {exc}") from exc
        if errs:
            raise ValueError(f"insecure configuration for ENV={self.ENV}: " + "; ".join(errs))
        return self

    # ── derived paths ──────────────────────────────────────────────────────────
    @property
    def warehouse_path(self) -> Path:
        return self.DATA_DIR / "warehouse.sqlite"

    @property
    def model_dir(self) -> Path:
        return self.DATA_DIR / "models"

    @property
    def rag_dir(self) -> Path:
        return self.DATA_DIR / "rag"

    @property
    def ledger_path(self) -> Path:
        return self.DATA_DIR / "audit" / "ledger.jsonl"

    @property
    def fx_rates_path(self) -> Path:
        return Path(self.FX_RATES_PATH) if self.FX_RATES_PATH else self.DATA_DIR / "fx_rates.json"

    @cached_property
    def doa_policy(self):
        from p2p.common.fx import DoaPolicy
        if not self.DOA_POLICY_JSON.strip():
            return DoaPolicy(self.BASE_CURRENCY.upper(), {"*": self.DUAL_APPROVAL_LIMIT})
        import json
        doc = json.loads(self.DOA_POLICY_JSON)
        limits = {str(k): float(v) for k, v in doc.get("limits", {}).items()}
        if "*" not in limits:
            raise ValueError('DOA_POLICY_JSON must define a default limit under "*"')
        if any(v <= 0 for v in limits.values()):
            raise ValueError("DOA limits must be positive")
        if str(doc.get("currency", "")).upper() != self.BASE_CURRENCY.upper():
            raise ValueError(f"DOA limits are declared in {doc.get('currency')!r} but BASE_CURRENCY is {self.BASE_CURRENCY!r}: state the limits in the base currency")
        return DoaPolicy(self.BASE_CURRENCY.upper(), limits)

    @property
    def case_db_url(self) -> str:
        return f"sqlite:///{(self.DATA_DIR / 'cases.sqlite').resolve()}"

    @property
    def decision_db_path(self) -> Path:
        return self.DATA_DIR / "decisions.sqlite"

    def auth_headers(self) -> dict[str, str]:
        """Static header for AUTH_MODE=shared (development). jwt/oidc credentials are minted per request by `p2p.common.identity.ServiceAuth`."""
        return {"Authorization": f"Bearer {self.SERVICE_TOKEN}"} if self.auth_mode == "shared" else {}


@lru_cache
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    get_settings.cache_clear()
    try:  # the FX table is cached per (path, base, age, currencies); a settings reset must reload it
        from p2p.common.fx import clear_caches
        clear_caches()
    except ImportError:  # pragma: no cover
        pass
