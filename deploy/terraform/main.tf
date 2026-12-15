# Google Cloud reference deployment. NOT applied or `terraform validate`d in this repository's CI (no GCP project / terraform binary
# was available when it was written) — review the plan before applying. Cost-conscious defaults: scale-to-zero except the gateway and
# scoring service (min 1 for latency), smallest Cloud SQL tier, Gemini Flash-class model, lexical RAG (no embedding spend).
terraform {
  required_version = ">= 1.6"
  required_providers {
    google = { source = "hashicorp/google", version = "~> 6.0" }
  }
  # State holds the identity and configuration of the whole deployment and must never sit on a laptop or in a CI cache. The backend is deliberately PARTIAL:
  # `terraform init` fails until it is given the bucket, prefix and CMEK key (`-backend-config=backend.hcl`, see backend.hcl.example), so a clean checkout cannot
  # plan against local state by accident. The bucket is created by deploy/scripts/bootstrap_state_backend.sh (versioned, CMEK, no public access, locking is native to gcs).
  backend "gcs" {}
}

variable "project_id" { type = string }
variable "region" {
  type    = string
  default = "us-central1"
}
variable "image_tag" {
  type    = string
  default = "latest"
}
variable "gemini_model" {
  type    = string
  default = "gemini-3.5-flash"
}
variable "audit_retention_days" {
  type    = number
  default = 2555 # ~7 years (SOX)
}
variable "lock_audit_retention" {
  type        = bool
  default     = false # only for environment=dev: a locked retention policy is irreversible, so it is never set in a throwaway project
  description = "Lock the audit bucket's retention policy (irreversible). Mandatory for staging and prod: the plan fails without it, because an unlocked policy can be removed and the ledger would not be WORM."
}
variable "state_dsn_provisioned" {
  type        = bool
  default     = false
  description = "Two-phase first deployment. Phase 1 (false) creates the database, the secret container and IAM; then deploy/scripts run `python -m p2p.ops.rotate_db_credentials provision` to create the database users and the first secret version OUT OF BAND (no password ever enters Terraform); phase 2 (true) deploys the services that read that secret."
}
variable "secret_provisioners" {
  type        = list(string)
  default     = []
  description = "IAM members (group:..., user:...) allowed to add and disable versions of the database secret (they run the provisioning/rotation tool). They cannot read it unless also granted accessor."
}
variable "environment" {
  type        = string
  default     = "prod" # safe by default: anything that is not explicitly "dev" is held to the production audit controls
  description = "dev | staging | prod. staging and prod require a locked WORM audit bucket with at least min_audit_retention_days of retention."
  validation {
    condition     = contains(["dev", "staging", "prod"], var.environment)
    error_message = "environment must be one of dev, staging, prod."
  }
}
variable "erp_service_account" {
  type        = string
  default     = ""
  description = "Service account email of the ERP / payment run that calls the gateway (identity 'erp'). Required outside dev."
}
variable "ops_service_account" {
  type        = string
  default     = ""
  description = "Optional service account for operations tooling (identity 'ops': reconciliation, benchmark). Never granted ledger write access."
}
variable "iap_audience" {
  type        = string
  default     = ""
  description = "IAP audience (/projects/<number>/global/backendServices/<id>) of the load balancer fronting the case console. Required outside dev."
}
variable "operator_roles_json" {
  type        = string
  default     = "{}"
  description = "JSON map of operator email -> roles (analyst, investigator, approver, auditor, administrator, risk_owner). Operators without a mapping can sign in but do nothing."
}
variable "min_audit_retention_days" {
  type    = number
  default = 2555 # ~7 years (SOX 802)
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "apis" {
  for_each = toset(["run", "artifactregistry", "aiplatform", "secretmanager", "sqladmin", "bigquery", "storage", "cloudbuild", "pubsub"])
  service  = "${each.key}.googleapis.com"
}

resource "google_artifact_registry_repository" "p2p" {
  repository_id = "p2p"
  format        = "DOCKER"
  location      = var.region
  depends_on    = [google_project_service.apis]
}

locals {
  image = "${var.region}-docker.pkg.dev/${var.project_id}/p2p/app:${var.image_tag}"
  # name → { port, min instances, needs Vertex AI, extra env }
  services = {
    "gateway"       = { port = 8100, min = 1, vertex = false, public = true }
    "scoring"       = { port = 8101, min = 1, vertex = false, public = false }
    "case"          = { port = 8102, min = 0, vertex = false, public = true }
    "audit"         = { port = 8103, min = 1, vertex = false, public = false } # single writer ⇒ max 1 instance
    "mcp-erp"       = { port = 8201, min = 0, vertex = false, public = false }
    "mcp-graph"     = { port = 8202, min = 0, vertex = false, public = false }
    "mcp-knowledge" = { port = 8203, min = 0, vertex = false, public = false }
    "graph-analyst" = { port = 8301, min = 0, vertex = true, public = false }
    "doc-auditor"   = { port = 8302, min = 0, vertex = true, public = false }
    "investigator"  = { port = 8300, min = 0, vertex = true, public = false }
  }
  service_accounts = merge(
    { for k, v in google_service_account.svc : k => v.email },
    var.erp_service_account != "" ? { erp = var.erp_service_account } : {},
    var.ops_service_account != "" ? { ops = var.ops_service_account } : {},
  )
  # callee -> callers allowed to invoke it. Mirrors POLICY in src/p2p/common/identity.py (the app enforces the finer per-route rules);
  # a service that is not listed cannot even reach the callee: Cloud Run answers 403 before any code runs.
  callers = {
    "gateway"       = concat(var.erp_service_account != "" ? ["erp"] : [], var.ops_service_account != "" ? ["ops"] : [])
    "scoring"       = concat(["gateway"], var.ops_service_account != "" ? ["ops"] : [])
    "case"          = concat(["gateway"], var.ops_service_account != "" ? ["ops"] : [])
    "audit"         = ["gateway", "case"] # the only two services that write the ledger
    "mcp-erp"       = ["investigator", "doc-auditor"]
    "mcp-graph"     = ["investigator", "graph-analyst"]
    "mcp-knowledge" = ["investigator", "doc-auditor"]
    "investigator"  = ["gateway"]
    "graph-analyst" = ["investigator"]
    "doc-auditor"   = ["investigator"]
  }
  invoker_pairs = var.state_dsn_provisioned ? merge([for callee, who in local.callers : { for caller in who : "${caller}->${callee}" => { callee = callee, caller = caller } }]...) : {}
  urls          = { for k, v in local.services : k => "https://${k}-${data.google_project.this.number}.${var.region}.run.app" }
  # Until the database secret has a version (out-of-band step) the services cannot start, so they are not created yet.
  deployed_services = var.state_dsn_provisioned ? local.services : {}
}

data "google_project" "this" { project_id = var.project_id }

# ── secrets / identities ────────────────────────────────────────────────────────
resource "google_service_account" "svc" {
  for_each     = local.services
  account_id   = "p2p-${each.key}"
  display_name = "p2p ${each.key}"
}
resource "google_project_iam_member" "vertex" {
  for_each = { for k, v in local.services : k => v if v.vertex }
  project  = var.project_id
  role     = "roles/aiplatform.user" # Gemini on Vertex AI
  member   = "serviceAccount:${google_service_account.svc[each.key].email}"
}

# ── storage: WORM audit bucket, model/data bucket, BigQuery mirror, Cloud SQL ─────────────────
resource "google_storage_bucket" "audit" {
  name                        = "${var.project_id}-p2p-audit-worm"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  # Never label an erasable bucket as immutable: this label is "locked" only when the retention policy is actually locked.
  labels = { retention = var.lock_audit_retention ? "worm-locked" : "unlocked-not-worm" }
  versioning { enabled = true }
  retention_policy {
    retention_period = var.audit_retention_days * 86400
    is_locked        = var.lock_audit_retention
  }
  lifecycle {
    # The forensic ledger is only WORM if the retention policy is locked. Fail the plan instead of deploying an erasable "immutable" ledger.
    precondition {
      condition     = var.environment == "dev" || var.lock_audit_retention
      error_message = "environment=${var.environment} requires lock_audit_retention=true: an unlocked retention policy can be removed, so the audit ledger would not be WORM."
    }
    precondition {
      condition     = var.environment == "dev" || var.audit_retention_days >= var.min_audit_retention_days
      error_message = "environment=${var.environment} requires audit_retention_days >= min_audit_retention_days (${var.min_audit_retention_days})."
    }
  }
}
# Independent of the variables above: after every apply and on every later plan, read the bucket back and fail if it is not locked or retains too little
# (catches a bucket that was imported, changed out of band, or deployed before the controls existed).
data "google_storage_bucket" "audit_actual" {
  name       = google_storage_bucket.audit.name
  depends_on = [google_storage_bucket.audit]
}
check "audit_bucket_is_worm" {
  assert {
    condition     = var.environment == "dev" || (length(data.google_storage_bucket.audit_actual.retention_policy) > 0 && try(data.google_storage_bucket.audit_actual.retention_policy[0].is_locked, false) && try(data.google_storage_bucket.audit_actual.retention_policy[0].retention_period, 0) >= var.min_audit_retention_days * 86400)
    error_message = "The audit bucket's retention policy is not locked or is shorter than ${var.min_audit_retention_days} days: the ledger is NOT write-once. Do not treat this deployment as production."
  }
}
resource "google_storage_bucket_iam_member" "audit_writer" {
  bucket = google_storage_bucket.audit.name
  role   = "roles/storage.objectCreator" # create-only: the audit service cannot overwrite or delete
  member = "serviceAccount:${google_service_account.svc["audit"].email}"
}
resource "google_storage_bucket" "data" { # warehouse snapshot, model bundle, RAG index (read-only mounts)
  name                        = "${var.project_id}-p2p-data"
  location                    = var.region
  uniform_bucket_level_access = true
}
resource "google_storage_bucket_iam_member" "data_reader" {
  for_each = toset(["scoring", "mcp-erp", "mcp-graph", "mcp-knowledge"])
  bucket   = google_storage_bucket.data.name
  role     = "roles/storage.objectViewer"
  member   = "serviceAccount:${google_service_account.svc[each.key].email}"
}
resource "google_bigquery_dataset" "audit" {
  dataset_id = "p2p_audit"
  location   = var.region
}
resource "google_bigquery_table" "ledger" {
  dataset_id          = google_bigquery_dataset.audit.dataset_id
  table_id            = "ledger"
  deletion_protection = true
  time_partitioning { type = "DAY" }
  schema = jsonencode([
    { name = "index", type = "INTEGER", mode = "REQUIRED" }, { name = "timestamp", type = "TIMESTAMP", mode = "REQUIRED" },
    { name = "event_type", type = "STRING" }, { name = "record_id", type = "STRING" }, { name = "actor", type = "STRING" },
    { name = "payload", type = "STRING" }, { name = "previous_hash", type = "STRING" }, { name = "hash", type = "STRING" },
  ])
}
resource "google_bigquery_table_iam_member" "audit_bq" {
  dataset_id = google_bigquery_dataset.audit.dataset_id
  table_id   = google_bigquery_table.ledger.table_id
  role       = "roles/bigquery.dataEditor"
  member     = "serviceAccount:${google_service_account.svc["audit"].email}"
}

resource "google_sql_database_instance" "state" { # case + decision stores
  name                = "p2p-state"
  database_version    = "POSTGRES_16"
  region              = var.region
  deletion_protection = true
  settings {
    tier = "db-f1-micro"
    backup_configuration { enabled = true }
  }
  depends_on = [google_project_service.apis]
}
resource "google_sql_database" "p2p" {
  name     = "p2p"
  instance = google_sql_database_instance.state.name
}
resource "google_project_iam_member" "sql_client" {
  for_each = toset(["case", "gateway", "scoring"]) # scoring keeps the model-governance state (observations, drift verdicts, model registry) in the case database
  project  = var.project_id
  role     = "roles/cloudsql.client"
  member   = "serviceAccount:${google_service_account.svc[each.key].email}"
}
# The database login users and their passwords are NOT Terraform resources: a password written by Terraform (random_password, google_sql_user.password,
# google_secret_manager_secret_version.secret_data) is stored in plaintext in state and in saved plans. Terraform owns only the instance, the database, the secret
# CONTAINER (metadata) and IAM; `python -m p2p.ops.rotate_db_credentials provision|rotate` creates the users and writes the secret versions (docs/OPERATIONS.md).
resource "google_secret_manager_secret" "state_dsn" { # full SQLAlchemy DSN, injected as CASE_DB_URL / DECISION_DB_URL; versions are added out of band
  secret_id = "p2p-state-dsn"
  replication {
    auto {}
  }
  labels = { rotation = "dual-user", managed-versions = "out-of-band" }
}
resource "google_secret_manager_secret_iam_member" "dsn_provisioner" {
  for_each  = toset(var.secret_provisioners)
  secret_id = google_secret_manager_secret.state_dsn.id
  role      = "roles/secretmanager.secretVersionManager" # add / disable / destroy versions; not read them
  member    = each.value
}
resource "google_secret_manager_secret_iam_member" "dsn_access" {
  for_each  = toset(["case", "gateway", "scoring"])
  secret_id = google_secret_manager_secret.state_dsn.id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.svc[each.key].email}"
}

# ── Cloud Run services ──────────────────────────────────────────────────────────────────────────────
resource "google_cloud_run_v2_service" "svc" {
  for_each = local.deployed_services
  name     = each.key
  location = var.region
  # Only the gateway (ERP) and the console (operators, via IAP) sit behind a load balancer; everything else is reachable from inside the VPC only.
  ingress = each.value.public ? "INGRESS_TRAFFIC_INTERNAL_LOAD_BALANCER" : "INGRESS_TRAFFIC_INTERNAL_ONLY"
  lifecycle {
    precondition {
      condition     = var.environment == "dev" || (var.iap_audience != "" && var.erp_service_account != "")
      error_message = "environment=${var.environment} requires iap_audience (operator login) and erp_service_account (the payment run's identity)."
    }
  }
  template {
    service_account = google_service_account.svc[each.key].email
    scaling {
      min_instance_count = each.value.min
      max_instance_count = each.key == "audit" ? 1 : 10
    }
    containers {
      image = local.image
      args  = [each.key]
      ports { container_port = each.value.port }
      # gateway and case run background workers (investigation queue, audit outbox) and scoring runs the drift schedule: CPU must stay allocated between requests,
      # otherwise Cloud Run throttles them to ~0 once a response has been sent and queued work only advances when the next request happens to arrive.
      resources {
        limits   = { cpu = "1", memory = each.value.vertex ? "1Gi" : "512Mi" }
        cpu_idle = !contains(["gateway", "case", "scoring"], each.key)
      }
      env {
        name  = "PORT"
        value = tostring(each.value.port)
      }
      env {
        name  = "GOOGLE_CLOUD_PROJECT"
        value = var.project_id
      }
      env {
        name  = "GOOGLE_CLOUD_LOCATION"
        value = var.region
      }
      env {
        name  = "LLM_PROVIDER"
        value = "vertex"
      }
      env {
        name  = "GEMINI_MODEL"
        value = var.gemini_model
      }
      env {
        name  = "ENV"
        value = var.environment
      }
      env {
        name  = "AUDIT_SINK"
        value = "gcs"
      }
      env {
        name  = "AUDIT_GCS_BUCKET"
        value = google_storage_bucket.audit.name
      }
      env {
        name  = "AUDIT_BQ_TABLE"
        value = "${var.project_id}.${google_bigquery_dataset.audit.dataset_id}.${google_bigquery_table.ledger.table_id}"
      }
      env {
        name  = "DATA_DIR"
        value = "/data"
      }
      dynamic "env" {
        for_each = contains(["case", "gateway", "scoring"], each.key) ? ["CASE_DB_URL", "DECISION_DB_URL"] : []
        content {
          name = env.value
          value_source {
            secret_key_ref {
              secret  = google_secret_manager_secret.state_dsn.secret_id
              version = "latest"
            }
          }
        }
      }
      dynamic "env" {
        for_each = {
          SCORING_URL       = local.urls["scoring"], CASE_URL = local.urls["case"], AUDIT_URL = local.urls["audit"],
          MCP_ERP_URL       = "${local.urls["mcp-erp"]}/mcp", MCP_GRAPH_URL = "${local.urls["mcp-graph"]}/mcp", MCP_KNOWLEDGE_URL = "${local.urls["mcp-knowledge"]}/mcp",
          GRAPH_ANALYST_URL = local.urls["graph-analyst"], DOC_AUDITOR_URL = local.urls["doc-auditor"], INVESTIGATOR_URL = local.urls["investigator"],
        }
        content {
          name  = env.key
          value = env.value
        }
      }
      # Identity: no shared secret exists. Each service authenticates with a Google ID token minted for its own service account
      # (audience = the callee's URL, enforced by Cloud Run IAM and again by the app) and the app applies a per-route caller allow-list.
      env {
        name  = "AUTH_MODE"
        value = "oidc"
      }
      env {
        name  = "SERVICE_NAME"
        value = each.key
      }
      env {
        name  = "SERVICE_ACCOUNTS_JSON"
        value = jsonencode(local.service_accounts)
      }
      env {
        name  = "OPERATOR_AUTH"
        value = "iap"
      }
      env {
        name  = "IAP_AUDIENCE"
        value = var.iap_audience
      }
      env {
        name  = "OPERATOR_ROLES_JSON"
        value = var.operator_roles_json
      }
      dynamic "volume_mounts" {
        for_each = contains(["case", "gateway", "scoring"], each.key) ? [1] : []
        content {
          name       = "cloudsql"
          mount_path = "/cloudsql"
        }
      }
      dynamic "volume_mounts" {
        for_each = contains(["scoring", "mcp-erp", "mcp-graph", "mcp-knowledge"], each.key) ? [1] : []
        content {
          name       = "data"
          mount_path = "/data"
        }
      }
    }
    dynamic "volumes" {
      for_each = contains(["case", "gateway", "scoring"], each.key) ? [1] : []
      content {
        name = "cloudsql"
        cloud_sql_instance { instances = [google_sql_database_instance.state.connection_name] }
      }
    }
    dynamic "volumes" {
      for_each = contains(["scoring", "mcp-erp", "mcp-graph", "mcp-knowledge"], each.key) ? [1] : []
      content {
        name = "data"
        gcs {
          bucket    = google_storage_bucket.data.name
          read_only = true
        }
      }
    }
  }
}

# Per-caller invocation: a service account may call only the services listed for it in local.callers. No public principal is bound
# anywhere (neither anonymous nor any-signed-in-user); the console is reachable only through IAP (see the IAP service agent binding below).
resource "google_cloud_run_v2_service_iam_member" "invoker" {
  for_each = local.invoker_pairs
  name     = google_cloud_run_v2_service.svc[each.value.callee].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${local.service_accounts[each.value.caller]}"
}
resource "google_cloud_run_v2_service_iam_member" "iap_console" {
  for_each = var.state_dsn_provisioned ? toset(["case"]) : toset([])
  name     = google_cloud_run_v2_service.svc[each.key].name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-iap.iam.gserviceaccount.com"
}

output "gateway_url" { value = try(google_cloud_run_v2_service.svc["gateway"].uri, null) }
output "console_url" { value = try(google_cloud_run_v2_service.svc["case"].uri, null) }
output "audit_bucket_retention" { value = google_storage_bucket.audit.labels["retention"] }

# ── model drift monitoring ──────────────────────────────────────────────────────
# The scoring service runs its own lease-guarded schedule (DRIFT_INTERVAL_SEC), so monitoring does not depend on anything below. These two resources add an external
# trigger (a second, independent clock) and a page when the monitor reports drift. Alerts are structured log entries (message "drift_alert") carrying the model
# version, features with PSI, sample size and time window.
resource "google_cloud_scheduler_job" "drift_evaluate" {
  count       = var.ops_service_account != "" ? 1 : 0
  name        = "p2p-drift-evaluate"
  region      = var.region
  schedule    = var.drift_schedule
  time_zone   = "Etc/UTC"
  description = "Runs the model drift evaluation on the scoring service (idempotent: it only appends an evaluation)."
  http_target {
    http_method = "POST"
    uri         = "${local.urls["scoring"]}/v1/drift/evaluate"
    oidc_token {
      service_account_email = var.ops_service_account
      audience              = local.urls["scoring"]
    }
  }
}
variable "drift_schedule" {
  type        = string
  default     = "17 3 * * *"
  description = "Cron (UTC) for the external drift-evaluation trigger."
}
variable "alert_notification_channels" {
  type        = list(string)
  default     = []
  description = "Cloud Monitoring notification channel ids that receive drift alerts."
}
resource "google_logging_metric" "drift_alert" {
  name        = "p2p_drift_alert"
  description = "Drift alerts raised by the scoring service's drift monitor"
  filter      = "resource.type=\"cloud_run_revision\" AND jsonPayload.message=\"drift_alert\""
  metric_descriptor {
    metric_kind = "DELTA"
    value_type  = "INT64"
    labels {
      key        = "severity"
      value_type = "STRING"
    }
  }
  label_extractors = { "severity" = "EXTRACT(jsonPayload.severity)" }
}
resource "google_monitoring_alert_policy" "drift" {
  display_name          = "p2p model drift"
  combiner              = "OR"
  notification_channels = var.alert_notification_channels
  conditions {
    display_name = "drift alert raised"
    condition_threshold {
      filter          = "metric.type=\"logging.googleapis.com/user/${google_logging_metric.drift_alert.name}\" AND resource.type=\"cloud_run_revision\""
      comparison      = "COMPARISON_GT"
      threshold_value = 0
      duration        = "0s"
      aggregations {
        alignment_period   = "300s"
        per_series_aligner = "ALIGN_SUM"
      }
    }
  }
}
