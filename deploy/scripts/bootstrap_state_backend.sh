#!/usr/bin/env bash
# One-time creation of the Terraform remote-state backend: a PRIVATE, VERSIONED bucket encrypted with a customer-managed key (CMEK), uniform bucket-level
# access, public access prevention, soft-delete, and IAM limited to one deployer group. State locking is native to the gcs backend.
# Run by a platform administrator, not by CI. Nothing here handles a secret. See docs/OPERATIONS.md ("Terraform state").
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${DEPLOYER_GROUP:?set DEPLOYER_GROUP, e.g. group:p2p-deployers@example.com (can read/write state)}"
REGION="${REGION:-us-central1}"
BUCKET="${BUCKET:-${PROJECT_ID}-p2p-tfstate}"
KEYRING="${KEYRING:-p2p-tfstate}"
KEY="${KEY:-state}"
READERS_GROUP="${READERS_GROUP:-}"   # optional: group:... with read-only access to state (auditors); empty = nobody else
DRY_RUN="${DRY_RUN:-0}"

case "$DEPLOYER_GROUP" in group:*|serviceAccount:*) ;; *) echo "DEPLOYER_GROUP must start with group: or serviceAccount: (never allUsers / allAuthenticatedUsers / user:)" >&2; exit 2;; esac
run() { if [ "$DRY_RUN" = 1 ]; then printf '+ %s\n' "$*"; else "$@"; fi; }

gcloud config set project "$PROJECT_ID" >/dev/null 2>&1 || true
run gcloud services enable cloudkms.googleapis.com storage.googleapis.com --project "$PROJECT_ID"

# 1. customer-managed key, rotated every 90 days (the gcs backend references the KEY, not a version, so rotation never strands old state)
run gcloud kms keyrings create "$KEYRING" --location "$REGION" --project "$PROJECT_ID" || true
run gcloud kms keys create "$KEY" --keyring "$KEYRING" --location "$REGION" --purpose encryption \
  --rotation-period 90d --next-rotation-time "$(date -u -d '+90 days' +%Y-%m-%dT%H:%M:%SZ)" --project "$PROJECT_ID" || true
KMS_KEY="projects/${PROJECT_ID}/locations/${REGION}/keyRings/${KEYRING}/cryptoKeys/${KEY}"

# 2. the Cloud Storage service agent may use the key (and nobody else, except the deployer group below)
PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)' 2>/dev/null || echo 000000000000)"
run gcloud kms keys add-iam-policy-binding "$KEY" --keyring "$KEYRING" --location "$REGION" --project "$PROJECT_ID" \
  --member "serviceAccount:service-${PROJECT_NUMBER}@gs-project-accounts.iam.gserviceaccount.com" --role roles/cloudkms.cryptoKeyEncrypterDecrypter

# 3. the bucket: private, versioned, CMEK default, no ACLs, no public access, deleted objects recoverable
run gcloud storage buckets create "gs://${BUCKET}" --project "$PROJECT_ID" --location "$REGION" \
  --uniform-bucket-level-access --public-access-prevention --default-encryption-key "$KMS_KEY" --soft-delete-duration=30d
run gcloud storage buckets update "gs://${BUCKET}" --versioning --lifecycle-file=/dev/stdin <<'JSON'
{"rule":[{"action":{"type":"Delete"},"condition":{"isLive":false,"numNewerVersions":50}}]}
JSON

# 4. who can read or change state: the deployer group (and optional read-only auditors). No project-wide roles are relied upon.
run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member "$DEPLOYER_GROUP" --role roles/storage.objectAdmin
run gcloud kms keys add-iam-policy-binding "$KEY" --keyring "$KEYRING" --location "$REGION" --project "$PROJECT_ID" --member "$DEPLOYER_GROUP" --role roles/cloudkms.cryptoKeyEncrypterDecrypter
if [ -n "$READERS_GROUP" ]; then
  run gcloud storage buckets add-iam-policy-binding "gs://${BUCKET}" --member "$READERS_GROUP" --role roles/storage.objectViewer
  run gcloud kms keys add-iam-policy-binding "$KEY" --keyring "$KEYRING" --location "$REGION" --project "$PROJECT_ID" --member "$READERS_GROUP" --role roles/cloudkms.cryptoKeyDecrypter
fi

cat <<EOT

State backend ready. Put this in deploy/terraform/backend.hcl (git-ignored) and run: terraform init -backend-config=backend.hcl
bucket             = "${BUCKET}"
prefix             = "p2p/<environment>"
kms_encryption_key = "${KMS_KEY}"
EOT
