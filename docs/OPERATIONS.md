# Operations: Terraform state, credentials, rotation, audit retention

> **Verification status.** The rotation and provisioning code (`src/p2p/ops/rotate_db_credentials.py`) is tested against a real PostgreSQL with SCRAM
> password authentication enforced (`tests/unit/test_credential_rotation.py`). The static guard (`deploy/scripts/tf_guard.py`) is tested on the committed
> configuration and on mutated copies. **Not run:** `terraform init/validate/plan/apply`, the state-bucket bootstrap, Secret Manager, Cloud Run rollouts and
> Cloud SQL (no GCP project, no terraform binary here). Treat the HCL and the `gcloud` calls as reviewed-but-unexecuted; run the checklist at the end first.

## 1. What Terraform holds, and what it must never hold

| Terraform manages | Created out of band (never in state, plan or logs) |
|---|---|
| Cloud SQL instance and database, Secret Manager **container** `p2p-state-dsn`, IAM on it, labels | Database login users `p2p_a` / `p2p_b`, their passwords |
| Service accounts, `run.invoker` bindings, Cloud Run services (read the secret by reference: `latest`) | Secret **versions** (the DSN) |
| The audit bucket and its retention policy | Anything an operator types |

There is no shared service token: services authenticate with Google-signed OIDC identities (`AUTH_MODE=oidc`) and `SERVICE_TOKEN` is refused outside dev. So
the only long-lived credential is the database DSN, and the Google-managed signing keys need nothing from us. Removed from the configuration:
`random_password`, `google_sql_user`, `google_secret_manager_secret_version`. `deploy/scripts/tf_guard.py config` fails the build if any of them (or any
`password` / `secret_data` attribute, or a `random`/`tls` provider) comes back.

## 2. Terraform state

**Backend.** A partial `backend "gcs" {}`: `terraform init` fails until given `-backend-config=backend.hcl` (see `deploy/terraform/backend.hcl.example`), so a
clean checkout cannot plan against local state. The bucket is private (public-access prevention, uniform access), **versioned**, encrypted with a
**customer-managed key** (`kms_encryption_key`, the key not a version, so rotation never strands old state), soft-delete 30 days. **Locking** is native to the
gcs backend (a lock object per prefix; use one prefix per environment). Create all of this once with `deploy/scripts/bootstrap_state_backend.sh`
(`PROJECT_ID`, `DEPLOYER_GROUP` required; `DRY_RUN=1` prints the commands).

**Who can read state.** State does not contain our credentials, but it does describe the whole deployment, so it is restricted anyway: only `DEPLOYER_GROUP`
(`objectAdmin` + key `encrypterDecrypter`) and, optionally, `READERS_GROUP` (`objectViewer` + `decrypter`). No project-wide role is relied on; the bucket never
gets `allUsers`/`allAuthenticatedUsers` (the script refuses non-group principals). CI uses a workload-identity service account that is a member of the
deployer group; there are no downloaded keys. Reads and writes are in Cloud Audit Logs (enable Data Access logs for Cloud Storage and Cloud KMS).

**Recovery.** Every state write is a new object version: list with `gcloud storage ls -a gs://BUCKET/PREFIX/default.tfstate`, restore by copying the wanted
generation over the live object (`gcloud storage cp gs://BUCKET/PREFIX/default.tfstate#GENERATION gs://BUCKET/PREFIX/default.tfstate`) while holding the lock
(do not run terraform concurrently). A stuck lock after a crashed run is released with `terraform force-unlock ID` by a member of the deployer group after
confirming nobody is applying. If the KMS key version is disabled or destroyed, state encrypted with it is unreadable: **never destroy key versions** (the key has
a 90-day automatic rotation; old versions must stay enabled for decrypt). Keep the key in a project whose deletion needs a second administrator.

## 3. First deployment (two phases)

1. `terraform apply` with `state_dsn_provisioned=false`: database, secret container, IAM. No services are deployed.
2. An operator with Cloud SQL admin rights (`pip install ".[gcp]"`, which provides the PostgreSQL driver) runs the Cloud SQL Auth Proxy with IAM authentication (no stored admin password) and:
   `python -m p2p.ops.rotate_db_credentials provision --instance-connection-name PROJECT:REGION:INSTANCE --admin-user you@example.com`
   This creates `p2p_owner` (NOLOGIN group that owns all objects), `p2p_a` and `p2p_b`, sets a random password on `p2p_a` (sent as a SCRAM verifier, so the
   database log never holds the plaintext), proves it can connect and act as `p2p_owner`, and only then adds the first secret version over stdin. The
   password is never printed, never in argv, never in an environment variable.
3. `terraform apply` with `state_dsn_provisioned=true`: services deploy and read `p2p-state-dsn`.

The operator account needs `secretmanager.secretVersionManager` on the one secret (Terraform grants it to `secret_provisioners`), not project owner.

## 4. Rotation (service DB credential): no downtime, no loss of audit integrity

Two interchangeable login users, one live at a time, so there is always a working credential and the overlap is explicit:

```
python -m p2p.ops.rotate_db_credentials rotate --instance-connection-name PROJECT:REGION:INSTANCE --admin-user you@example.com \
       --services gateway,case,scoring --region REGION --drain-seconds 300
```

1. a new random password is set on the standby user and login enabled (the live user is untouched);
2. the new credential is **verified before it is published** (connects, acts as `p2p_owner`); on failure the standby is disabled again and nothing else changed;
3. a new secret version is added; 4. services are rolled (new revisions read `latest`; old revisions keep serving on the old credential: this is the overlap);
5. after the drain time the old secret version is disabled, the old user is set `NOLOGIN` with its password nulled, and its sessions are terminated (**revocation**).
If the rollout fails, the new version is disabled and the live credential was never touched.

Audit integrity: the outbox (`audit_outbox`) is written in the same transaction as each decision by whichever revision is serving; both users are members of
`p2p_owner`, so every row is owned and readable the same way, the hash-chained ledger never sees the credential, and nothing is rewritten. The test runs two
writer pools through a rotation and asserts zero failed writes, identical bytes for every pre-rotation row, and exactly-once presence of every row written
during it. **Cadence:** every 90 days and on any suspected exposure (a scheduled Cloud Run job running the same command with a dedicated service account is the
recommended automation; it needs `cloudsql.admin`-equivalent rights only through IAM database authentication, never a stored password).

**Revocation checklist after suspected leak:** run `rotate --drain-seconds 0` (immediate), then check Cloud Audit Logs for `AccessSecretVersion` on
`p2p-state-dsn` by unexpected principals, and review `pg_stat_activity` for sessions that are not `p2p_a/p2p_b` from the Cloud Run connector.

**Service token.** There is nothing to rotate: no shared token exists. Rotating Google-signed OIDC identities is automatic. If a deployment still sets
`AUTH_MODE=jwt` with a static key, rotate it with the identity provider's overlapping-key mechanism (publish the new key in the JWKS before issuing tokens with it).

## 5. DB credential recovery (break-glass)

If both the secret and the live user are lost or compromised: an administrator authenticates as themselves (IAM, via the proxy) and runs
`provision --force`. It creates a new password on the other user, verifies it, publishes it, **disables every previous secret version, and revokes the old user**.
Each use is in Cloud Audit Logs (Cloud SQL, Secret Manager). Alternatively `gcloud sql users set-password` for the postgres admin through the console is the
last resort; record it as an incident.

## 6. Audit retention (WORM)

- `environment` is `prod` by default. For `staging`/`prod` the plan **fails** unless `lock_audit_retention=true` and `audit_retention_days >= min_audit_retention_days`
  (2555 days), and `min_audit_retention_days` may not be lowered. Both are `precondition`s on the bucket (plan time).
- After apply, `check "audit_bucket_is_worm"` reads the **real** bucket back and warns loudly if its policy is not locked or is shorter than required, so a
  hand-edited bucket is noticed. The bucket label is `retention=worm-locked` only when locking was requested, otherwise `unlocked-not-worm`: an unlocked
  bucket is never labelled WORM.
- **Locking is irreversible**: the retention period can never be shortened and the bucket cannot be deleted until every object ages out. Never lock in a throwaway
  project. Confirm `audit_retention_days` with Compliance, plan the apply, review, then apply.
- Before merging a change to prod variables, run `python deploy/scripts/tf_guard.py vars prod.tfvars` (CI does).

## 7. CI scanning of state, plans and logs

`python deploy/scripts/tf_guard.py scan FILE...` flags DSNs with passwords, private keys, service-account keys, API keys, OAuth/GitHub tokens, JWTs, AWS keys
and secret-named attributes holding values in a state file, `terraform show -json plan`, or a log. It prints the location, never the secret. Run it on the
saved plan, the state pulled with `terraform state pull`, and the job log before uploading any artifact; fail the build on exit 1. (Pattern scanning
reduces the risk; it cannot prove absence. The structural guarantee is that the configuration cannot create a secret value: `tf_guard config`.)

## 8. Before first production apply (not yet done here)

- [ ] `terraform fmt -check`, `init -backend=false`, `validate` pass
- [ ] `bootstrap_state_backend.sh` run in the real project; `terraform init -backend-config=backend.hcl` succeeds and creates a lock
- [ ] `terraform plan` shows no `random_*`, `google_sql_user` or secret version; `tf_guard scan` on the plan JSON and state is clean
- [ ] `provision`, then `rotate` exercised in staging with a live request loop, then the old user confirmed unable to log in
- [ ] audit bucket locked in staging (separate project) first; `check` passes
