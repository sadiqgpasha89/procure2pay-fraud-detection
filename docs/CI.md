# Continuous integration

> **Status.** The workflow files, the gate scripts and every command they call were checked locally (YAML parses, the gate scripts and the benchmark ran, `pip-audit`,
> `detect-secrets` and Ruff pass, the structure is covered by `tests/unit/test_ci_workflows.py`). **The workflows have not run on GitHub yet**: runner images, the apt packages,
> the Docker build, `terraform fmt/init/validate`, action versions and the Environments below are unverified until the first run. Expect to fix small things then.

## What runs (`.github/workflows/ci.yml`: pull requests, pushes to `main`, manual)

| Job | What it proves | Fails when |
|---|---|---|
| `lint-and-unit` | clean Python 3.12 install (`pip install -e ".[dev,ollama]"`), Ruff, `tests/unit` on real PostgreSQL and Chrome | any lint error, failure, error, **any unexpected skip**, or fewer than 280 tests collected |
| `e2e` | `tests/e2e`: the 10-process stack with a shared token, with per-service JWT identities, and 3 replicas on PostgreSQL (11 tests) | any failure, **any skip**, fewer than 11 tests |
| `benchmark` | seeded bootstrap (data, models, RAG), stack up with service auth on, the benchmark, then `ci_gate.py bench` | recall < 0.85, FPR > 0.02, a prompt injection not flagged or auto-approved, any investigation failure, evidence mismatch or incomplete dossier, invalid ledger |
| `docker` | `docker compose config`, image build, import smoke test as non-root | compose invalid, build fails, imports fail |
| `terraform` | `fmt -check`, `init -backend=false`, `validate`, then `tf_guard` (no secret-valued resources, prod controls, backend example) and a negative control proving an unlocked prod is rejected | any of them |
| `security` | `pip-audit` on the resolved dependency set; `detect-secrets` on tracked files against a reviewed baseline | a known vulnerability, a new unreviewed secret |
| `ci-success` | one aggregate check that needs all of the above; a skipped or cancelled job counts as failure | any needed job is not `success` |

Counts (passed, failed, skipped) are printed in each job's summary. Test reports (JUnit), the benchmark report (`EVAL_REPORT.md/json`), the model card and the service logs are uploaded as artifacts
after `tf_guard scan` has checked them for credentials. Skips are failures unless named: the single allowed one is `test_terraform_validates_when_available`, which only skips when no terraform
binary is installed (the `terraform` job runs fmt + validate for real).

The benchmark's numbers are deterministic (seeded data and sampling, offline reference model). Latency is printed, not gated, because shared runners are noisy.

## Live checks (`.github/workflows/integration.yml`: manual only)

Never triggered by a pull request or push. Start it by hand and type `RUN`; each job then waits for a reviewer on its **Environment**:

- `gcp-plan` (Environment `gcp-integration`): authenticates by workload identity federation (no stored key), runs `terraform plan` against the real remote backend with a read-only service account,
  validates backend and variables with `tf_guard`, and scans the plan, the pulled state and the log for secrets. Nothing from the plan or state is uploaded; only pass/fail is reported.
  Repository variables: `GCP_WORKLOAD_IDENTITY_PROVIDER`, `GCP_PLAN_SERVICE_ACCOUNT`, `GCP_PROJECT_ID`, `TF_STATE_BUCKET`, `TF_STATE_PREFIX`, `TF_STATE_KMS_KEY`, `TF_ENVIRONMENT`, `TF_LOCK_AUDIT_RETENTION`.
- `ollama` (Environment `ollama-integration`): benchmarks with a real local model through an Ollama service container (variable `OLLAMA_CI_MODEL`). A CPU runner is slow; this reports numbers and gates nothing.

## Branch protection (Settings > Branches > Add rule for `main`)

1. Require a pull request before merging; require at least 1 approval; dismiss stale approvals on new commits.
2. **Require status checks to pass before merging** and select **`ci-success`** (the aggregate; it fails if any job fails, is skipped or is cancelled). If you prefer individual checks, select all of:
   `lint + unit tests`, `end-to-end (10 processes, auth on)`, `bootstrap + benchmark gate`, `docker build + compose validate`, `terraform fmt + init + validate + guards`, `dependency + secret scanning`.
3. Require branches to be up to date before merging; require conversation resolution; block force pushes and deletions; apply to administrators.
4. Environments: create `gcp-integration` and `ollama-integration` with **Required reviewers** and restrict deployment branches to `main`.
5. Settings > Actions > General: default workflow permissions **Read repository contents**; allow only actions from GitHub and the verified creators used here (`hashicorp`, `google-github-actions`).
6. Settings > Code security: enable Dependabot alerts and secret scanning with push protection (`.github/dependabot.yml` already keeps actions, pip, Docker and Terraform current).

## Pins and maintenance

Actions are pinned to exact release tags, not commit SHAs (no way to resolve SHAs where this was written). Tags can be moved by an action's owner; if your policy requires immutability, replace each
`uses:` with `owner/action@<full sha> # vX.Y.Z` (for example with `pinact run`) and let Dependabot bump them. Ruff is bounded in `pyproject.toml` (`<0.18`) and its rule set is explicit so the gate does not change when
Ruff changes defaults. Refresh the secret baseline after reviewing a new finding with `detect-secrets scan --all-files --exclude-files '^(\.venv|\.git|data|legacy|\.ruff_cache|\.pytest_cache)/' > .secrets.baseline`.
Dependencies are not locked to exact versions in the repository (`pyproject.toml` ranges only), so a clean install resolves newest-in-range; `pip-audit` runs on that resolved set. A lock file
(`uv pip compile`) is the next hardening step.
