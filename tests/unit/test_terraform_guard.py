"""Issue #10: Terraform cannot carry credentials, and production cannot proceed without a remote encrypted backend and locked audit retention."""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
pytest.importorskip("hcl2")
spec = importlib.util.spec_from_file_location("tf_guard", ROOT / "deploy/scripts/tf_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)  # type: ignore[union-attr]
TF = ROOT / "deploy/terraform"


def cfg(tmp_path, text: str) -> Path:
    d = tmp_path / "tf"
    d.mkdir(exist_ok=True)
    (d / "main.tf").write_text(text)
    return d


def main_tf() -> str:
    return (TF / "main.tf").read_text()


# ── the real configuration ────────────────────────────────────────────────────────────────────────────────────────────────
def test_the_committed_configuration_is_clean():
    assert guard.check_config(TF) == []
    assert guard.check_backend(TF / "backend.hcl.example") == []


def test_the_previous_shape_with_generated_passwords_in_state_is_detected(tmp_path):
    old = main_tf().replace('backend "gcs" {}', "") + '''
resource "random_password" "db" { length = 32 }
resource "google_sql_user" "p2p" {
  name     = "p2p"
  instance = google_sql_database_instance.state.name
  password = random_password.db.result
}
resource "google_secret_manager_secret_version" "state_dsn" {
  secret      = google_secret_manager_secret.state_dsn.id
  secret_data = "postgresql://p2p:${random_password.db.result}@/p2p"
}
'''
    found = "\n".join(guard.check_config(cfg(tmp_path, old)))
    for expect in ("backend } is missing", "random_password is forbidden", "google_secret_manager_secret_version is forbidden", "google_sql_user is forbidden", "sets password", "sets secret_data"):
        assert expect in found, (expect, found)


@pytest.mark.parametrize("mutate,expect", [
    (lambda t: t.replace('backend "gcs" {}', 'backend "local" {}'), "only the gcs backend"),
    (lambda t: t.replace('backend "gcs" {}', 'backend "gcs" { bucket = "b" }'), "must be PARTIAL"),
    (lambda t: t.replace('check "audit_bucket_is_worm"', 'check "renamed"'), "audit_bucket_is_worm"),
    (lambda t: t.replace("environment == \"dev\" || var.lock_audit_retention", "true"), "lacks the precondition that rejects lock_audit_retention=false"),
    (lambda t: t.replace("public_access_prevention", "pap_removed"), "public_access_prevention"),
    (lambda t: t.replace("unlocked-not-worm", "worm-locked"), "unlocked-not-worm"),
])
def test_removing_a_control_fails_the_config_check(tmp_path, mutate, expect):
    assert any(expect in f for f in guard.check_config(cfg(tmp_path, mutate(main_tf())))), expect


def test_terraform_validates_when_available():
    tf = shutil.which("terraform") or shutil.which("tofu")
    if not tf:
        pytest.skip("terraform/tofu is not installed in this environment (the CI `terraform` job runs fmt + validate)")
    for cmd in ([tf, "fmt", "-check", "-recursive"], [tf, "init", "-backend=false", "-input=false"], [tf, "validate"]):
        r = subprocess.run(cmd, check=False, cwd=TF, capture_output=True, text=True)
        assert r.returncode == 0, (cmd, r.stdout[-400:], r.stderr[-400:])


# ── backend ─────────────────────────────────────────────────────────────────────────────────────────────────────────────────
GOOD_BACKEND = 'bucket = "b"\nprefix = "p2p/prod"\nkms_encryption_key = "projects/p/locations/us-central1/keyRings/r/cryptoKeys/k"\n'


@pytest.mark.parametrize("text,expect", [
    ('prefix = "x"\nkms_encryption_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"\n', "bucket is required"),
    ('bucket = "b"\nkms_encryption_key = "projects/p/locations/l/keyRings/r/cryptoKeys/k"\n', "prefix is required"),
    ('bucket = "b"\nprefix = "x"\n', "kms_encryption_key is required"),
    ('bucket = "b"\nprefix = "x"\nkms_encryption_key = "my-key"\n', "must be projects/"),
    (GOOD_BACKEND.replace("/cryptoKeys/k", "/cryptoKeys/k/cryptoKeyVersions/1"), "not a key version"),
    (GOOD_BACKEND + 'credentials = "/tmp/key.json"\n', "credentials must not be set"),
    (GOOD_BACKEND.replace('"b"', '"gs://b"'), "not a URL"),
])
def test_prod_backend_requires_bucket_prefix_and_cmek(tmp_path, text, expect):
    f = tmp_path / "backend.hcl"
    f.write_text(text)
    assert any(expect in x for x in guard.check_backend(f)), guard.check_backend(f)


def test_a_complete_backend_passes(tmp_path):
    f = tmp_path / "backend.hcl"
    f.write_text(GOOD_BACKEND)
    assert guard.check_backend(f) == []


# ── vars ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.mark.parametrize("body,ok,expect", [
    ('environment = "dev"\nlock_audit_retention = false\n', True, ""),
    ('environment = "prod"\nlock_audit_retention = true\naudit_retention_days = 2555\n', True, ""),
    ('environment = "prod"\nlock_audit_retention = false\n', False, "requires lock_audit_retention = true"),
    ('environment = "prod"\n', False, "requires lock_audit_retention = true"),
    ('environment = "staging"\nlock_audit_retention = true\naudit_retention_days = 30\n', False, "below the required 2555"),
    ('environment = "prod"\nlock_audit_retention = true\nmin_audit_retention_days = 1\naudit_retention_days = 1\n', False, "may not be lowered"),
])
def test_prod_cannot_proceed_without_locked_retention(tmp_path, body, ok, expect):
    f = tmp_path / "prod.tfvars"
    f.write_text(body)
    found = guard.check_vars(f)
    assert (found == []) is ok and (ok or any(expect in x for x in found)), found


def test_json_var_files_are_checked_too(tmp_path):
    f = tmp_path / "prod.tfvars.json"
    f.write_text(json.dumps({"environment": "prod", "lock_audit_retention": False}))
    assert guard.check_vars(f)


# ── scan ───────────────────────────────────────────────────────────────────────────────────────────────────────────────────
def test_state_with_a_plaintext_password_is_caught_without_echoing_it(tmp_path, capsys):
    secret = "Tr0ub4dor&3-horse-battery"
    state = {"version": 4, "resources": [{"type": "google_sql_user", "instances": [{"attributes": {"name": "p2p", "password": secret}}]},
                                          {"type": "google_secret_manager_secret_version", "instances": [{"attributes": {"secret_data": f"postgresql://p2p:{secret}@/p2p"}}]}]}
    f = tmp_path / "terraform.tfstate"
    f.write_text(json.dumps(state))
    assert guard.main(["scan", str(f)]) == 1
    out = capsys.readouterr().out
    assert "password" in out and "secret_data" in out and secret not in out


def test_a_clean_state_plan_and_log_pass(tmp_path):
    state = {"resources": [{"type": "google_secret_manager_secret", "instances": [{"attributes": {"secret_id": "p2p-state-dsn", "name": "projects/p/secrets/p2p-state-dsn"}}]},
                           {"type": "google_sql_database_instance", "instances": [{"attributes": {"root_password": None, "settings": [{"tier": "db-custom-2-7680"}]}}]}],
             "configuration": {"root_module": {"resources": [{"expressions": {"password": {"references": ["var.x"]}}}]}}}
    f = tmp_path / "plan.json"
    f.write_text(json.dumps(state))
    log = tmp_path / "ci.log"
    log.write_text("Plan: 3 to add\nDATABASE_URL=postgresql+psycopg://p2p_a:***@/p2p\nsecret: (sensitive value)\n")
    assert guard.scan_file(f) == [] and guard.scan_file(log) == []


@pytest.mark.parametrize("line,label", [
    ("DATABASE_URL=postgresql://admin:s3cretPass9@10.0.0.5/p2p", "database URL"),
    ("-----BEGIN RSA PRIVATE KEY-----", "private key"),
    ('"private_key_id": "0123456789abcdef0123456789abcdef01234567"', "service-account key"),
    ("key=AIza" + "A" * 35, "API key"),
    ("token ghp_" + "a1B2" * 9, "token"),
    ("Authorization: Bearer eyJhbGciOiJSUzI1NiJ9.eyJzdWIiOiJhYmNkZWZnaCJ9.c2lnbmF0dXJlc2lnbmF0dXJl", "JWT"),
])
def test_log_artifacts_with_credentials_fail(tmp_path, line, label):
    f = tmp_path / "ci.log"
    f.write_text("step 1\n" + line + "\n")
    assert any(label in x for x in guard.scan_file(f)), guard.scan_file(f)


def test_usage_errors_exit_2(tmp_path):
    assert guard.main([]) == 2 and guard.main(["scan", str(tmp_path / "missing.json")]) == 2
