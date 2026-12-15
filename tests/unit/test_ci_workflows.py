"""Issue #11: the workflow files keep the properties the issue requires (so a careless edit cannot quietly weaken CI). They are not a substitute for a run on GitHub."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

WF = Path(__file__).resolve().parents[2] / ".github/workflows"
REQUIRED_JOBS = {"lint-and-unit", "e2e", "benchmark", "docker", "terraform", "security", "ci-success"}


def load(name: str) -> dict:
    d = yaml.safe_load((WF / name).read_text())
    d["on"] = d.pop(True, d.get("on"))  # YAML 1.1 reads the key `on` as boolean True
    return d


def steps(doc):
    for job in doc["jobs"].values():
        yield from job["steps"]


def test_ci_runs_on_pull_requests_and_main_with_read_only_permissions():
    ci = load("ci.yml")
    assert "pull_request" in ci["on"] and ci["on"]["push"]["branches"] == ["main"]
    assert ci["permissions"] == {"contents": "read"}
    for name, job in ci["jobs"].items():
        assert "permissions" not in job or job["permissions"] in ({"contents": "read"},), name  # no job widens the token
        assert job.get("timeout-minutes"), f"{name} has no timeout"


def test_every_required_check_exists_and_the_aggregate_requires_all_of_them():
    ci = load("ci.yml")
    assert set(ci["jobs"]) == REQUIRED_JOBS
    agg = ci["jobs"]["ci-success"]
    assert set(agg["needs"]) == REQUIRED_JOBS - {"ci-success"} and agg["if"] == "always()"


def test_actions_are_pinned_to_exact_versions_or_shas_and_checkout_keeps_no_credentials():
    for f in ("ci.yml", "integration.yml"):
        for s in steps(load(f)):
            if "uses" in s:
                assert re.search(r"@(v\d+\.\d+\.\d+|[0-9a-f]{40})$", s["uses"]), s["uses"]
                if s["uses"].startswith("actions/checkout"):
                    assert s["with"]["persist-credentials"] is False


def test_python_312_ruff_unit_e2e_benchmark_docker_terraform_and_scans_are_all_wired():
    text = (WF / "ci.yml").read_text()
    for needle in ('python-version: "${{ env.PYTHON_VERSION }}"', 'PYTHON_VERSION: "3.12"', "ruff check src tests", "pytest tests/unit", "pytest tests/e2e", "p2p.stack up", "p2p.llmops.benchmark",
                   "ci_gate.py bench", "docker build", "docker compose -f deploy/docker/docker-compose.yml config", "terraform fmt -check", "terraform init -backend=false", "terraform validate",
                   "pip-audit", "detect-secrets-hook", "tf_guard.py scan", "upload-artifact", "EVAL_REPORT", "model_card.json", "ci_gate.py report"):
        assert needle in text, needle
    assert "AUTH_MODE: shared" in text and "SERVICE_TOKEN" in text  # the benchmark runs with service authentication on
    assert "--allow-skip" in text and text.count("--allow-skip") == 1  # exactly one named, justified skip (the terraform binary test)


def test_live_integration_jobs_are_manual_confirmed_and_behind_environments():
    integ = load("integration.yml")
    assert set(integ["on"]) == {"workflow_dispatch"}
    for name, job in integ["jobs"].items():
        assert job["environment"] and "inputs.confirm == 'RUN'" in job["if"], name
    assert integ["jobs"]["gcp-plan"]["permissions"]["id-token"] == "write"  # federation, not a stored key
    assert "credentials_json" not in (WF / "integration.yml").read_text()


def test_piped_gates_cannot_hide_a_failure():
    ci = load("ci.yml")
    assert ci["defaults"]["run"]["shell"] == "bash"  # explicit shell => -eo pipefail; the implicit one has no pipefail, so `gate | tee` always exited 0
    for s in steps(ci):
        if "| tee" in s.get("run", "") or "| xargs" in s.get("run", ""):
            assert not s.get("shell") or s["shell"] == "bash"


def test_the_dev_extra_installs_everything_the_tests_would_otherwise_skip_on():
    import tomllib
    dev = " ".join(tomllib.loads((WF.parents[1] / "pyproject.toml").read_text())["project"]["optional-dependencies"]["dev"])
    for need in ("psycopg", "playwright", "python-hcl2", "pyyaml"):
        assert need in dev, need
