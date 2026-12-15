"""Issue #11: the CI gates fail when they should (a skipped suite, a failed test, a regressed benchmark) and pass on the committed report."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("ci_gate", ROOT / "deploy/scripts/ci_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)  # type: ignore[union-attr]


def junit(tmp_path, cases: str, tests=3, failures=0, errors=0, skipped=0) -> str:
    p = tmp_path / "j.xml"
    p.write_text(f'<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="{tests}" failures="{failures}" errors="{errors}" skipped="{skipped}" time="1.5">{cases}</testsuite></testsuites>')
    return str(p)


OK = '<testcase classname="t.a" name="one"/><testcase classname="t.a" name="two"/><testcase classname="t.a" name="three"/>'


def test_a_clean_run_passes_and_reports_counts(tmp_path, capsys):
    assert gate.main(["report", junit(tmp_path, OK), "--min-tests", "3"]) == 0
    assert "tests=3 passed=3 failed=0 errors=0 skipped=0" in capsys.readouterr().out


def test_a_failing_test_fails_the_gate(tmp_path):
    cases = '<testcase classname="t.a" name="one"><failure message="boom"/></testcase>' + OK
    assert gate.main(["report", junit(tmp_path, cases, tests=4, failures=1)]) == 1


def test_an_error_in_collection_fails_the_gate(tmp_path):
    assert gate.main(["report", junit(tmp_path, OK, errors=1)]) == 1


def test_a_silent_skip_fails_unless_it_is_named(tmp_path, capsys):
    cases = OK + '<testcase classname="tests.unit.test_console_xss" name="x"><skipped message="no Chrome"/></testcase>'
    path = junit(tmp_path, cases, tests=4, skipped=1)
    assert gate.main(["report", path]) == 1
    assert "NOT allowed" in capsys.readouterr().out
    assert gate.main(["report", path, "--allow-skip", "test_console_xss"]) == 0


def test_too_few_tests_means_collection_broke(tmp_path):
    assert gate.main(["report", junit(tmp_path, OK), "--min-tests", "200"]) == 1


@pytest.fixture()
def committed():
    return json.loads((ROOT / "docs/EVAL_REPORT.json").read_text())


def write(tmp_path, doc) -> str:
    p = tmp_path / "r.json"
    p.write_text(json.dumps(doc))
    return str(p)


def test_the_committed_benchmark_report_passes_the_gate(tmp_path, committed):
    assert gate.main(["bench", write(tmp_path, committed)]) == 0


@pytest.mark.parametrize("path,value", [
    (("triage", "recall"), 0.6), (("triage", "false_positive_rate"), 0.1), (("prompt_injection", "auto_approved"), 1), (("prompt_injection", "flagged"), 5),
    (("dossiers", "investigation_failures"), 2), (("dossiers", "erp_evidence_mismatches"), 1), (("ledger", "valid"), False), (("dossiers", "dossiers_ready"), 3),
])
def test_a_regressed_benchmark_fails_the_gate(tmp_path, committed, path, value):
    doc = copy.deepcopy(committed)
    node = doc
    for k in path[:-1]:
        node = node[k]
    node[path[-1]] = value
    assert gate.main(["bench", write(tmp_path, doc)]) == 1


def test_a_report_missing_a_section_fails(tmp_path, committed):
    doc = copy.deepcopy(committed)
    del doc["triage"]
    assert gate.main(["bench", write(tmp_path, doc)]) == 1
