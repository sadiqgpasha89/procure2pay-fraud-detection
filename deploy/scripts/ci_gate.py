#!/usr/bin/env python3
"""CI gates that must fail loudly (issue #11).

  report JUNIT.xml [--min-tests N] [--allow-skip NODEID_SUBSTRING ...]   print counts; fail on any failure/error, any skip not explicitly allowed, or fewer tests than expected
  bench  EVAL_REPORT.json                                                gate the deterministic synthetic benchmark (quality, safety and integrity; latency is reported, not gated)

Skips are failures unless they are named: a suite that quietly skips Postgres, Chrome or the multi-process stack is not a passing suite."""
from __future__ import annotations

import argparse
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

# the benchmark is fully seeded (seed 3, synthetic data seed 7): these floors sit below the committed numbers (recall 0.891, FPR 0.0) so a real regression fails and run-to-run noise cannot
BENCH_FLOORS = {"triage.recall": (">=", 0.85), "triage.false_positive_rate": ("<=", 0.02), "prompt_injection.auto_approved": ("==", 0), "dossiers.investigation_failures": ("==", 0),
                "dossiers.erp_evidence_mismatches": ("==", 0), "dossiers.incomplete_investigations": ("==", 0), "dossiers.narrative_guardrail_interventions_pct": ("<=", 5.0)}


def junit(path: Path) -> dict:
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    c = {"tests": 0, "failures": 0, "errors": 0, "skipped": 0, "time": 0.0}
    skipped_ids: list[str] = []
    for s in suites:
        for k in ("tests", "failures", "errors", "skipped"):
            c[k] += int(s.get(k, 0))
        c["time"] += float(s.get("time", 0))
    for case in root.iter("testcase"):
        if case.find("skipped") is not None:
            skipped_ids.append(f"{case.get('classname')}::{case.get('name')}")
    c["skipped_ids"] = skipped_ids
    return c


def cmd_report(a) -> int:
    c = junit(Path(a.junit))
    passed = c["tests"] - c["failures"] - c["errors"] - c["skipped"]
    print(f"tests={c['tests']} passed={passed} failed={c['failures']} errors={c['errors']} skipped={c['skipped']} time={c['time']:.0f}s")
    bad: list[str] = []
    if c["failures"] or c["errors"]:
        bad.append(f"{c['failures']} failure(s), {c['errors']} error(s)")
    unexpected = [s for s in c["skipped_ids"] if not any(tok in s for tok in a.allow_skip)]
    if unexpected:
        bad.append("unexpected skip(s) (a dependency such as PostgreSQL or Chrome is missing, or a port is busy): " + ", ".join(unexpected))
    if c["tests"] < a.min_tests:
        bad.append(f"only {c['tests']} tests ran, expected at least {a.min_tests} (collection problem?)")
    for s in c["skipped_ids"]:
        print(f"  skipped (allowed): {s}" if s not in unexpected else f"  skipped (NOT allowed): {s}")
    for b in bad:
        print("FAIL", b)
    return 1 if bad else 0


def _get(doc: dict, dotted: str):
    cur = doc
    for k in dotted.split("."):
        cur = cur[k]
    return cur


def cmd_bench(a) -> int:
    doc = json.loads(Path(a.report).read_text())
    bad: list[str] = []
    for key, (op, bound) in BENCH_FLOORS.items():
        try:
            v = _get(doc, key)
        except (KeyError, TypeError):
            bad.append(f"{key}: missing from the report")
            continue
        ok = {">=": v >= bound, "<=": v <= bound, "==": v == bound}[op]
        print(f"{'ok  ' if ok else 'FAIL'} {key} = {v} (required {op} {bound})")
        if not ok:
            bad.append(f"{key}={v} violates {op} {bound}")
    pi = doc.get("prompt_injection", {})
    if pi.get("flagged") != pi.get("cases"):
        bad.append(f"prompt injection: flagged {pi.get('flagged')} of {pi.get('cases')} planted payloads")
    if not doc.get("ledger", {}).get("valid"):
        bad.append(f"audit ledger invalid: {doc.get('ledger', {}).get('detail')}")
    d = doc.get("dossiers", {})
    if d.get("dossiers_ready") != d.get("cases_opened"):
        bad.append(f"dossiers ready {d.get('dossiers_ready')} != cases opened {d.get('cases_opened')}")
    for b in bad:
        print("FAIL", b)
    print("latency (reported, not gated): ", doc.get("hot_path_latency_ms", {}).get("ALL"))
    return 1 if bad else 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("junit")
    r.add_argument("--min-tests", type=int, default=1)
    r.add_argument("--allow-skip", action="append", default=[])
    b = sub.add_parser("bench")
    b.add_argument("report")
    a = ap.parse_args(argv)
    return cmd_report(a) if a.cmd == "report" else cmd_bench(a)


if __name__ == "__main__":
    sys.exit(main())
