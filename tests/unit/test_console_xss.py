"""Issue #4: the investigator console renders ERP-, dossier- and request-derived values as inert text. Runs the real console in a real browser
(Chrome/Chromium via playwright; skipped when none is installed) against hostile data planted directly in the case store (the worst case: data
that bypassed API validation, e.g. legacy rows or a compromised upstream)."""
from __future__ import annotations

import json
import os
import shutil
import socket
import threading
import time

import httpx
import pytest
import uvicorn

from p2p.common.config import reset_settings_cache

pytestmark = pytest.mark.browser

PAYLOADS = [
    "<img src=x onerror=window.__pwned='img'>",
    "<script>window.__pwned='script'</script>",
    '"><svg onload=window.__pwned="svg">',
    "'-window.__pwned='quote'-'",
    "');window.__pwned='handler';//",
    "</td><td><b id=injected>boo</b>",
    "<a href=javascript:window.__pwned='href'>click</a>",
    "${window.__pwned='tpl'}`${window.__pwned='tpl'}",
    "<iframe srcdoc='<script>parent.__pwned=1</script>'></iframe>",
    "<details open ontoggle=window.__pwned='toggle'>",
]


def _chrome() -> str | None:
    for c in (os.getenv("P2P_CHROME"), shutil.which("google-chrome"), shutil.which("chromium"), shutil.which("chromium-browser")):
        if c and os.path.exists(c):
            return c
    return None


playwright = pytest.importorskip("playwright.sync_api")
if _chrome() is None:  # pragma: no cover
    pytest.skip("no Chrome/Chromium found (set P2P_CHROME)", allow_module_level=True)


class _Server:
    def __init__(self, app):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.url = f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.thread.start()
        for _ in range(200):
            if self.server.started:
                return self
            time.sleep(0.05)
        raise RuntimeError("server did not start")

    def __exit__(self, *a):
        self.server.should_exit = True
        self.thread.join(timeout=10)


def _dossier(case_id: str, p: str) -> dict:
    return {"case_id": case_id, "timestamp": "2026-01-01T00:00:00Z",
            "transaction_identifiers": {"invoice_id": p, "vendor_id": p, "po_reference": p},
            "risk_assessment": {"composite_risk_score": 0.9, "classification": "HIGH_RISK", "rule_violations": [p],
                                "top_contributing_factors": [{"feature": p, "value": 1.0, "shap_value": 0.5}]},
            "graph_findings": {"entity_conflicts_detected": True, "details": p, "collusion_nodes": [p]},
            "document_findings": [f"document title: {p}", p], "agent_narrative": p, "recommended_action": p, "requires_human_signoff": True,
            "evidence_manifest": [{"source": p, "record_id": p, "verification_hash": p + "0123456789abcdef"}],  # the claim / record id / source all hostile
            "guardrail_notes": [p], "llm_provider": p, "synthesis_latency_sec": 1.0}


@pytest.fixture(scope="module")
def console(tmp_path_factory, world):
    from datetime import datetime

    from p2p.services.case.app import CaseRow, app
    tmp = tmp_path_factory.mktemp("case")
    os.environ["CASE_DB_URL"] = f"sqlite:///{tmp}/cases.sqlite"
    os.environ["AUDIT_URL"] = "http://127.0.0.1:1"
    os.environ["AUDIT_OUTBOX_INTERVAL_SEC"] = "3600"
    reset_settings_cache()
    with _Server(app) as srv:
        from sqlalchemy.orm import Session
        with Session(app.state.engine) as s:
            for i, p in enumerate(PAYLOADS):
                scoring = {"invoice_id": p, "vendor_id": p, "amount": 1.0, "route": "INVESTIGATE", "tier1": {"violations": [p]}, "tier2": {"composite_score": 0.9}}
                s.add(CaseRow(case_id=f"CASE-X-{i}", invoice_id=p, vendor_id=p, amount=1234.5, route="INVESTIGATE", status="PENDING_REVIEW", scoring=scoring,
                              dossier=_dossier(f"CASE-X-{i}", p), recommended_action=p, created_at=datetime(2026, 1, 1), dossier_at=datetime(2026, 1, 1)))
            # a finished case whose actor / decision came from an upstream we do not control
            s.add(CaseRow(case_id="CASE-X-DONE", invoice_id=PAYLOADS[0] + "-done", vendor_id=PAYLOADS[1], amount=1.0, route="INVESTIGATE", status="DISPOSED",
                          scoring={"tier1": {"violations": []}, "tier2": {"composite_score": 0.5}}, dossier=_dossier("CASE-X-DONE", PAYLOADS[2]), recommended_action="HOLD_PAYMENT",
                          created_at=datetime(2026, 1, 1), dossier_at=datetime(2026, 1, 1), disposed_at=datetime(2026, 1, 2), decision=PAYLOADS[3], analyst_id=PAYLOADS[4],
                          rationale=PAYLOADS[5], accepted_recommendation=1))
            s.add(CaseRow(case_id="CASE-X-PEND", invoice_id="INV-1", vendor_id="V-1", amount=1.0, route="INVESTIGATE", status="AUDIT_PENDING",
                          scoring={"tier1": {"violations": []}, "tier2": {"composite_score": 0.5}}, dossier=_dossier("CASE-X-PEND", "ok"), recommended_action="HOLD_PAYMENT",
                          created_at=datetime(2026, 1, 1), dossier_at=datetime(2026, 1, 1), disposed_at=datetime(2026, 1, 2), decision=PAYLOADS[6], analyst_id=PAYLOADS[7],
                          rationale="r", accepted_recommendation=0))
            s.commit()
        yield srv
    for k in ("CASE_DB_URL", "AUDIT_URL", "AUDIT_OUTBOX_INTERVAL_SEC"):
        os.environ.pop(k, None)
    reset_settings_cache()


@pytest.fixture(scope="module")
def browser():
    with playwright.sync_playwright() as p:
        b = p.chromium.launch(executable_path=_chrome(), args=["--no-sandbox"])
        yield b
        b.close()


@pytest.fixture()
def page(browser, console):
    ctx = browser.new_context()
    pg = ctx.new_page()
    pg.dialogs, pg.errors, pg.violations = [], [], []
    pg.on("dialog", lambda d: (pg.dialogs.append(d.message), d.dismiss()))
    pg.on("pageerror", lambda e: pg.errors.append(str(e)))
    pg.on("console", lambda m: pg.violations.append(m.text) if "Content Security Policy" in m.text or "TrustedHTML" in m.text or "Trusted Type" in m.text else None)
    yield pg
    ctx.close()


def assert_inert(pg):
    assert pg.evaluate("window.__pwned") is None, "hostile data executed script"
    assert pg.dialogs == [] and pg.errors == []
    # nothing the data contained became an element: no injected nodes, handlers, frames or scripts beyond the console's own
    assert pg.evaluate("document.querySelectorAll('#injected, iframe, img, svg, details, a[href]').length") == 0
    assert pg.evaluate("[...document.querySelectorAll('script')].every(s => s.getAttribute('src') === '/static/console.js')")
    assert pg.evaluate("document.querySelectorAll('[onerror],[onload],[onclick],[ontoggle],[onfocus]').length") == 0


def load(page, console, wait="tr.row"):
    page.goto(console.url + "/")
    page.wait_for_selector(wait)


def test_queue_renders_hostile_identifiers_as_text(page, console):
    load(page, console)
    page.wait_for_function(f"document.querySelectorAll('#q tr.row').length >= {len(PAYLOADS)}")
    cells = page.eval_on_selector_all("#q tr.row td:nth-child(2)", "els => els.map(e => e.textContent)")
    for p in PAYLOADS:
        assert p in cells, f"payload not displayed verbatim as text: {p!r}"  # shown, not interpreted
    assert page.evaluate("document.querySelectorAll('#q tr').length") == len(PAYLOADS) + 2  # the </td><td> payload did not add cells or rows
    assert page.evaluate("[...document.querySelectorAll('#q tr')].every(r => r.children.length === 5)")
    assert_inert(page)


@pytest.mark.parametrize("i", range(len(PAYLOADS)))
def test_case_detail_renders_every_dossier_field_as_text(page, console, i):
    p = PAYLOADS[i]
    load(page, console)
    page.click(f"tr.row[data-id='CASE-X-{i}']")
    page.wait_for_selector("#d .pill")
    body = page.inner_text("#d")
    assert p in body or p.strip() in " ".join(body.split())  # narrative / graph / evidence / document findings carry the raw payload as text
    assert page.inner_text("#d .pill") == p  # recommended_action, hostile too
    assert page.evaluate("document.querySelectorAll('#d *').length") < 60  # structure is the console's own, not the payload's
    assert_inert(page)


def test_disposed_and_audit_pending_views_escape_actor_and_decision(page, console):
    load(page, console)
    page.click("tr.row[data-id='CASE-X-DONE']")
    page.wait_for_selector("#d .pill")
    assert PAYLOADS[4] in page.inner_text("#d") and PAYLOADS[3] in page.inner_text("#d")
    assert_inert(page)
    page.click("tr.row[data-id='CASE-X-PEND']")
    page.wait_for_selector("#d .pill")
    page.wait_for_selector("#d button")
    assert PAYLOADS[7] in page.inner_text("#d")
    assert_inert(page)


def test_amounts_show_original_base_rate_and_provenance_as_text(page, console):
    from datetime import datetime

    from sqlalchemy.orm import Session

    from p2p.services.case.app import CaseRow, app
    money = {"amount": 50000.0, "currency": "EUR", "base_amount": 54000.0, "base_currency": "USD", "rate": 1.08, "rate_date": "2026-03-10",
             "rate_source": PAYLOADS[0], "rate_version": "v7"}
    norm = {"base_currency": "USD", "legal_entity": PAYLOADS[1], "approval_limit": 50000.0, "invoice": money, "purchase_order": {**money, "currency": "USD", "amount": 54000.0, "rate": 1.0},
            "currency_mismatch": True, "po_variance": 0.0, "error_code": None, "error": None, "fx_source": PAYLOADS[0], "fx_version": "v7"}
    with Session(app.state.engine) as s:
        s.add(CaseRow(case_id="CASE-X-FX", invoice_id="INV-FX-1", vendor_id="V-1", amount=54000.0, route="INVESTIGATE", status="PENDING_REVIEW",
                      scoring={"tier1": {"violations": []}, "tier2": {"composite_score": 0.5}, "normalisation": norm, "original_amount": 50000.0, "original_currency": "EUR"},
                      dossier={**_dossier("CASE-X-FX", "ok"), "normalisation": norm}, recommended_action="HOLD_PAYMENT", created_at=datetime(2026, 1, 1), dossier_at=datetime(2026, 1, 1)))
        s.commit()
    load(page, console)
    page.click("tr.row[data-id='CASE-X-FX']")
    page.wait_for_selector("#d .pill")
    body = page.inner_text("#d")
    assert "50,000.00 EUR" in body and "54,000.00 USD" in body and "rate 1.08 effective 2026-03-10" in body and "v7" in body
    assert PAYLOADS[0] in body and PAYLOADS[1] in body  # the hostile provenance strings are displayed, as text
    assert "CURRENCY MISMATCH" in body and "approval limit 50,000.00 USD" in body
    assert_inert(page)


def test_model_health_panel_renders_drift_state_features_and_alerts_as_text(page, console, monkeypatch):
    import time as _time

    from p2p.services.case import app as case_app
    mv, f = PAYLOADS[0], PAYLOADS[1]
    monkeypatch.setattr(case_app, "_production_model", lambda: (mv, PAYLOADS[2]))
    gov = case_app.app.state.gov
    detail = {"model_version": mv, "state": "SEVERE_DRIFT", "worst_feature": f, "window_start": PAYLOADS[3], "window_end": PAYLOADS[4], "window_hours": 168,
              "features": {f: {"psi": 0.4, "wasserstein": 1.5, "severity": PAYLOADS[5], "n": 300, "missing_rate": 0.0}}, "quality": [{"kind": PAYLOADS[6], "severity": "SEVERE_DRIFT", "detail": PAYLOADS[7]}],
              "reasons": [PAYLOADS[8], PAYLOADS[9]], "policy_version": "p", "action": "AUTO_APPROVAL_DISABLED"}
    gov.save_evaluation(mv, "SEVERE_DRIFT", 0.4, 300, detail, at=_time.time())
    gov.add_alert(mv, "CRITICAL", "SEVERE_DRIFT", {"model_version": mv, "features": [{"feature": f, "psi": 0.4}], "sample_size": 300, "reasons": [PAYLOADS[8]]})
    load(page, console, wait="#h .pill")
    page.wait_for_function("document.querySelector('#h .pill').dataset.drift === 'SEVERE_DRIFT'")
    body = page.inner_text("#h")
    assert "SEVERE_DRIFT" in body and "AUTO_APPROVAL_DISABLED" in body and "300 observations" in body
    for p in (mv, f, PAYLOADS[3], PAYLOADS[8], PAYLOADS[9]):
        assert p in body or p.strip() in " ".join(body.split()), p  # every hostile string is displayed verbatim, as text
    assert page.evaluate("document.querySelectorAll('#h *').length") < 80
    assert_inert(page)


def test_server_error_text_is_shown_as_text(page, console):
    load(page, console)
    page.route("**/v1/cases/CASE-X-0/disposition", lambda r: r.fulfill(status=500, body="<img src=x onerror=window.__pwned='err'>", content_type="text/html"))
    page.click("tr.row[data-id='CASE-X-0']")
    page.wait_for_selector("#d button.p")
    page.click("#d button.p")
    page.wait_for_selector("#err:not([hidden])")
    assert "<img src=x onerror=window.__pwned='err'>" in page.inner_text("#err")
    assert_inert(page)


def test_api_rejects_markup_in_identifiers_and_overlong_text(console):
    from p2p.common.models import ScoringResult, Tier1Result, Route
    sc = ScoringResult(invoice_id="INV-1", vendor_id="V-1", route=Route.INVESTIGATE, tier1=Tier1Result()).model_dump(mode="json")
    for bad in PAYLOADS + ["", "x" * 33, " leading-space", "a b"]:
        r = httpx.post(console.url + "/v1/cases", json={"invoice_id": bad, "vendor_id": "V-1", "amount": 1, "scoring": sc})
        assert r.status_code == 422, bad
        r = httpx.post(console.url + "/v1/cases", json={"invoice_id": "INV-1", "vendor_id": bad, "amount": 1, "scoring": sc})
        assert r.status_code == 422, bad
    ok = httpx.post(console.url + "/v1/cases", json={"invoice_id": "INV-000123", "vendor_id": "V-0042", "amount": 1, "scoring": sc})
    assert ok.status_code == 200
    r = httpx.post(console.url + "/v1/cases/CASE-X-PEND/disposition", json={"decision": "FALSE_POSITIVE", "rationale": "x" * 2001})
    assert r.status_code == 422


def test_csp_and_security_headers_are_enforced(page, console):
    for path in ("/", "/static/console.js", "/static/console.css"):
        r = httpx.get(console.url + path)
        assert r.status_code == 200
        csp = r.headers["content-security-policy"]
        assert "script-src 'self'" in csp and "default-src 'none'" in csp and "'unsafe-inline'" not in csp and "'unsafe-eval'" not in csp
        assert "frame-ancestors 'none'" in csp and "require-trusted-types-for 'script'" in csp and "base-uri 'none'" in csp
        assert r.headers["x-content-type-options"] == "nosniff" and r.headers["referrer-policy"] == "no-referrer" and r.headers["cache-control"] == "no-store"
    assert httpx.get(console.url + "/static/../app.py").status_code in (400, 403, 404)
    assert httpx.get(console.url + "/static/secrets.txt").status_code in (403, 404)
    html = httpx.get(console.url + "/").text
    assert "onclick=" not in html and "<style" not in html and "javascript:" not in html and html.count("<script") == 1  # no inline handlers, style or script
    js = httpx.get(console.url + "/static/console.js").text
    assert "innerHTML" not in js.replace("no innerHTML", "") and "outerHTML" not in js and "insertAdjacentHTML" not in js and "eval(" not in js and "document.write" not in js
    # the browser really enforces it: the classic injection routes are blocked at runtime
    load(page, console)
    blocked = page.evaluate("""() => {
        const out = {};
        try { document.body.innerHTML = '<img src=x onerror=window.__pwned=1>'; out.innerHTML = 'allowed'; } catch (e) { out.innerHTML = 'blocked'; }
        try { const s = document.createElement('script'); s.textContent = 'window.__pwned=2'; document.body.append(s); out.inlineScript = window.__pwned ? 'ran' : 'blocked'; } catch (e) { out.inlineScript = 'blocked'; }
        return out;
    }""")
    assert blocked == {"innerHTML": "blocked", "inlineScript": "blocked"}  # (eval is covered by the header assertion: evaluate() itself runs outside the page CSP), blocked
    assert page.evaluate("window.__pwned") is None
