// Investigator console. Every value that comes from an ERP record, a dossier, a document, an error message or a request payload is
// rendered with DOM APIs (createElement + textContent / text nodes). There is deliberately no innerHTML, no inline event handler and no
// untrusted value in any attribute: the page's Content-Security-Policy forbids inline script, so even a mistake here cannot execute.
'use strict';
const $ = (s) => document.querySelector(s);

function el(tag, props, ...kids) {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (k === 'class') n.className = v;
    else if (k === 'on') for (const [ev, fn] of Object.entries(v)) n.addEventListener(ev, fn);
    else if (k === 'data') for (const [dk, dv] of Object.entries(v)) n.dataset[dk] = String(dv); // dataset is a property write, never parsed as markup
    else throw new Error('unsupported attribute: ' + k); // forces callers through the two safe channels above; text goes in as children
  }
  for (const kid of kids.flat()) if (kid !== null && kid !== undefined && kid !== false) n.append(kid instanceof Node ? kid : document.createTextNode(String(kid)));
  return n;
}
const text = (s) => document.createTextNode(String(s ?? ''));
const money = (v) => '$' + Number(v || 0).toLocaleString();  // queue column: always the base-currency amount (USD deployments)
const fmt = (v, ccy) => Number(v || 0).toLocaleString(undefined, { minimumFractionDigits: 2, maximumFractionDigits: 2 }) + ' ' + String(ccy ?? '');
// Original amount and currency, the base-currency equivalent, and exactly which rate was used (value, effective date, source, version).
function amountLine(c) {
  const n = (c.dossier && c.dossier.normalisation) || (c.scoring && c.scoring.normalisation);
  if (!n) return 'Amount: ' + fmt(c.amount, 'base currency');
  if (!n.invoice) return 'Amount: ' + fmt(c.scoring.original_amount, c.scoring.original_currency) + ' — cannot be converted (' + n.error_code + '): ' + n.error;
  const m = n.invoice;
  const base = fmt(m.base_amount, m.base_currency);
  return m.currency === m.base_currency ? 'Amount: ' + base
    : 'Amount: ' + fmt(m.amount, m.currency) + ' ≈ ' + base + ' (rate ' + m.rate + ' effective ' + m.rate_date + ', ' + m.rate_source + ' ' + m.rate_version + ')';
}
function poLine(c) {
  const n = (c.dossier && c.dossier.normalisation) || (c.scoring && c.scoring.normalisation);
  if (!n || !n.purchase_order) return null;
  return 'PO: ' + fmt(n.purchase_order.amount, n.purchase_order.currency) + (n.currency_mismatch ? ' — CURRENCY MISMATCH with the invoice' : '')
    + (n.po_variance == null ? '' : ' · variance ' + (n.po_variance * 100).toFixed(1) + '% in ' + n.base_currency)
    + ' · approval limit ' + fmt(n.approval_limit, n.base_currency) + ' (' + n.legal_entity + ')';
}

function showError(e) {
  const box = $('#err');
  box.textContent = 'Error: ' + (e && e.message ? e.message : String(e)); // server error text is data, not markup
  box.hidden = false;
}
async function j(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(r.status + ' ' + (await r.text()).slice(0, 300));
  $('#err').hidden = true;
  return r.json();
}

async function whoami() {
  try { const m = await j('/v1/me'); $('#who').replaceChildren(text('Signed in as '), el('b', {}, m.id), text(' (' + m.roles.join(', ') + ')')); } catch (e) { showError(e); }
}
async function metrics() {
  const m = await j('/v1/metrics');
  const item = (label, value) => el('span', { class: 'kpi' }, label + ' ', el('b', {}, value), ' ');
  $('#k').replaceChildren(item('cases', m.cases_total), item('prevented loss', money(m.gross_prevented_loss)),
    item('agent acceptance', m.recommendation_acceptance_rate ?? '–'), item('FP cost', money(m.false_positive_operational_cost)),
    item('synthesis p50', (m.median_synthesis_latency_sec ?? '–') + 's'));
}
async function queue() {
  const f = $('#f').value;
  const rows = await j('/v1/cases?limit=200' + (f ? '&status=' + encodeURIComponent(f) : ''));
  $('#q').replaceChildren(...rows.map((c) => {
    const hi = c.risk_score >= 0.7;
    const tr = el('tr', { class: 'row', data: { id: c.case_id }, on: { click: () => show(c.case_id) } },
      el('td', {}, c.case_id), el('td', {}, c.invoice_id), el('td', {}, money(c.amount)),
      el('td', {}, el('span', { class: 'pill ' + (hi ? 'HIGH' : 'MED') }, c.risk_score == null ? '–' : c.risk_score.toFixed(2))), el('td', {}, c.status));
    return tr;
  }));
}
// Model health: the drift state every scoring instance is applying right now, with what it is based on. All values are rendered as text.
const BAD_STATES = ['SEVERE_DRIFT', 'MONITOR_STALE', 'MONITOR_UNAVAILABLE'];
async function drift() {
  const d = await j('/v1/drift');
  const box = $('#h');
  if (!d.model_version) { box.replaceChildren(el('b', {}, 'Model health '), el('span', { class: 'kpi' }, 'no model has been promoted yet')); return; }
  const st = d.state, ev = d.evaluation;
  const cls = BAD_STATES.includes(st.state) ? 'HIGH' : st.state === 'MARGINAL_SHIFT' ? 'MED' : 'OK';
  const rows = ev ? Object.entries(ev.features || {}).sort((a, b) => b[1].psi - a[1].psi).slice(0, 8) : [];
  box.replaceChildren(
    el('div', { class: 'bar' }, el('span', {}, el('b', {}, 'Model health '), el('span', { class: 'pill ' + cls, data: { drift: st.state } }, st.state),
      el('span', { class: 'kpi' }, ' model '), el('code', {}, d.model_version), el('span', { class: 'kpi' }, ' · policy '), el('code', {}, d.policy_version)),
      el('span', { class: 'kpi' }, 'response: ', el('b', {}, st.action))),
    ...(st.reasons || []).map((r) => el('div', { class: 'ev' }, r)),
    ev ? el('div', { class: 'ev' }, 'window ' + ev.window_start + ' → ' + ev.window_end + ' · ' + ev.sample_size + ' observations · max PSI ' + (ev.max_psi ?? '–')
      + (ev.worst_feature ? ' (' + ev.worst_feature + ')' : '')) : null,
    rows.length ? el('table', { class: 'feat' }, el('thead', {}, el('tr', {}, el('th', {}, 'feature'), el('th', {}, 'PSI'), el('th', {}, 'Wasserstein'), el('th', {}, 'severity'))),
      el('tbody', {}, ...rows.map(([f, r]) => el('tr', {}, el('td', {}, f), el('td', {}, r.psi), el('td', {}, r.wasserstein), el('td', {}, r.severity))))) : null,
    ...(d.alerts || []).slice(0, 3).map((a) => el('div', { class: 'ev' }, 'alert ' + new Date(a.created_at * 1000).toISOString() + ' · ' + a.severity + ' · ' + a.state + ' · '
      + (a.features || []).slice(0, 3).map((f) => f.feature + ' PSI ' + f.psi).join(', ') + ' · n=' + a.sample_size)));
}
const section = (title, ...body) => el('p', {}, el('b', {}, title), ...body);
const list = (title, items) => items && items.length ? [section(title), ...items.map((n) => el('div', { class: 'ev' }, n))] : [];

async function show(id) {
  const c = await j('/v1/cases/' + encodeURIComponent(id)), d = c.dossier;
  document.querySelectorAll('tr.row').forEach((r) => r.classList.toggle('sel', r.dataset.id === id));
  const pane = $('#d');
  if (!d) {
    pane.replaceChildren(el('b', {}, id), el('p', { class: 'kpi' }, (c.status === 'INVESTIGATION_FAILED' ? 'Investigation failed after all retries; an operator can requeue it. ' : 'Investigation running… ') + '(violations: ' + (c.violations.join(', ') || 'none') + ')'), el('p', { class: 'kpi' }, amountLine(c)));
    return;
  }
  const status = c.status === 'DISPOSED'
    ? el('p', { class: 'kpi' }, 'Disposed: ' + c.decision + ' by ' + c.analyst_id)
    : c.status === 'AUDIT_PENDING'
      ? el('p', {}, el('span', { class: 'kpi' }, 'Decision ' + c.decision + ' by ' + c.analyst_id + ' is awaiting audit-ledger acknowledgement and is not final yet. '),
          el('button', { on: { click: () => act(() => j('/v1/cases/' + encodeURIComponent(id) + '/audit/retry', { method: 'POST' }), id) } }, 'Retry audit acknowledgement'))
      : el('p', {}, el('button', { class: 'p', on: { click: () => dispose(id, 'CONFIRMED_FRAUD', true) } }, 'Confirm fraud'), text(' '),
          el('button', { on: { click: () => dispose(id, 'FALSE_POSITIVE', false) } }, 'False positive'));
  pane.replaceChildren(
    el('div', {}, el('b', {}, id), text(' · '), c.invoice_id, text(' · '), c.vendor_id, text(' · '), el('span', { class: 'pill' }, d.recommended_action)),
    el('p', { class: 'kpi' }, amountLine(c), ...(poLine(c) ? [el('br'), poLine(c)] : [])),
    el('p', {}, d.agent_narrative),
    el('p', {}, el('b', {}, 'Rule violations: '), (d.risk_assessment.rule_violations.join(', ') || 'none'), el('br'),
      el('b', {}, 'Top drivers: '), (d.risk_assessment.top_contributing_factors.map((f) => f.feature + ' (' + f.shap_value + ')').join(', ') || '–')),
    el('p', {}, el('b', {}, 'Graph: '), d.graph_findings.details),
    ...list('Document findings', d.document_findings),
    section('Evidence (hash-verified)'),
    ...d.evidence_manifest.map((e) => el('div', { class: 'ev' }, e.source + ' · ' + e.record_id + ' · ', el('code', {}, String(e.verification_hash).slice(0, 16) + '…'))),
    ...list('Guardrails', d.guardrail_notes),
    status);
}
async function act(fn, id) { try { await fn(); await refresh(); await show(id); } catch (e) { showError(e); } }
function dispose(id, decision, accepted) {
  return act(() => j('/v1/cases/' + encodeURIComponent(id) + '/disposition', { method: 'POST', headers: { 'content-type': 'application/json' },
    body: JSON.stringify({ decision, rationale: 'Reviewed in console', accepted_recommendation: accepted }) }), id);
}
async function refresh() { try { await Promise.all([metrics(), queue(), drift()]); } catch (e) { showError(e); } }

$('#f').addEventListener('change', () => queue().catch(showError));
whoami();
refresh();
setInterval(refresh, 5000);
