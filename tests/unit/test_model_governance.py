"""Issue #9: nothing becomes the production model, and no threshold changes, without a human risk owner (four eyes); the scoring service enforces the drift policy
end to end and keeps it across restarts."""
# ruff: noqa: F811  (the shared fixtures are imported from the drift tests and re-used by name)
from __future__ import annotations

import time

import pytest
from fastapi.testclient import TestClient

from p2p.common.config import get_settings
from p2p.ml.governance import (
    CANDIDATE,
    PROMOTED,
    REJECTED,
    SUPERSEDED,
    GovernanceError,
    GovernanceStore,
    make_engine,
)
from p2p.ml.scorer import Tier2Scorer
from tests.unit.test_drift_monitor import evaluate, gov, inject, policy, pools, production, rows_for  # noqa: F401  (fixtures and helpers shared with the drift tests)

RATIONALE = "Reviewed the held-out metrics and the drift report; acceptable for production."


@pytest.fixture(params=["sqlite", "postgres"])
def db_url(request, tmp_path):
    if request.param == "sqlite":
        return f"sqlite:///{tmp_path}/gov.sqlite"
    return request.getfixturevalue("postgres").new_db()


@pytest.fixture()
def bundle(engine):
    return engine.scorer.b


@pytest.fixture()
def prod_env(monkeypatch):
    """Pretend to be a governed environment for the modules that decide how a release is chosen (the full settings validator needs a whole cloud config)."""
    fake = get_settings().model_copy(update={"ENV": "prod"})
    for mod in ("p2p.ml.scorer", "p2p.services.scoring.engine", "p2p.ml.governance", "p2p.ml.train"):
        monkeypatch.setattr(f"{mod}.get_settings", lambda fake=fake: fake)
    return fake


# ── registry rules ─────────────────────────────────────────────────────────────────────────────────────────────────
def test_in_a_governed_environment_only_an_approved_candidate_can_be_loaded(gov, bundle, prod_env, world):
    with pytest.raises(RuntimeError, match="no model has been promoted"):
        Tier2Scorer.load(world / "models", store=gov)  # nothing registered
    cand = gov.register_candidate(bundle.version, 0.30, 0.65, "ml-pipeline", {"auc_pr": 0.9})
    assert cand["status"] == CANDIDATE and cand["entry_id"] == bundle.version
    with pytest.raises(RuntimeError, match="no model has been promoted"):
        Tier2Scorer.load(world / "models", store=gov)  # a candidate is not in production
    with pytest.raises(GovernanceError) as e:
        gov.decide(cand["entry_id"], True, "ml-pipeline", RATIONALE)  # the pipeline that trained it cannot approve it
    assert e.value.status == 403
    with pytest.raises(GovernanceError) as e:
        gov.decide(cand["entry_id"], True, "risk.owner@corp.example", "ok")  # a reason is required
    assert e.value.status == 422
    done = gov.decide(cand["entry_id"], True, "risk.owner@corp.example", RATIONALE)
    assert done["status"] == PROMOTED and done["decided_by"] == "risk.owner@corp.example" and done["rationale"] == RATIONALE
    sc = Tier2Scorer.load(world / "models", store=gov)
    assert (sc.b.version, sc.tau1, sc.tau2, sc.entry_id) == (bundle.version, 0.30, 0.65, bundle.version)
    r = sc.score({f: 0.0 for f in bundle.feature_order})
    assert (r.tau1, r.tau2) == (0.30, 0.65)  # the thresholds are part of the approved release and travel with every score
    with pytest.raises(GovernanceError) as e:
        gov.decide(cand["entry_id"], True, "second.owner@corp.example", RATIONALE)
    assert e.value.status == 409  # decided once


def test_recalibrated_thresholds_are_a_candidate_until_a_different_risk_owner_approves(gov, bundle, prod_env, world):
    first = gov.register_candidate(bundle.version, 0.35, 0.70, "ml-pipeline")
    gov.decide(first["entry_id"], True, "owner.a@corp.example", RATIONALE)
    prop = gov.propose_thresholds(0.20, 0.50, "admin@corp.example", {"rationale": "fewer false negatives"})
    assert prop["status"] == CANDIDATE and prop["kind"] == "THRESHOLDS" and prop["bundle_version"] == bundle.version and prop["evidence"]["previous"]["tau1"] == 0.35
    assert Tier2Scorer.load(world / "models", store=gov).tau1 == 0.35  # unchanged by the proposal
    with pytest.raises(GovernanceError) as e:
        gov.decide(prop["entry_id"], True, "admin@corp.example", RATIONALE)  # no self-approval
    assert e.value.status == 403
    gov.decide(prop["entry_id"], True, "owner.b@corp.example", RATIONALE)
    sc = Tier2Scorer.load(world / "models", store=gov)
    assert (sc.tau1, sc.tau2, sc.entry_id) == (0.20, 0.50, prop["entry_id"])
    assert gov.entry(first["entry_id"])["status"] == SUPERSEDED and gov.active().entry_id == prop["entry_id"]
    rej = gov.propose_thresholds(0.10, 0.40, "admin@corp.example")
    assert gov.decide(rej["entry_id"], False, "owner.b@corp.example", RATIONALE)["status"] == REJECTED
    assert gov.active().entry_id == prop["entry_id"]  # a rejection changes nothing
    for bad in [(0.8, 0.5), (0.0, 0.5), (0.2, 1.0)]:
        with pytest.raises(GovernanceError) as e:
            gov.propose_thresholds(*bad, "admin@corp.example")
        assert e.value.status == 422
    with pytest.raises(GovernanceError) as e:
        gov.propose_thresholds(0.20, 0.50, "admin@corp.example")
    assert e.value.status == 409  # same as production


def test_scoring_instances_pick_up_a_promotion_without_a_redeploy(engine, gov, bundle, prod_env):
    cand = gov.register_candidate(bundle.version, 0.35, 0.70, "ml-pipeline")
    gov.decide(cand["entry_id"], True, "owner.a@corp.example", RATIONALE)
    prod = production(engine, gov)
    assert prod.refresh_release() is True and prod.scorer.entry_id == bundle.version and prod.refresh_release() is False
    old_gate = prod.gate
    prop = gov.propose_thresholds(0.25, 0.60, "admin@corp.example")
    assert prod.refresh_release() is False  # a proposal is not a release
    gov.decide(prop["entry_id"], True, "owner.a@corp.example", RATIONALE)
    assert prod.refresh_release() is True and (prod.scorer.tau1, prod.scorer.tau2) == (0.25, 0.60) and prod.gate is not old_gate


def test_a_training_run_registers_a_candidate_and_never_promotes_itself_outside_dev(gov, world, tmp_path, prod_env):
    from p2p.ml.train import train
    with pytest.raises(RuntimeError, match="must register"):
        train(world / "warehouse.sqlite", tmp_path / "models-none")  # no registry: refused before any work is done
    card = train(world / "warehouse.sqlite", tmp_path / "models", registry=gov)
    entry = gov.entry(card["version"])
    assert entry["status"] == CANDIDATE and entry["created_by"] == "ml-pipeline" and entry["evidence"]["tier2_population"]["n"] > 0
    assert (tmp_path / "models" / card["version"] / "bundle.joblib").exists() and not (tmp_path / "models" / "current").exists()  # not live
    assert gov.active() is None
    with pytest.raises(GovernanceError) as e:
        gov.auto_promote_dev(card["version"])
    assert e.value.status == 403 and gov.active() is None


def test_dev_training_registers_and_promotes_itself_so_the_local_demo_works(tmp_path, world):
    from p2p.ml.train import train
    store = GovernanceStore(make_engine(f"sqlite:///{tmp_path}/gov.sqlite"))
    card = train(world / "warehouse.sqlite", tmp_path / "models", registry=store)
    assert (tmp_path / "models" / "current").read_text() == card["version"]
    e = store.entry(card["version"])
    assert e["status"] == PROMOTED and e["decided_by"] == "dev-auto-promote" and "ENV=dev" in e["rationale"]


# ── the operator API ──────────────────────────────────────────────────────────────────────────────────────────────────
@pytest.fixture()
def case_client(tmp_path, monkeypatch, bundle):
    monkeypatch.setenv("CASE_DB_URL", f"sqlite:///{tmp_path}/cases.sqlite")
    monkeypatch.setenv("AUDIT_URL", "http://127.0.0.1:1")
    monkeypatch.setenv("AUDIT_OUTBOX_INTERVAL_SEC", "3600")
    from p2p.services.case import app as case_app
    monkeypatch.setattr(case_app, "_production_model", lambda: (bundle.version, None))
    with TestClient(case_app.app) as c:
        c.gov = case_app.app.state.gov
        c.outbox = case_app.app.state.engine
        yield c


def as_(roles: str, who: str) -> dict:
    return {"x-operator-id": who, "x-operator-roles": roles}


def test_only_a_risk_owner_can_approve_and_the_decision_is_audited_in_the_same_transaction(case_client, bundle):
    c = case_client
    cand = c.gov.register_candidate(bundle.version, 0.35, 0.70, "ml-pipeline", {"auc_pr": 0.91})
    url = f"/v1/models/{cand['entry_id']}/approve"
    body = {"rationale": RATIONALE}
    for roles in ("analyst", "investigator", "approver", "auditor", "administrator"):
        assert c.post(url, json=body, headers=as_(roles, "someone@corp.example")).status_code == 403, roles
    assert c.gov.active() is None
    r = c.post(url, json={"rationale": "short"}, headers=as_("risk_owner", "owner@corp.example"))
    assert r.status_code == 422 or r.status_code == 422
    ok = c.post(url, json=body, headers=as_("risk_owner", "owner@corp.example"))
    assert ok.status_code == 200 and ok.json()["status"] == PROMOTED and ok.json()["decided_by"] == "owner@corp.example"
    assert c.gov.active().bundle_version == bundle.version
    import sqlalchemy as sa
    with c.outbox.connect() as cx:
        rows = cx.execute(sa.text("SELECT event_type, actor, record_id, payload FROM audit_outbox WHERE event_type LIKE 'MODEL_PROMOTION%'")).all()
    assert len(rows) == 1 and rows[0][0] == "MODEL_PROMOTION_APPROVED" and rows[0][1] == "owner@corp.example" and RATIONALE in rows[0][3] and "auc_pr" in rows[0][3]
    assert c.post(url, json=body, headers=as_("risk_owner", "other.owner@corp.example")).status_code == 409


def test_threshold_proposal_and_four_eyes_through_the_api(case_client, bundle):
    c = case_client
    first = c.gov.register_candidate(bundle.version, 0.35, 0.70, "ml-pipeline")
    assert c.post(f"/v1/models/{first['entry_id']}/approve", json={"rationale": RATIONALE}, headers=as_("risk_owner", "owner@corp.example")).status_code == 200
    assert c.post("/v1/models/thresholds", json={"tau1": 0.2, "tau2": 0.5, "rationale": "x"}, headers=as_("analyst", "a@corp.example")).status_code == 403
    p = c.post("/v1/models/thresholds", json={"tau1": 0.2, "tau2": 0.5, "rationale": "recalibration after Q3 review"}, headers=as_("risk_owner", "owner@corp.example"))
    assert p.status_code == 200 and p.json()["status"] == CANDIDATE
    eid = p.json()["entry_id"]
    assert c.post(f"/v1/models/{eid}/approve", json={"rationale": RATIONALE}, headers=as_("risk_owner", "owner@corp.example")).status_code == 403  # proposer ≠ approver
    assert c.post(f"/v1/models/{eid}/reject", json={"rationale": RATIONALE}, headers=as_("risk_owner", "owner@corp.example")).status_code == 403
    assert c.post(f"/v1/models/{eid}/approve", json={"rationale": RATIONALE}, headers=as_("risk_owner", "owner2@corp.example")).status_code == 200
    m = c.get("/v1/models", headers=as_("auditor", "aud@corp.example")).json()
    assert m["active"]["entry_id"] == eid and [e["status"] for e in m["entries"]].count(PROMOTED) == 1


def test_dashboard_shows_the_state_every_instance_applies(case_client, bundle):
    c = case_client
    assert c.get("/v1/drift", headers=as_("analyst", "a@corp.example")).json()["state"]["state"] == "UNEVALUATED"
    inject(c.gov, bundle, rows_for(bundle, 400, {"approver_concentration": 0.43}))
    evaluate(c.gov, bundle)
    d = c.get("/v1/drift", headers=as_("auditor", "aud@corp.example")).json()
    assert d["model_version"] == bundle.version and d["state"]["state"] == "SEVERE_DRIFT" and d["state"]["action"] == "AUTO_APPROVAL_DISABLED"
    assert d["evaluation"]["worst_feature"] == "approver_concentration" and d["evaluation"]["sample_size"] == 400 and d["history"][0]["state"] == "SEVERE_DRIFT"
    assert d["alerts"][0]["features"][0]["feature"] == "approver_concentration" and d["policy_version"].startswith("drift-policy-1+")


# ── the scoring service (production path) ───────────────────────────────────────────────────────────────────────────────
def test_scoring_service_enforces_drift_across_a_restart(tmp_path, monkeypatch, engine, bundle, pools, world):
    approve, block = pools
    monkeypatch.setenv("CASE_DB_URL", f"sqlite:///{tmp_path}/cases.sqlite")
    from p2p.services.scoring.app import app

    def wait_for_first_evaluation(store):
        for _ in range(100):
            if store.latest_evaluation(bundle.version):
                return
            time.sleep(0.05)
        pytest.fail("the startup evaluation did not run")
    with TestClient(app) as c:
        store: GovernanceStore = app.state.engine.governance
        wait_for_first_evaluation(store)  # the schedule ran on start-up: nothing to judge yet
        h = c.get("/health").json()
        assert h["drift"]["state"] == "INSUFFICIENT_DATA" and c.post("/v1/score", json={"invoice_id": approve[0]}).json()["route"] == "APPROVE"
        assert store.observation_count(bundle.version, 0, 4e9) == 1  # the production request recorded its vector
        inject(store, bundle, rows_for(bundle, 500, {"approver_concentration": 0.43}))
        ev = c.post("/v1/drift/evaluate").json()
        assert ev["state"] == "SEVERE_DRIFT"
        app.state.engine.gate._read_at = -1e18  # (this instance's cache would otherwise expire within DRIFT_STATE_TTL_SEC)
        res = c.post("/v1/score", json={"invoice_id": approve[1]}).json()
        assert res["route"] == "INVESTIGATE" and res["drift"]["route_overridden"] and res["drift"]["state"] == "SEVERE_DRIFT"
        assert c.post("/v1/score", json={"invoice_id": block[0]}).json()["route"] == "BLOCK"
        assert c.get("/v1/drift").json()["gate"]["state"] == "SEVERE_DRIFT"
    with TestClient(app) as c2:  # restart: a new engine, a new gate, an empty cache — the verdict is in the database
        assert c2.get("/health").json()["drift"]["state"] == "SEVERE_DRIFT"
        assert c2.post("/v1/score", json={"invoice_id": approve[2]}).json()["route"] == "INVESTIGATE"
        assert len(app.state.engine.governance.evaluations(bundle.version)) == 2  # start-up run + the on-demand one; no new run: the interval has not elapsed


def test_metrics_report_the_shared_state_from_every_instance(engine, bundle, gov, pools):
    from prometheus_client import generate_latest
    inject(gov, bundle, rows_for(bundle, 400, {"approver_concentration": 0.43}))
    evaluate(gov, bundle)
    prod = production(engine, gov)  # an instance that ran no evaluation itself
    prod.gate.state(force=True)
    text = generate_latest().decode()
    assert f'p2p_drift_status{{model_version="{bundle.version}",state="SEVERE_DRIFT"}} 1.0' in text
    assert f'p2p_drift_psi{{feature="approver_concentration",model_version="{bundle.version}"}} 0.4' in text or f'p2p_drift_psi{{model_version="{bundle.version}",feature="approver_concentration"}} 0.4' in text
    assert f'p2p_drift_sample_size{{model_version="{bundle.version}"}} 400.0' in text and "p2p_drift_last_evaluation_timestamp_seconds" in text
