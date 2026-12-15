"""Issue #5 acceptance, against PostgreSQL and the real 10-service stack plus two EXTRA gateway replicas (three gateway processes sharing one database):

  * 50 concurrent requests for one invoice, spread over the three gateways → exactly one decision, one case, one investigation job, one dossier, one audit block each;
  * the process running an investigation is SIGKILLed mid-flight → another replica resumes the job and the case still gets exactly one dossier;
  * replays return the same decision plus the *current* job status.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest
import sqlalchemy as sa

from p2p.common.config import reset_settings_cache

pytestmark = pytest.mark.e2e
TOKEN = "e2e-ha-secret"
PORTS = (8100, 8101, 8102, 8103, 8201, 8202, 8203, 8300, 8301, 8302, 8110, 8111)
GATEWAYS = ("http://127.0.0.1:8100", "http://127.0.0.1:8110", "http://127.0.0.1:8111")
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def _busy(p: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", p)) == 0


@pytest.fixture(scope="module")
def ha(world, postgres, tmp_path_factory):
    if any(_busy(p) for p in PORTS):
        pytest.skip("a local stack is already running on the service ports (run `python -m p2p.stack down`)")
    dec_url, case_url = postgres.new_db(), postgres.new_db()
    env = {"SERVICE_TOKEN": TOKEN, "DECISION_DB_URL": dec_url, "CASE_DB_URL": case_url, "INVESTIGATION_LEASE_SEC": "5", "INVESTIGATION_POLL_SEC": "0.5",
           "INVESTIGATION_BACKOFF_SEC": "0.5", "IDEMPOTENCY_WAIT_SEC": "60", "AUDIT_OUTBOX_INTERVAL_SEC": "1"}
    old = {k: os.environ.get(k) for k in env}
    os.environ.update(env)
    reset_settings_cache()
    from p2p import stack as st
    extras = []

    def teardown():
        for p in extras:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        st.down()
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
        reset_settings_cache()

    if st.up(timeout=180) != 0:
        teardown()
        pytest.fail("stack failed to become healthy")
    for port in (8110, 8111):
        log = open(st.run_dir() / f"gateway-{port}.log", "w")
        extras.append(subprocess.Popen([sys.executable, "-m", "p2p.serve", "gateway", "--host", "127.0.0.1", "--port", str(port)], stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, "SERVICE_NAME": "gateway"}, start_new_session=True))
    for port in (8110, 8111):
        for _ in range(300):
            try:
                if httpx.get(f"http://127.0.0.1:{port}/health", timeout=1).status_code == 200:
                    break
            except httpx.HTTPError:
                time.sleep(0.2)
        else:
            teardown()
            pytest.fail(f"extra gateway {port} did not start")
    pids = {"http://127.0.0.1:8100": int((st.run_dir() / "gateway.pid").read_text()), "http://127.0.0.1:8110": extras[0].pid, "http://127.0.0.1:8111": extras[1].pid}
    engine = sa.create_engine(dec_url)
    yield {"pids": pids, "engine": engine, "investigator": int((st.run_dir() / "investigator.pid").read_text())}
    engine.dispose()
    teardown()


def sql(ha, q, **kw):
    with ha["engine"].connect() as c:
        return c.execute(sa.text(q), kw).all()


def job(ha, case_id):
    r = sql(ha, "SELECT state, attempts, owner FROM investigation_jobs WHERE case_id=:c", c=case_id)
    return r[0] if r else None


def wait(pred, timeout=90, every=0.25):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if (v := pred()):
            return v
        time.sleep(every)
    return None


def chain(record_id):
    return httpx.get(f"http://127.0.0.1:8103/v1/entries?limit=1000&record_id={record_id}", headers=AUTH).json()


def pick(engine, by_type, kind, skip=()):
    return next(i for i in by_type[kind] if i not in skip and engine.score(i).route.value != "APPROVE")


def test_fifty_concurrent_requests_across_three_gateways_create_exactly_one_of_everything(ha, engine, by_type):
    iid = pick(engine, by_type, "COLLUSION")
    hs = {"Authorization": f"Bearer {TOKEN}"}

    def call(i):
        r = httpx.post(f"{GATEWAYS[i % 3]}/v1/evaluate", json={"invoice_id": iid}, headers=hs, timeout=120)
        return r.status_code, r.json()

    with ThreadPoolExecutor(50) as ex:
        res = list(ex.map(call, range(50)))
    assert {code for code, _ in res} == {200}, [b for c, b in res if c != 200][:2]
    bodies = [b for _, b in res]
    assert len({b["idempotency_key"] for b in bodies}) == 1 and len({b["case_id"] for b in bodies}) == 1 and len({b["final_action"] for b in bodies}) == 1
    case_id = bodies[0]["case_id"]
    assert sql(ha, "SELECT COUNT(*) FROM invoice_requests WHERE invoice_id=:i", i=iid)[0][0] == 1
    assert sql(ha, "SELECT COUNT(*) FROM investigation_jobs WHERE invoice_id=:i", i=iid)[0][0] == 1
    cases = [c for c in httpx.get("http://127.0.0.1:8102/v1/cases?limit=500", headers=AUTH).json() if c["invoice_id"] == iid]
    assert len(cases) == 1 and cases[0]["case_id"] == case_id  # one case, however many raced
    assert wait(lambda: (job(ha, case_id) or ("",))[0] == "SUCCEEDED"), job(ha, case_id)  # one investigation job ran to completion on some replica
    assert httpx.get(f"http://127.0.0.1:8102/v1/cases/{case_id}", headers=AUTH).json()["dossier"]
    assert len([b for b in chain(case_id) if b["event_type"] == "CASE_DOSSIER_COMPILED"]) == 1
    assert len([b for b in chain(iid) if b["event_type"].startswith("DECISION_")]) == 1
    assert sql(ha, "SELECT attempts FROM investigation_jobs WHERE case_id=:c", c=case_id)[0][0] == 1  # not run twice by different replicas
    # replays on every replica: same decision, and the live job status
    for g in GATEWAYS:
        again = httpx.post(f"{g}/v1/evaluate", json={"invoice_id": iid}, headers=hs, timeout=60).json()
        assert again["idempotency_key"] == bodies[0]["idempotency_key"] and again["case_id"] == case_id and again["investigation"]["state"] == "SUCCEEDED"
        assert httpx.get(f"{g}/v1/decisions/{iid}", headers=hs).json()["investigation"]["state"] == "SUCCEEDED"
    assert httpx.get("http://127.0.0.1:8103/v1/verify", headers=AUTH).json()["valid"]


def test_an_instance_killed_mid_investigation_is_recovered_by_another_replica(ha, engine, by_type):
    iid = pick(engine, by_type, "SHELL_VENDOR", skip=())
    os.kill(ha["investigator"], signal.SIGSTOP)  # freeze Tier 3 so the job is guaranteed to be in flight when we kill its owner
    try:
        r = httpx.post(f"{GATEWAYS[1]}/v1/evaluate", json={"invoice_id": iid}, headers=AUTH, timeout=60)
        assert r.status_code == 200, r.text
        case_id = r.json()["case_id"]
        running = wait(lambda: (j := job(ha, case_id)) and j[0] == "RUNNING" and j, timeout=30)
        assert running, job(ha, case_id)
        owner_pid = next(p for p in ha["pids"].values() if f"-{p}-" in running[2])
        os.killpg(owner_pid, signal.SIGKILL)  # the replica holding the job dies, no clean shutdown
        assert job(ha, case_id)[0] == "RUNNING"  # nothing ran its cleanup: only the lease protects the job
    finally:
        os.kill(ha["investigator"], signal.SIGCONT)
    done = wait(lambda: (j := job(ha, case_id)) and j[0] == "SUCCEEDED" and j, timeout=120)
    assert done, job(ha, case_id)
    assert done[1] >= 2  # a second attempt, by a surviving replica
    survivor = next(g for g, p in ha["pids"].items() if p != owner_pid)
    d = httpx.get(f"{survivor}/v1/decisions/{iid}", headers=AUTH).json()
    assert d["investigation"]["state"] == "SUCCEEDED" and d["case_id"] == case_id
    c = httpx.get(f"http://127.0.0.1:8102/v1/cases/{case_id}", headers=AUTH).json()
    assert c["dossier"] and c["status"] == "PENDING_REVIEW"
    assert len([b for b in chain(case_id) if b["event_type"] == "CASE_DOSSIER_COMPILED"]) == 1  # no duplicate dossier / audit event
    assert len([b for b in chain(iid) if b["event_type"].startswith("DECISION_")]) == 1
