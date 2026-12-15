"""Shared fixtures: a small deterministic synthetic world (warehouse + trained model + RAG index) built once per test session."""
from __future__ import annotations

import os
from pathlib import Path

import pytest

from p2p.common.config import reset_settings_cache


@pytest.fixture(scope="session")
def world(tmp_path_factory) -> Path:
    data = tmp_path_factory.mktemp("p2p-data")
    os.environ["DATA_DIR"] = str(data)
    reset_settings_cache()
    from p2p.data.synthetic import build_world, write_world
    from p2p.ml.train import train
    from p2p.rag.index import HybridIndex

    wh = write_world(build_world(seed=5, n_vendors=110), data)
    train(wh.path, data / "models")
    HybridIndex.build(wh.documents()).save(data / "rag")
    # module-level caches must not leak between sessions
    import p2p.rag.index as rag
    rag._cached = None
    return data


@pytest.fixture(scope="session")
def wh(world):
    from p2p.data.repository import Warehouse
    return Warehouse(world / "warehouse.sqlite", readonly=True)


@pytest.fixture(scope="session")
def labels(world):
    from p2p.data.repository import LabelStore
    return LabelStore(world / "warehouse.sqlite", readonly=True).labels()


@pytest.fixture(scope="session")
def by_type(labels):
    out: dict[str, list[str]] = {}
    for iid, (_, kind) in labels.items():
        out.setdefault(kind, []).append(iid)
    return out


@pytest.fixture(scope="session")
def engine(world):
    from p2p.services.scoring.engine import ScoringEngine
    return ScoringEngine()


# ── PostgreSQL (the supported Cloud SQL backend) ──────────────────────────────────────────────────────────────────────
class PostgresServer:
    """A throw-away PostgreSQL cluster (or an external server named by P2P_TEST_POSTGRES_URL) handing out empty databases."""

    def __init__(self, admin_url: str, stop=None):
        self.admin_url, self._stop, self._n = admin_url, stop, 0

    def new_db(self) -> str:
        import sqlalchemy as sa
        self._n += 1
        name = f"p2p_{os.getpid()}_{self._n}"
        eng = sa.create_engine(self.admin_url, isolation_level="AUTOCOMMIT")
        with eng.connect() as c:
            c.execute(sa.text(f'CREATE DATABASE "{name}"'))
        eng.dispose()
        return sa.make_url(self.admin_url).set(database=name).render_as_string(hide_password=False)


@pytest.fixture(scope="session")
def postgres():
    """Session-wide PostgreSQL. Uses P2P_TEST_POSTGRES_URL if set, otherwise boots a temporary local cluster from the distribution's postgres binaries; skips if neither."""
    import glob
    import shutil
    import socket
    import subprocess

    pytest.importorskip("psycopg")
    if url := os.getenv("P2P_TEST_POSTGRES_URL"):
        yield PostgresServer(url)
        return
    bins = sorted(glob.glob("/usr/lib/postgresql/*/bin"), reverse=True)
    if not bins and not shutil.which("initdb"):
        pytest.skip("no PostgreSQL available (set P2P_TEST_POSTGRES_URL or install postgresql)")
    b = bins[0] if bins else os.path.dirname(shutil.which("initdb"))
    import tempfile
    from pathlib import Path
    root = Path(tempfile.mkdtemp(prefix="p2p-pg-"))  # its own world-traversable directory: pytest's tmp dirs are private to the invoking user
    as_user = []
    if os.geteuid() == 0:  # postgres refuses to run as root
        import pwd
        try:
            pwd.getpwnam("postgres")
        except KeyError:
            pytest.skip("running as root and no 'postgres' user to run the server as")
        as_user = ["runuser", "-u", "postgres", "--"]
        os.chmod(root, 0o755)
        shutil.chown(root, "postgres")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    data = root / "data"

    def run(*a, **kw):
        return subprocess.run([*as_user, *a], check=True, capture_output=True, text=True, **kw)

    try:
        run(f"{b}/initdb", "-D", str(data), "-A", "trust", "-U", "p2p", "-E", "UTF8", "--locale=C.UTF-8")
        run(f"{b}/pg_ctl", "-D", str(data), "-o", f"-p {port} -k {root} -c listen_addresses=127.0.0.1 -c fsync=off -c synchronous_commit=off -c max_connections=300",
            "-l", str(root / "log"), "-w", "start")
    except (subprocess.CalledProcessError, OSError) as exc:
        pytest.skip(f"could not start a local PostgreSQL: {getattr(exc, 'stderr', exc)}")
    srv = PostgresServer(f"postgresql+psycopg://p2p@127.0.0.1:{port}/postgres")
    yield srv
    subprocess.run([*as_user, f"{b}/pg_ctl", "-D", str(data), "-m", "immediate", "stop"], capture_output=True)
    shutil.rmtree(root, ignore_errors=True)
