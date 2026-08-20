"""Test fixtures.

Every test runs against a throwaway SQLite file, never the development database.
The app's `get_db` dependency is overridden so no test can reach data you care
about even if it tries.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.security import hash_password  # noqa: E402
from app.database import Base, get_db  # noqa: E402
from app.main import app  # noqa: E402
from app.models import HistoricalFix, Project, User  # noqa: E402


@pytest.fixture(scope="session")
def engine(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "test.db"
    engine = create_engine(f"sqlite:///{path}", connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return engine


@pytest.fixture()
def db(engine):
    Session = sessionmaker(bind=engine, expire_on_commit=False)
    session = Session()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture()
def client(db):
    app.dependency_overrides[get_db] = lambda: db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture()
def project(db):
    proj = db.query(Project).filter(Project.name == "calcx").first()
    if not proj:
        proj = Project(
            name="calcx",
            language="python",
            repo_path=str(ROOT / "sandbox_project"),
        )
        db.add(proj)
        db.commit()
    return proj


@pytest.fixture()
def user(db):
    existing = db.query(User).filter(User.email == "tester@fixgen.ai").first()
    if existing:
        return existing
    u = User(
        email="tester@fixgen.ai",
        password_hash=hash_password("TestPass@2026"),
        full_name="Test Engineer",
        role="engineer",
    )
    db.add(u)
    db.commit()
    return u


@pytest.fixture()
def auth(client, user):
    """Authorization header for a logged-in engineer."""
    resp = client.post(
        "/api/auth/login", json={"email": user.email, "password": "TestPass@2026"}
    )
    assert resp.status_code == 200, resp.text
    return {"Authorization": f"Bearer {resp.json()['access_token']}"}


@pytest.fixture()
def fix_corpus(db):
    """A tiny RAG corpus so retrieval has something to find."""
    if db.query(HistoricalFix).count():
        return
    db.add_all(
        [
            HistoricalFix(
                bug_description="mean crashes with ZeroDivisionError when the list is empty",
                root_cause="no guard for an empty sequence before dividing by len()",
                file_path="calcx/stats.py",
                diff="--- a/calcx/stats.py\n+++ b/calcx/stats.py\n@@\n+    if not values:\n+        return 0.0\n",
                source="seed",
            ),
            HistoricalFix(
                bug_description="cache lookup raises KeyError instead of returning the default",
                root_cause="missing key not handled",
                file_path="calcx/cache.py",
                diff="--- a/calcx/cache.py\n+++ b/calcx/cache.py\n@@\n+    if key not in self._store:\n+        return default\n",
                source="seed",
            ),
        ]
    )
    db.commit()


@pytest.fixture()
def seeded_bugs(db, project):
    """A handful of reports so queue and feedback tests have something to act on."""
    from app.models import BugReport

    existing = db.query(BugReport).all()
    if existing:
        return [b.id for b in existing]

    rows = [
        ("Export crashes when the series is empty", "ZeroDivisionError in the rollup"),
        ("Cache returns KeyError instead of the default", "lookup of a missing key"),
        ("Formatter dies on a null value from upstream", "TypeError on None"),
    ]
    bugs = [
        BugReport(project_id=project.id, title=t, description=d, source_platform="dataset")
        for t, d in rows
    ]
    db.add_all(bugs)
    db.commit()
    return [b.id for b in bugs]
