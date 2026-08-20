"""Create the schema and load the corpora. Run this first.

    python scripts/seed_db.py                       # sample corpus
    python scripts/seed_db.py --dataset my.csv      # your own labelled CSV
    python scripts/seed_db.py --reset               # drop everything first
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import _bootstrap  # noqa: F401
from app.config import settings
from app.core.security import hash_password
from app.database import Base, SessionLocal, engine, init_db
from app.models import BugReport, HistoricalFix, Project, User
from app.services.ingestion.dataset_loader import load_csv

ROOT = Path(__file__).resolve().parents[1]

DEMO_USERS = [
    ("admin@fixgen.ai", "FixGen@2026", "Gangamma M", "admin"),
    ("engineer@fixgen.ai", "FixGen@2026", "Aastha Singh", "engineer"),
]


def seed_users(db) -> None:
    for email, password, name, role in DEMO_USERS:
        if db.query(User).filter(User.email == email).first():
            continue
        db.add(User(email=email, password_hash=hash_password(password), full_name=name, role=role))
    db.commit()
    print(f"users        : {db.query(User).count()} (login engineer@fixgen.ai / FixGen@2026)")


def seed_project(db) -> Project:
    project = db.query(Project).filter(Project.name == "calcx").first()
    if project is None:
        project = Project(
            name="calcx",
            repo_url="https://github.com/example/calcx",
            repo_path=str(settings.sandbox_repo),
            language="python",
            source_platform="dataset",
        )
        db.add(project)
        db.commit()
        db.refresh(project)
    print(f"project      : #{project.id} calcx -> {project.repo_path}")
    return project


def seed_bugs(db, project: Project, path: Path, limit: int | None) -> None:
    if db.query(BugReport).count():
        print(f"bug_reports  : {db.query(BugReport).count()} already present, skipping")
        return
    bugs = load_csv(path, limit)
    for nb in bugs:
        db.add(
            BugReport(
                project_id=project.id, external_id=nb.external_id,
                source_platform="dataset", title=nb.title[:490], description=nb.description,
                stack_trace=nb.stack_trace, reporter=nb.reporter, reported_at=nb.reported_at,
                true_severity=nb.true_severity, true_component=nb.true_component,
                true_fault_file=nb.true_fault_file, true_duplicate_of=nb.true_duplicate_of,
                status="new", raw_payload={"seed": True},
            )
        )
    db.commit()
    print(f"bug_reports  : {len(bugs)} loaded from {path.name}")


def seed_fixes(db, project: Project, path: Path) -> None:
    if db.query(HistoricalFix).count():
        print(f"historical_fixes: {db.query(HistoricalFix).count()} already present, skipping")
        return
    if not path.exists():
        print(f"historical_fixes: {path} missing — run scripts/make_sample_data.py")
        return
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    for row in rows:
        db.add(
            HistoricalFix(
                project_id=project.id, source=row.get("source", "dataset"),
                bug_description=row["bug_description"], root_cause=row.get("root_cause"),
                file_path=row.get("file_path"), code_before=row.get("code_before"),
                code_after=row.get("code_after"), diff=row["diff"],
                component=row.get("component"), template=row.get("template"),
                language=row.get("language", "python"),
            )
        )
    db.commit()
    print(f"historical_fixes: {len(rows)} loaded (this is the RAG corpus)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=str(ROOT / "data" / "bug_reports.csv"))
    ap.add_argument("--fixes", default=str(ROOT / "data" / "historical_fixes.csv"))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reset", action="store_true", help="drop every table first")
    args = ap.parse_args()

    if args.reset:
        Base.metadata.drop_all(bind=engine)
        for f in (settings.artifacts_dir / "indexes").glob("*"):
            f.unlink()
        print("dropped all tables and deleted the vector indexes")

    init_db()
    db = SessionLocal()
    try:
        seed_users(db)
        project = seed_project(db)
        seed_bugs(db, project, Path(args.dataset), args.limit)
        seed_fixes(db, project, Path(args.fixes))
    finally:
        db.close()
    print("\nnext: python scripts/train_models.py")


if __name__ == "__main__":
    main()
