from __future__ import annotations

import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import settings
from app.core.deps import get_current_user
from app.database import get_db
from app.models import BugReport, Project, User
from app.schemas import DatasetIngestRequest, GitHubIngestRequest, IngestResult
from app.services.ingestion.dataset_loader import load_csv
from app.services.ingestion.github_client import GitHubError, fetch_issues
from app.services.ingestion.normalizer import NormalisedBug, from_github

router = APIRouter(prefix="/ingest", tags=["ingestion"])
log = logging.getLogger(__name__)


def _upsert(db: Session, project_id: int, bugs: list[NormalisedBug]) -> tuple[int, int]:
    """Idempotent on (source_platform, external_id): re-polling GitHub must not
    create duplicate rows. That uniqueness constraint is the whole trick."""
    inserted = skipped = 0
    for nb in bugs:
        exists = db.execute(
            select(BugReport.id).where(
                BugReport.source_platform == nb.source_platform,
                BugReport.external_id == nb.external_id,
            )
        ).scalar_one_or_none()
        if exists:
            skipped += 1
            continue
        db.add(
            BugReport(
                project_id=project_id, external_id=nb.external_id,
                source_platform=nb.source_platform, title=nb.title[:490],
                description=nb.description, stack_trace=nb.stack_trace,
                reporter=nb.reporter, raw_payload=nb.raw_payload,
                reported_at=nb.reported_at, true_severity=nb.true_severity,
                true_component=nb.true_component, true_fault_file=nb.true_fault_file,
                true_duplicate_of=nb.true_duplicate_of, status="new",
            )
        )
        inserted += 1
    db.commit()
    return inserted, skipped


@router.post("/github", response_model=IngestResult)
def ingest_github(
    payload: GitHubIngestRequest, db: Session = Depends(get_db), _: User = Depends(get_current_user)
):
    if db.get(Project, payload.project_id) is None:
        raise HTTPException(status_code=404, detail="Project not found")
    try:
        issues = fetch_issues(payload.repo, payload.limit, payload.state)
    except GitHubError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"GitHub request failed: {exc}") from exc

    inserted, skipped = _upsert(db, payload.project_id, [from_github(i) for i in issues])
    return IngestResult(
        fetched=len(issues), inserted=inserted, skipped_existing=skipped,
        source=f"github:{payload.repo}",
    )


@router.post("/dataset", response_model=IngestResult)
def ingest_dataset(
    payload: DatasetIngestRequest, db: Session = Depends(get_db), _: User = Depends(get_current_user)
):
    path = payload.path or str(settings.data_dir / "bug_reports.csv")
    try:
        bugs = load_csv(path, payload.limit)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    inserted, skipped = _upsert(db, payload.project_id, bugs)
    return IngestResult(
        fetched=len(bugs), inserted=inserted, skipped_existing=skipped, source=f"dataset:{path}"
    )
