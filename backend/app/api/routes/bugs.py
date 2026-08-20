from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, or_, select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.database import get_db
from app.models import BugReport, DuplicateLink, LocalizationResult, PatchCandidate, Project, TriageResult, User
from app.schemas import (
    BugCreate,
    BugDetail,
    BugSummary,
    DuplicateOut,
    LocalizationOut,
    PatchOut,
    PipelineRequest,
    PipelineResult,
    ProjectOut,
    QueuePage,
    TriageOut,
)
from app.services.pipeline import run_pipeline

router = APIRouter(tags=["bugs"])


@router.get("/projects", response_model=list[ProjectOut])
def list_projects(db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    return db.execute(select(Project).order_by(Project.id)).scalars().all()


@router.get("/bugs", response_model=QueuePage)
def list_bugs(
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
    status_filter: str | None = Query(default=None, alias="status"),
    severity: str | None = None,
    component: str | None = None,
    q: str | None = Query(default=None, max_length=200),
    project_id: int | None = None,
    hide_duplicates: bool = False,
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
):
    """The triage queue: priority-ordered, filterable. This is the hot query,
    which is why (project_id, status) and priority_score are indexed."""
    stmt = select(BugReport).outerjoin(TriageResult, TriageResult.bug_id == BugReport.id)
    if status_filter:
        stmt = stmt.where(BugReport.status == status_filter)
    if severity:
        stmt = stmt.where(TriageResult.pred_severity == severity)
    if component:
        stmt = stmt.where(TriageResult.pred_component == component)
    if project_id:
        stmt = stmt.where(BugReport.project_id == project_id)
    if hide_duplicates:
        # Fold the queue down to one row per defect. A report that points at an
        # earlier master is work the team has already got open somewhere else,
        # so showing it again is exactly the noise this project exists to remove.
        stmt = stmt.where(
            ~BugReport.id.in_(select(DuplicateLink.bug_id).where(DuplicateLink.confirmed.isnot(False)))
        )
    if q:
        like = f"%{q}%"
        stmt = stmt.where(or_(BugReport.title.ilike(like), BugReport.description.ilike(like)))

    total = db.execute(
        select(func.count()).select_from(stmt.subquery())
    ).scalar() or 0

    rows = db.execute(
        stmt.order_by(
            func.coalesce(TriageResult.priority_score, 0).desc(), BugReport.reported_at.desc()
        ).limit(limit).offset(offset)
    ).scalars().all()

    items = []
    for bug in rows:
        dup = db.execute(
            select(DuplicateLink)
            .where(DuplicateLink.bug_id == bug.id)
            .order_by(DuplicateLink.similarity.desc())
            .limit(1)
        ).scalar_one_or_none()
        patch_count = db.execute(
            select(func.count(PatchCandidate.id)).where(PatchCandidate.bug_id == bug.id)
        ).scalar() or 0
        t = bug.triage
        items.append(
            BugSummary(
                id=bug.id, title=bug.title, status=bug.status, reporter=bug.reporter,
                source_platform=bug.source_platform, reported_at=bug.reported_at,
                pred_severity=t.pred_severity if t else None,
                severity_conf=t.severity_conf if t else None,
                pred_component=t.pred_component if t else None,
                priority_score=t.priority_score if t else None,
                duplicate_of=dup.master_bug_id if dup else None,
                duplicate_similarity=round(dup.similarity, 4) if dup else None,
                patch_count=patch_count,
            )
        )
    return QueuePage(total=total, items=items)


def _detail(db: Session, bug: BugReport) -> BugDetail:
    dup_rows = db.execute(
        select(DuplicateLink, BugReport.title)
        .join(BugReport, BugReport.id == DuplicateLink.master_bug_id)
        .where(DuplicateLink.bug_id == bug.id)
        .order_by(DuplicateLink.similarity.desc())
    ).all()
    duplicates = [
        DuplicateOut(
            id=link.id, master_bug_id=link.master_bug_id, master_title=title,
            similarity=round(link.similarity, 4), method=link.method, confirmed=link.confirmed,
        )
        for link, title in dup_rows
    ]
    locs = db.execute(
        select(LocalizationResult)
        .where(LocalizationResult.bug_id == bug.id)
        .order_by(LocalizationResult.rank)
    ).scalars().all()
    patches = db.execute(
        select(PatchCandidate)
        .where(PatchCandidate.bug_id == bug.id)
        .order_by(PatchCandidate.rank)
    ).scalars().all()

    return BugDetail(
        id=bug.id, project_id=bug.project_id, title=bug.title, description=bug.description or "",
        stack_trace=bug.stack_trace, reporter=bug.reporter, source_platform=bug.source_platform,
        external_id=bug.external_id, status=bug.status, reported_at=bug.reported_at,
        true_severity=bug.true_severity, true_component=bug.true_component,
        true_fault_file=bug.true_fault_file,
        triage=TriageOut.model_validate(bug.triage) if bug.triage else None,
        duplicates=duplicates,
        localization=[LocalizationOut.model_validate(l) for l in locs],
        patches=[PatchOut.model_validate(p) for p in patches],
    )


@router.get("/bugs/{bug_id}", response_model=BugDetail)
def get_bug(bug_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    bug = db.get(BugReport, bug_id)
    if bug is None:
        raise HTTPException(status_code=404, detail="Bug not found")
    return _detail(db, bug)


@router.post("/bugs", response_model=PipelineResult, status_code=201)
def create_bug(
    payload: BugCreate, db: Session = Depends(get_db), _: User = Depends(get_current_user)
):
    """File a bug and run the whole pipeline on it. This is the demo entry point."""
    if db.get(Project, payload.project_id) is None:
        raise HTTPException(status_code=404, detail=f"Project {payload.project_id} does not exist")
    bug = BugReport(
        project_id=payload.project_id, title=payload.title, description=payload.description,
        stack_trace=payload.stack_trace, reporter=payload.reporter or "manual",
        source_platform=payload.source_platform, external_id=payload.external_id,
    )
    db.add(bug)
    db.commit()
    db.refresh(bug)
    return PipelineResult(**run_pipeline(db, bug, generate=True))


@router.post("/bugs/{bug_id}/pipeline", response_model=PipelineResult)
def rerun_pipeline(
    bug_id: int,
    payload: PipelineRequest = PipelineRequest(),
    db: Session = Depends(get_db),
    _: User = Depends(get_current_user),
):
    bug = db.get(BugReport, bug_id)
    if bug is None:
        raise HTTPException(status_code=404, detail="Bug not found")
    return PipelineResult(**run_pipeline(db, bug, generate=payload.generate_patches))
