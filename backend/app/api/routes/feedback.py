from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.deps import get_current_user
from app.database import get_db
from app.models import FeedbackEvent, PatchCandidate, User
from app.schemas import FeedbackCreate, FeedbackOut, PatchOut
from app.services.feedback_service import record_feedback

router = APIRouter(tags=["feedback"])


@router.post("/feedback", response_model=FeedbackOut)
def submit_feedback(
    payload: FeedbackCreate,
    db: Session = Depends(get_db),
    user: User = Depends(get_current_user),
):
    """Every accept / edit / reject lands here. This closes the loop."""
    try:
        return FeedbackOut(**record_feedback(db, user, payload))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/patches/{patch_id}", response_model=PatchOut)
def get_patch(patch_id: int, db: Session = Depends(get_db), _: User = Depends(get_current_user)):
    patch = db.get(PatchCandidate, patch_id)
    if patch is None:
        raise HTTPException(status_code=404, detail="Patch not found")
    return patch


@router.get("/feedback/recent")
def recent_feedback(
    limit: int = 20, db: Session = Depends(get_db), _: User = Depends(get_current_user)
):
    rows = db.execute(
        select(FeedbackEvent).order_by(FeedbackEvent.created_at.desc()).limit(limit)
    ).scalars().all()
    return [
        {
            "id": r.id, "bug_id": r.bug_id, "target_type": r.target_type,
            "action": r.action, "corrected_value": r.corrected_value,
            "created_at": r.created_at,
        }
        for r in rows
    ]
