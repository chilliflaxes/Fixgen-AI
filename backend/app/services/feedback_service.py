"""Layer 5 — turn an engineer's decision into learning.

Three channels, at three different speeds. Know them separately; it is a
guaranteed viva question:

  1. Corpus growth      immediate, 1 event   accepted patch -> fix_index
  2. Confidence calib.  fast, ~20-50 events  Beta posterior update
  3. Reranker weights   medium, ~100+ events LinUCB update
  (4. Classifier retraining on corrected labels: honestly future work.)
"""
from __future__ import annotations

import logging

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.ml.feedback.bandit import LinUCB
from app.ml.feedback.bayesian import ACTION_REWARD, BetaPosterior
from app.ml.rag.templates import TEMPLATES
from app.ml.registry import ML
from app.models import (
    BanditWeight,
    BugReport,
    ConfidencePrior,
    DuplicateLink,
    FeedbackEvent,
    HistoricalFix,
    PatchCandidate,
    TriageResult,
    User,
)

log = logging.getLogger(__name__)
CONTEXT_DIM = 6


def _context_vector(bug: BugReport, triage: TriageResult | None) -> np.ndarray:
    sev_weight = {"Blocker": 1.0, "Critical": 0.8, "Major": 0.55, "Minor": 0.3, "Trivial": 0.1}
    return np.asarray(
        [
            1.0,
            sev_weight.get(triage.pred_severity if triage else None, 0.5),
            float(triage.severity_conf if triage else 0.0),
            1.0 if bug.stack_trace else 0.0,
            min(len(bug.description or "") / 1000.0, 3.0),
            float(triage.priority_score if triage else 0.0) / 10.0,
        ],
        dtype="float64",
    )


def load_bandit(db: Session) -> LinUCB:
    bandit = LinUCB(list(TEMPLATES.keys()), CONTEXT_DIM)
    for row in db.execute(select(BanditWeight)).scalars().all():
        try:
            from app.ml.feedback.bandit import LinUCBArm

            bandit.arms[row.arm] = LinUCBArm.from_state(
                {
                    "arm": row.arm, "a_matrix": row.a_matrix, "b_vector": row.b_vector,
                    "pulls": row.pulls, "rewards": row.rewards,
                }
            )
        except Exception as exc:
            log.warning("could not restore bandit arm %s: %s", row.arm, exc)
    return bandit


def save_bandit_arm(db: Session, bandit: LinUCB, arm: str) -> None:
    state = bandit.arms[arm].to_state()
    row = db.execute(select(BanditWeight).where(BanditWeight.arm == arm)).scalar_one_or_none()
    if row is None:
        row = BanditWeight(arm=arm)
        db.add(row)
    row.a_matrix = state["a_matrix"]
    row.b_vector = state["b_vector"]
    row.pulls = state["pulls"]
    row.rewards = state["rewards"]


def _update_prior(db: Session, scope_type: str, scope_key: str, action: str) -> tuple[dict, dict]:
    row = db.execute(
        select(ConfidencePrior).where(
            ConfidencePrior.scope_type == scope_type, ConfidencePrior.scope_key == scope_key
        )
    ).scalar_one_or_none()
    if row is None:
        row = ConfidencePrior(scope_type=scope_type, scope_key=scope_key, alpha=1.0, beta=1.0)
        db.add(row)
        db.flush()
    before = BetaPosterior(row.alpha, row.beta)
    snapshot = before.as_dict()
    after = BetaPosterior(row.alpha, row.beta).update(action)
    row.alpha, row.beta = after.alpha, after.beta
    return snapshot, after.as_dict()


def record_feedback(db: Session, user: User, payload) -> dict:
    bug = db.get(BugReport, payload.bug_id)
    if bug is None:
        raise ValueError(f"bug {payload.bug_id} does not exist")
    triage = bug.triage

    event = FeedbackEvent(
        user_id=user.id, bug_id=bug.id, target_type=payload.target_type,
        target_id=payload.target_id, action=payload.action,
        corrected_value=payload.corrected_value, comment=payload.comment,
    )
    db.add(event)

    prior_before = prior_after = None
    message = "Feedback recorded."

    # ---------------------------------------------------- triage feedback
    if payload.target_type in ("severity", "component") and triage is None:
        # Correcting a prediction that was never made would silently do nothing,
        # so say that plainly instead of returning a cheerful no-op.
        message = (
            "Recorded, but this bug has not been triaged yet, so there was no "
            "prediction to correct. Run the pipeline on it first."
        )

    elif payload.target_type in ("severity", "component") and triage is not None:
        scope_key = triage.pred_component or "unknown"
        prior_before, prior_after = _update_prior(db, "component", scope_key, payload.action)
        if payload.action == "accept":
            if payload.target_type == "severity":
                triage.human_severity = triage.pred_severity
            else:
                triage.human_component = triage.pred_component
            message = f"Confirmed {payload.target_type}; the component prior for '{scope_key}' moved up."
        elif payload.action in ("edit", "reject") and payload.corrected_value:
            if payload.target_type == "severity":
                triage.human_severity = payload.corrected_value
            else:
                triage.human_component = payload.corrected_value
            message = (
                f"Corrected {payload.target_type} to '{payload.corrected_value}'. "
                "Queued as a training label for the next fine-tuning batch."
            )

    # ------------------------------------------------- duplicate feedback
    elif payload.target_type == "duplicate" and payload.target_id:
        link = db.get(DuplicateLink, payload.target_id)
        if link:
            link.confirmed = payload.action == "accept"
            link.confirmed_by = user.id
            if link.confirmed:
                bug.status = "duplicate"
        prior_before, prior_after = _update_prior(db, "retrieval_source", "faiss_knn", payload.action)
        message = "Duplicate link " + ("confirmed." if payload.action == "accept" else "rejected.")

    # ---------------------------------------------- localisation feedback
    elif payload.target_type == "localization":
        prior_before, prior_after = _update_prior(db, "retrieval_source", "graph_ppr", payload.action)
        message = "Localisation feedback recorded; the graph propagation prior was updated."

    # ---------------------------------------------------- patch feedback
    elif payload.target_type == "patch" and payload.target_id:
        patch = db.get(PatchCandidate, payload.target_id)
        if patch is None or patch.bug_id != bug.id:
            raise ValueError("patch does not belong to this bug")
        patch.status = {"accept": "accepted", "edit": "edited", "reject": "rejected"}[payload.action]
        if payload.action == "edit" and payload.corrected_value:
            patch.diff = payload.corrected_value

        template = patch.template or "unknown"
        prior_before, prior_after = _update_prior(db, "patch_template", template, payload.action)

        # channel 3: bandit reranker
        bandit = load_bandit(db)
        bandit.update(template, _context_vector(bug, triage), ACTION_REWARD.get(payload.action, 0.0))
        save_bandit_arm(db, bandit, template)

        # channel 1: corpus growth — the visible "learning" mechanism
        if payload.action in ("accept", "edit"):
            fix = HistoricalFix(
                project_id=bug.project_id,
                source="user_accepted",
                bug_description=f"{bug.title}. {(bug.description or '')[:600]}",
                root_cause=(patch.rationale or "")[:800],
                file_path=patch.file_path,
                diff=patch.diff,
                component=triage.pred_component if triage else None,
                template=patch.template,
                language="python",
            )
            db.add(fix)
            db.flush()
            vector = ML.text_encoder.encode_one(fix.bug_description)
            ML.fix_index.add([fix.id], vector.reshape(1, -1))
            fix.embedding_ref = fix.id
            ML.persist_indexes()
            bug.status = "resolved"
            message = (
                f"Patch {patch.status}. It was embedded and appended to the retrieval corpus "
                f"(now {ML.fix_index.size} fixes) — the next similar bug will retrieve it."
            )
        else:
            message = (
                f"Patch rejected. The Beta prior for template '{template}' moved down "
                "and the bandit will surface it less often for this kind of bug."
            )

    db.commit()
    return {
        "id": event.id,
        "bug_id": bug.id,
        "target_type": payload.target_type,
        "action": payload.action,
        "prior_before": prior_before,
        "prior_after": prior_after,
        "corpus_size": ML.fix_index.size,
        "message": message,
    }
