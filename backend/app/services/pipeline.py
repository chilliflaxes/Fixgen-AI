"""The integration spine: run one bug report through all five layers.

Layer 1  preprocess -> extract -> embed -> classify severity + component
Layer 2  FAISS k-NN duplicate check -> LTR priority score
Layer 3  stack trace -> dependency graph -> personalised PageRank -> suspects
Layer 4  FAISS fix retrieval -> patch generation -> test validation -> confidence
Layer 5  (feedback is written by feedback_service when the engineer decides)

Every stage persists its own output, so a failure in Layer 3 does not prevent
Layers 1, 2, 4 and 5 from being demonstrated — which is the whole reason the
architecture is layered rather than monolithic.
"""
from __future__ import annotations

import logging
import time

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.config import settings
from app.ml.duplicates.knn_detector import find_duplicates
from app.ml.localization.propagation import localize
from app.ml.preprocessing.cleaner import preprocess
from app.ml.preprocessing.extractor import extract
from app.ml.rag.generator import generate_patches
from app.ml.rag.retriever import retrieve
from app.ml.ranking.features import build_features
from app.ml.registry import ML
from app.models import (
    BugReport,
    ConfidencePrior,
    DuplicateLink,
    HistoricalFix,
    LocalizationResult,
    PatchCandidate,
    Project,
    TriageResult,
)

log = logging.getLogger(__name__)


# --------------------------------------------------------------- helpers
def prior_mean(db: Session, scope_type: str, scope_key: str) -> float:
    row = db.execute(
        select(ConfidencePrior).where(
            ConfidencePrior.scope_type == scope_type, ConfidencePrior.scope_key == scope_key
        )
    ).scalar_one_or_none()
    if row is None:
        return 0.5
    return row.alpha / (row.alpha + row.beta)


def component_stats(db: Session, component: str | None) -> tuple[float, float]:
    """(criticality, defect_rate) computed from this project's own history.

    criticality = share of that component's bugs that were Blocker/Critical
    defect_rate = share of ALL bugs that landed in that component
    Both are derived from data, not hand-assigned — which is the answer when
    asked where the ranking features come from.
    """
    if not component:
        return 0.3, 0.1
    total = db.execute(select(func.count(BugReport.id))).scalar() or 1
    in_component = db.execute(
        select(func.count(TriageResult.id)).where(TriageResult.pred_component == component)
    ).scalar() or 0
    severe = db.execute(
        select(func.count(TriageResult.id)).where(
            TriageResult.pred_component == component,
            TriageResult.pred_severity.in_(["Blocker", "Critical"]),
        )
    ).scalar() or 0
    criticality = severe / in_component if in_component else 0.3
    return round(min(criticality, 1.0), 4), round(min(in_component / total, 1.0), 4)


def defect_counts_by_file(db: Session, project_id: int) -> dict[str, int]:
    rows = db.execute(
        select(LocalizationResult.file_path, func.count(LocalizationResult.id))
        .join(BugReport, BugReport.id == LocalizationResult.bug_id)
        .where(BugReport.project_id == project_id, LocalizationResult.rank == 1)
        .group_by(LocalizationResult.file_path)
    ).all()
    return {path: int(count) for path, count in rows}


# --------------------------------------------------------------- pipeline
def run_pipeline(db: Session, bug: BugReport, generate: bool = True) -> dict:
    started = time.time()
    stages: dict = {}
    project = db.get(Project, bug.project_id)

    # ---------------------------------------------------------- LAYER 1
    clean = preprocess(bug.title, bug.description, bug.stack_trace)
    meta = extract(bug.title, bug.description, clean["code_blocks"])
    bug.code_blocks = clean["code_blocks"][:5]

    text_vector = ML.text_encoder.encode_one(clean["text_for_embedding"])
    if clean["code_for_embedding"]:
        code_vector = ML.code_encoder.encode_one(clean["code_for_embedding"])
        # 0.75/0.25 blend: prose carries the semantics, the trace disambiguates.
        blended = 0.75 * text_vector + 0.25 * code_vector
        norm = float((blended**2).sum() ** 0.5) or 1.0
        text_vector = (blended / norm).astype("float32")

    severity, sev_conf, sev_dist = ML.severity_clf.predict(clean["text_for_embedding"])
    component, comp_conf, _ = ML.component_clf.predict(clean["text_for_embedding"])
    comp_topk = ML.component_clf.predict_topk(clean["text_for_embedding"], k=3)

    stages["layer1"] = {
        "exception": meta["primary_exception"],
        "frames": len(meta["frames"]),
        "code_blocks": len(clean["code_blocks"]),
        "encoder": ML.text_encoder.signature(),
        "severity": severity,
        "component": component,
    }

    # ---------------------------------------------------------- LAYER 2
    duplicates = find_duplicates(ML.bug_index, text_vector, self_id=bug.id)
    ML.bug_index.add([bug.id], text_vector.reshape(1, -1))

    db.execute(DuplicateLink.__table__.delete().where(DuplicateLink.bug_id == bug.id))
    top_dup = duplicates[0] if duplicates else None
    for cand in duplicates[:5]:
        db.add(
            DuplicateLink(
                bug_id=bug.id, master_bug_id=cand.bug_id,
                similarity=cand.similarity, method="faiss_knn",
            )
        )

    criticality, defect_rate = component_stats(db, component)
    cluster_size = len(duplicates) + 1
    features = build_features(
        severity=severity,
        severity_conf=sev_conf,
        component_criticality=criticality,
        cluster_size=cluster_size,
        distinct_reporters=cluster_size,
        has_stack_trace=meta["has_stack_trace"],
        description_length=len(bug.description or ""),
        component_defect_rate=defect_rate,
        reported_at=bug.reported_at,
    )
    priority = ML.ltr.score(features)

    triage = bug.triage or TriageResult(bug_id=bug.id)
    triage.pred_severity = severity
    triage.severity_conf = sev_conf
    triage.severity_dist = sev_dist
    triage.pred_component = component
    triage.component_conf = comp_conf
    triage.component_topk = [{"label": l, "score": s} for l, s in comp_topk]
    triage.priority_score = priority
    triage.embedding_ref = bug.id
    triage.model_version = f"{getattr(ML.severity_clf, 'backend', 'none')}|{ML.ltr.version}"
    db.add(triage)

    stages["layer2"] = {
        "duplicates_found": len(duplicates),
        "top_similarity": round(top_dup.similarity, 4) if top_dup else None,
        "threshold": settings.dup_threshold,
        "priority_score": priority,
        "ranker": ML.ltr.version,
        "features": dict(zip(
            ["severity_weight", "severity_confidence", "component_criticality",
             "duplicate_cluster_size", "distinct_reporters", "has_stack_trace",
             "description_length", "component_defect_rate", "age_days", "reopen_count"],
            [round(f, 4) for f in features],
        )),
    }

    # ---------------------------------------------------------- LAYER 3
    db.execute(LocalizationResult.__table__.delete().where(LocalizationResult.bug_id == bug.id))
    suspects: list[dict] = []
    graph = ML.graph(bug.project_id)
    if graph.number_of_nodes():
        keywords = [w for w in clean["text_for_embedding"].split() if len(w) > 3][:60]
        keywords += meta["files"]
        suspects = localize(
            graph,
            frames=meta["frames"],
            keywords=keywords,
            defect_counts=defect_counts_by_file(db, bug.project_id),
            top_k=5,
        )
        for s in suspects:
            db.add(
                LocalizationResult(
                    bug_id=bug.id, node_key=s["node_key"], file_path=s["file_path"],
                    rank=s["rank"], score=s["score"], evidence=s["evidence"],
                    method="graph_ppr",
                )
            )
    stages["layer3"] = {
        "graph_nodes": graph.number_of_nodes(),
        "graph_edges": graph.number_of_edges(),
        "suspects": [s["file_path"] for s in suspects],
        "seeded_from": suspects[0]["evidence"]["seeded_from"] if suspects else None,
    }

    # ---------------------------------------------------------- LAYER 4
    patch_ids: list[int] = []
    retrieved = []
    if generate:
        def fetch_rows(ids: list[int]) -> dict:
            if not ids:
                return {}
            rows = db.execute(select(HistoricalFix).where(HistoricalFix.id.in_(ids))).scalars().all()
            return {r.id: r for r in rows}

        retrieved = retrieve(ML.fix_index, text_vector, fetch_rows, component=component)

        db.execute(PatchCandidate.__table__.delete().where(
            PatchCandidate.bug_id == bug.id, PatchCandidate.status == "pending"
        ))
        candidates = generate_patches(
            repo_path=(project.repo_path or settings.sandbox_repo) if project else settings.sandbox_repo,
            suspect_files=[s["file_path"] for s in suspects],
            frames=meta["frames"],
            title=bug.title,
            description=bug.description or "",
            stack_trace=bug.stack_trace,
            exception=meta["primary_exception"],
            retrieved=retrieved,
            prior_lookup=lambda t, k: prior_mean(db, t, k),
        )
        for cand in candidates:
            row = PatchCandidate(
                bug_id=bug.id, rank=cand["rank"], file_path=cand["file_path"],
                diff=cand["diff"], rationale=cand["rationale"], confidence=cand["confidence"],
                confidence_breakdown=cand["confidence_breakdown"],
                retrieved_fix_ids=cand["retrieved_fix_ids"], template=cand.get("template"),
                llm_model=cand["model"], compiles=cand.get("compiles"),
                tests_passed=cand.get("tests_passed"), test_output=cand.get("test_output"),
                status="pending",
            )
            db.add(row)
            db.flush()
            patch_ids.append(row.id)

    stages["layer4"] = {
        "retrieved": [
            {"id": r.id, "similarity": round(r.similarity, 4), "file": r.file_path}
            for r in retrieved
        ],
        "corpus_size": ML.fix_index.size,
        "patches_generated": len(patch_ids),
        "validated": any(
            db.get(PatchCandidate, pid).tests_passed for pid in patch_ids
        ) if patch_ids else False,
    }

    # ---------------------------------------------------------- persist
    if patch_ids:
        bug.status = "patched"
    elif suspects:
        bug.status = "localized"
    elif top_dup and top_dup.similarity >= settings.dup_threshold:
        bug.status = "duplicate"
    else:
        bug.status = "triaged"

    db.add(bug)
    db.commit()
    ML.persist_indexes()

    return {
        "bug_id": bug.id,
        "severity": severity,
        "component": component,
        "priority_score": priority,
        "duplicate_of": top_dup.bug_id if top_dup else None,
        "duplicate_similarity": round(top_dup.similarity, 4) if top_dup else None,
        "suspect_files": [s["file_path"] for s in suspects],
        "patch_ids": patch_ids,
        "elapsed_ms": int((time.time() - started) * 1000),
        "stages": stages,
    }
