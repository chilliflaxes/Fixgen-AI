"""Build the two FAISS indexes and the HDBSCAN cluster labels.

Run AFTER train_models.py: fitting the lite encoder changes its signature, and
an index built with a different encoder than the one serving queries returns
noise. The signature is stored alongside each index and checked on load.
"""
from __future__ import annotations

import argparse

import numpy as np

import _bootstrap  # noqa: F401
from app.database import SessionLocal, init_db
from app.ml.duplicates.cluster import cluster_corpus
from app.ml.embeddings.vector_store import VectorIndex
from app.ml.preprocessing.cleaner import preprocess
from app.ml.registry import ML
from app.models import BugReport, HistoricalFix, TriageResult


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-clustering", action="store_true")
    args = ap.parse_args()

    init_db()
    db = SessionLocal()
    try:
        signature = ML.text_encoder.signature()
        print(f"encoder      : {signature}")

        # ---------------------------------------------------------- bug_index
        bugs = db.query(BugReport).all()
        texts = [preprocess(b.title, b.description, b.stack_trace)["text_for_embedding"] for b in bugs]
        vectors = ML.text_encoder.encode(texts)
        bug_index = VectorIndex("bug_index", vectors.shape[1], signature)
        bug_index.add([b.id for b in bugs], vectors)
        bug_index.save(ML.index_dir)
        print(f"bug_index    : {bug_index.size} vectors, dim={vectors.shape[1]}")

        # ---------------------------------------------------------- fix_index
        fixes = db.query(HistoricalFix).all()
        fix_texts = [f"{f.bug_description} {f.root_cause or ''}" for f in fixes]
        fix_vectors = (
            ML.text_encoder.encode(fix_texts) if fixes else np.zeros((0, vectors.shape[1]), "float32")
        )
        fix_index = VectorIndex("fix_index", vectors.shape[1], signature)
        fix_index.add([f.id for f in fixes], fix_vectors)
        for f, _ in zip(fixes, range(len(fixes))):
            f.embedding_ref = f.id
        fix_index.save(ML.index_dir)
        print(f"fix_index    : {fix_index.size} vectors (the RAG corpus)")

        # ------------------------------------------------------- HDBSCAN pass
        if not args.skip_clustering and len(bugs) > 10:
            labels = cluster_corpus([b.id for b in bugs], vectors, min_cluster_size=2)
            existing = {t.bug_id: t for t in db.query(TriageResult).all()}
            for bug_id, label in labels.items():
                row = existing.get(bug_id)
                if row is None:
                    row = TriageResult(bug_id=bug_id)
                    db.add(row)
                row.cluster_id = label
            n_clusters = len({v for v in labels.values() if v >= 0})
            noise = sum(1 for v in labels.values() if v < 0)
            print(
                f"clustering   : {n_clusters} clusters, {noise} noise points "
                f"({noise / len(labels):.0%} unique bugs)"
            )
        db.commit()
        ML.reset()
    finally:
        db.close()
    print("\nnext: uvicorn app.main:app --reload  (from backend/)")


if __name__ == "__main__":
    main()
