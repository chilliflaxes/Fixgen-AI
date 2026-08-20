"""Layer 2b — corpus-wide duplicate structure via HDBSCAN.

k-NN answers 'is this new report a duplicate of something?'. Clustering answers
'which families of duplicates exist across the whole corpus?' — that is what
lets you link 14 reports to one master instead of chaining pairs.

HDBSCAN is used rather than K-means for two reasons that come up in every viva:
it infers the number of clusters (we do not know how many distinct defects
exist — that is the thing being discovered), and it labels genuine one-offs as
noise (-1) instead of forcing them into an unrelated group.
"""
from __future__ import annotations

import logging

import numpy as np

log = logging.getLogger(__name__)


def reduce_dims(vectors: np.ndarray, n_components: int = 30) -> np.ndarray:
    """Density-based clustering degrades in high dimensions. UMAP is the
    standard pre-step; TruncatedSVD is the dependency-free equivalent."""
    if vectors.shape[1] <= n_components or vectors.shape[0] <= n_components + 1:
        return vectors
    try:
        import umap  # noqa: PLC0415

        return umap.UMAP(
            n_components=n_components, metric="cosine", random_state=42
        ).fit_transform(vectors)
    except Exception:
        from sklearn.decomposition import TruncatedSVD  # noqa: PLC0415

        return TruncatedSVD(n_components=n_components, random_state=42).fit_transform(vectors)


def cluster_corpus(
    ids: list[int], vectors: np.ndarray, min_cluster_size: int = 2
) -> dict[int, int]:
    """Return {bug_id: cluster_label}. -1 means noise (a unique bug)."""
    if len(ids) < min_cluster_size * 2:
        return {i: -1 for i in ids}

    reduced = reduce_dims(vectors)
    labels = None
    try:
        import hdbscan  # noqa: PLC0415

        labels = hdbscan.HDBSCAN(
            min_cluster_size=min_cluster_size, min_samples=1, metric="euclidean"
        ).fit_predict(reduced)
    except Exception:
        try:
            from sklearn.cluster import HDBSCAN  # noqa: PLC0415  (sklearn >= 1.3)

            labels = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=1).fit_predict(reduced)
        except Exception as exc:
            log.warning("HDBSCAN unavailable (%s); falling back to agglomerative", exc)
            from sklearn.cluster import AgglomerativeClustering  # noqa: PLC0415

            labels = AgglomerativeClustering(
                n_clusters=None, distance_threshold=0.6, metric="cosine", linkage="average"
            ).fit_predict(vectors)

    return {int(i): int(l) for i, l in zip(ids, labels)}


def cluster_quality(pred: dict[int, int], truth: dict[int, int]) -> dict:
    """ARI / homogeneity / completeness against known duplicate groups."""
    from sklearn.metrics import (  # noqa: PLC0415
        adjusted_rand_score,
        completeness_score,
        homogeneity_score,
    )

    common = [k for k in pred if k in truth]
    if len(common) < 2:
        return {"adjusted_rand_index": 0.0, "homogeneity": 0.0, "completeness": 0.0, "n": 0}
    # HDBSCAN marks unique bugs as noise (-1). Scoring every noise point as one
    # giant cluster would be wrong: "this bug is unique" is a correct answer, and
    # in the ground truth each unique bug IS its own singleton group. So each
    # noise point becomes its own label before scoring.
    y_pred, next_label = [], max(pred.values(), default=0) + 1
    for k in common:
        if pred[k] < 0:
            y_pred.append(next_label)
            next_label += 1
        else:
            y_pred.append(pred[k])
    y_true = [truth[k] for k in common]
    return {
        "adjusted_rand_index": round(float(adjusted_rand_score(y_true, y_pred)), 4),
        "homogeneity": round(float(homogeneity_score(y_true, y_pred)), 4),
        "completeness": round(float(completeness_score(y_true, y_pred)), 4),
        "n": len(common),
        "noise_points": sum(1 for k in common if pred[k] < 0),
    }
