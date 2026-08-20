"""ML-layer tests: the invariants that make the numbers trustworthy."""
from __future__ import annotations

import numpy as np
import pytest

from app.ml.duplicates.knn_detector import sweep_threshold
from app.ml.embeddings.encoder import LiteEncoder
from app.ml.embeddings.vector_store import VectorIndex
from app.ml.localization.propagation import localize
from app.ml.ranking.features import FEATURE_NAMES, build_features, heuristic_score
from app.ml.ranking.ltr_model import ndcg_at_k


@pytest.fixture(scope="module")
def encoder():
    enc = LiteEncoder()
    enc.fit(
        [
            "mean crashes on an empty list",
            "division by zero in the evaluator",
            "cache lookup raises KeyError",
            "formatter fails on a null value",
            "index out of range in the series helper",
            "the export job times out under load",
        ]
    )
    return enc


def test_encoded_vectors_are_unit_length(encoder):
    """Cosine similarity is computed as a dot product everywhere in the codebase.
    That is only correct if the vectors are normalised."""
    vec = encoder.encode_one("mean crashes on an empty list")
    assert float(np.linalg.norm(vec)) == pytest.approx(1.0, abs=1e-4)


def test_similar_text_scores_higher_than_unrelated_text(encoder):
    query = encoder.encode_one("crash when computing the mean of an empty list")
    near = encoder.encode_one("mean crashes on an empty list")
    far = encoder.encode_one("the export job times out under load")
    assert float(query @ near) > float(query @ far)


def test_index_refuses_vectors_from_a_different_encoder(encoder, tmp_path):
    """Mixing encoders inside one index is the classic silent RAG failure: every
    similarity becomes noise and nothing raises. The signature check is the
    guard, so it must actually fire."""
    vec = encoder.encode_one("a bug")
    index = VectorIndex("probe", dim=vec.shape[0], signature=encoder.signature())
    index.add([1], np.array([vec]))
    index.save(tmp_path)

    # Loading under a different encoder must yield an EMPTY index, never the
    # stale vectors. Empty means "no neighbours found", which is visibly wrong;
    # stale vectors would mean "these are your neighbours", which is invisibly
    # wrong and would quietly poison every duplicate and retrieval result.
    mismatched = VectorIndex.load("probe", tmp_path, dim=vec.shape[0], signature="other-encoder:v9")
    assert mismatched.size == 0

    matching = VectorIndex.load("probe", tmp_path, dim=vec.shape[0], signature=encoder.signature())
    assert matching.size == 1


def test_threshold_sweep_trades_precision_for_recall_monotonically():
    """Raising the bar must never increase recall. If it does, the sweep is wrong
    and the chosen threshold is meaningless."""
    pairs = [(0.95, 1), (0.82, 1), (0.71, 1), (0.66, 0), (0.40, 0)]
    rows = sweep_threshold(pairs, grid=[0.4, 0.6, 0.7, 0.8, 0.9])
    recalls = [r["recall"] for r in rows]
    assert recalls == sorted(recalls, reverse=True)


def test_ranking_features_are_named_and_scored_consistently():
    common = dict(
        component_criticality=0.5, distinct_reporters=1, description_length=200,
        component_defect_rate=0.2, reported_at=None, reopen_count=0,
    )
    urgent = build_features(severity="Blocker", severity_conf=0.9, cluster_size=5, has_stack_trace=True, **common)
    trivial = build_features(severity="Trivial", severity_conf=0.9, cluster_size=0, has_stack_trace=False, **common)
    assert len(urgent) == len(FEATURE_NAMES) == 10
    assert heuristic_score(urgent) > heuristic_score(trivial)


def test_ndcg_rewards_putting_the_right_item_first():
    assert ndcg_at_k([3, 2, 1, 0], k=4) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 2, 3], k=4) < ndcg_at_k([3, 2, 1, 0], k=4)


def test_propagation_walks_backwards_from_the_crash_to_the_caller():
    """A crash inside a callee is the case the graph exists for. Seeding on the
    callee must surface its caller, not just the file that happened to throw."""
    import networkx as nx

    g = nx.DiGraph()
    g.add_node("pkg.caller:run", file_path="pkg/caller.py", name="run")
    g.add_node("pkg.helper:convert", file_path="pkg/helper.py", name="convert")
    g.add_edge("pkg.caller:run", "pkg.helper:convert", edge_type="calls")

    frames = [{"node_key": "pkg.helper:convert", "file": "helper.py", "line": 3, "depth": 0}]
    ranked = localize(g, frames=frames, top_k=5)
    files = [r["file_path"] for r in ranked]
    assert "pkg/caller.py" in files, "the caller must be reachable from the crash site"
