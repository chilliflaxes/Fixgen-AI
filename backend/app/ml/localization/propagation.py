"""Layer 3b — probabilistic fault propagation.

A stack trace tells you where the program DIED, not where it went wrong. The bad
value was usually produced upstream. So: put probability mass on the frames that
appear in the trace, then propagate it BACKWARDS along call edges (towards the
callers) and weight the result by each node's historical defect rate.

The propagation is personalised PageRank on the reversed call graph. It is
well-known, cheap, explainable, and easy to defend — as opposed to an opaque
learned propagation nobody can interrogate in a viva.
"""
from __future__ import annotations

from collections import defaultdict

import networkx as nx


def _match_frames(graph: nx.DiGraph, frames: list[dict]) -> dict[str, float]:
    """Map extracted stack frames onto graph nodes. Exact key first, then a
    function-name match, then a filename match — decreasing confidence."""
    seeds: dict[str, float] = {}
    node_names = defaultdict(list)
    node_files = defaultdict(list)
    for key, data in graph.nodes(data=True):
        node_names[data.get("name", "")].append(key)
        node_files[data.get("file_path", "").split("/")[-1]].append(key)

    for frame in frames:
        depth_weight = 1.0 / (1.0 + 0.5 * frame.get("depth", 0))
        key = frame.get("node_key", "")
        if key in graph:
            seeds[key] = seeds.get(key, 0.0) + 1.0 * depth_weight
            continue
        func = key.split(":")[-1].split("#")[-1].split(".")[-1]
        if func in node_names:
            for candidate in node_names[func]:
                seeds[candidate] = seeds.get(candidate, 0.0) + 0.7 * depth_weight
            continue
        fname = frame.get("file", "")
        if fname in node_files:
            for candidate in node_files[fname]:
                seeds[candidate] = seeds.get(candidate, 0.0) + 0.3 * depth_weight
    return seeds


def _keyword_seeds(graph: nx.DiGraph, keywords: list[str]) -> dict[str, float]:
    """No stack trace? Seed from words in the report that match symbol names.
    Weaker signal, and the confidence returned reflects that."""
    seeds: dict[str, float] = {}
    kws = {k.lower() for k in keywords if len(k) > 3}
    for key, data in graph.nodes(data=True):
        name = str(data.get("name", "")).lower()
        path = str(data.get("file_path", "")).lower()
        score = 0.0
        for kw in kws:
            if kw == name:
                score += 1.0
            elif kw in name or name in kw:
                score += 0.5
            elif kw in path:
                score += 0.25
        if score:
            seeds[key] = score
    return seeds


def localize(
    graph: nx.DiGraph,
    frames: list[dict],
    keywords: list[str] | None = None,
    defect_counts: dict[str, int] | None = None,
    top_k: int = 5,
    alpha: float = 0.85,
) -> list[dict]:
    """Return the top-k suspect FILES with scores and an evidence trail."""
    if graph.number_of_nodes() == 0:
        return []

    seeds = _match_frames(graph, frames or [])
    seed_kind = "stack_trace"
    if not seeds:
        seeds = _keyword_seeds(graph, keywords or [])
        seed_kind = "keywords"
    if not seeds:
        return []

    total = sum(seeds.values()) or 1.0
    personalization = {n: 0.0 for n in graph.nodes()}
    for key, weight in seeds.items():
        personalization[key] = weight / total

    # Reverse the graph so mass flows from the crash site towards its callers.
    reversed_graph = graph.reverse(copy=False)
    try:
        ranks = nx.pagerank(
            reversed_graph, alpha=alpha, personalization=personalization, max_iter=200, tol=1e-8
        )
    except nx.PowerIterationFailedConvergence:
        ranks = personalization

    defect_counts = defect_counts or {}
    file_scores: dict[str, float] = defaultdict(float)
    file_nodes: dict[str, list[tuple[str, float]]] = defaultdict(list)

    for node_key, rank in ranks.items():
        if rank <= 0:
            continue
        data = graph.nodes[node_key]
        path = data.get("file_path", "unknown")
        defect_boost = 1.0 + 0.25 * min(defect_counts.get(path, 0), 8)
        weighted = rank * defect_boost
        file_scores[path] += weighted
        file_nodes[path].append((node_key, weighted))

    total_score = sum(file_scores.values()) or 1.0
    ranked = sorted(file_scores.items(), key=lambda kv: -kv[1])[:top_k]

    results = []
    for rank_i, (path, score) in enumerate(ranked, start=1):
        contributors = sorted(file_nodes[path], key=lambda kv: -kv[1])[:3]
        in_trace = [k for k in seeds if graph.nodes[k].get("file_path") == path]
        results.append(
            {
                "rank": rank_i,
                "file_path": path,
                "node_key": contributors[0][0] if contributors else path,
                "score": round(score / total_score, 4),
                "evidence": {
                    "seeded_from": seed_kind,
                    "appears_in_trace": bool(in_trace),
                    "trace_nodes": in_trace[:3],
                    "top_symbols": [k for k, _ in contributors],
                    "historical_defects": defect_counts.get(path, 0),
                },
            }
        )
    return results
