"""Layer 2a — duplicate detection by k-NN over the bug index.

Pairwise, online, and cheap: a new report is embedded once and compared against
every past report through FAISS. Anything above the tuned threshold becomes a
candidate duplicate link that a human confirms or rejects.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import settings


@dataclass
class DuplicateCandidate:
    bug_id: int
    similarity: float

    def as_dict(self) -> dict:
        return {"bug_id": self.bug_id, "similarity": round(self.similarity, 4)}


def find_duplicates(
    index, vector: np.ndarray, self_id: int | None = None,
    k: int | None = None, threshold: float | None = None,
) -> list[DuplicateCandidate]:
    k = k or settings.dup_search_k
    threshold = settings.dup_threshold if threshold is None else threshold
    exclude = {self_id} if self_id is not None else None
    hits = index.search(vector, k=k, exclude=exclude)
    return [DuplicateCandidate(bug_id=i, similarity=s) for i, s in hits if s >= threshold]


def sweep_threshold(pairs: list[tuple[float, int]], grid: list[float] | None = None) -> list[dict]:
    """pairs = [(similarity, is_true_duplicate), ...].

    Produces the precision/recall curve used to pick `dup_threshold`. This is
    the plot to show when asked 'how did you choose 0.80?'.
    """
    grid = grid or [round(x, 2) for x in np.arange(0.30, 0.96, 0.02)]
    out = []
    total_pos = sum(label for _, label in pairs) or 1
    for t in grid:
        tp = sum(1 for s, l in pairs if s >= t and l == 1)
        fp = sum(1 for s, l in pairs if s >= t and l == 0)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / total_pos
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        out.append(
            {"threshold": t, "precision": round(precision, 4),
             "recall": round(recall, 4), "f1": round(f1, 4), "tp": tp, "fp": fp}
        )
    return out
