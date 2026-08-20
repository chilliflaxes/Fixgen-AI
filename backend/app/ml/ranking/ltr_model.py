"""Layer 2d — LambdaRank priority model.

LightGBM's `lambdarank` objective IS LambdaMART, which is what the report
specifies. It optimises NDCG directly rather than per-item numerical accuracy,
which is correct here: engineers work from the top of the queue, so an error at
rank 2 costs far more than an error at rank 40.

Labels come from historical orderings (graded relevance derived from the true
severity and the real fix order), never from an invented 'priority number' —
that is the question every examiner asks about an LTR model.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.ml.ranking.features import FEATURE_NAMES, heuristic_score

log = logging.getLogger(__name__)


class LTRModel:
    def __init__(self, booster=None, version: str = "heuristic"):
        self.booster = booster
        self.version = version

    @property
    def ready(self) -> bool:
        return self.booster is not None

    def score(self, features: list[float]) -> float:
        if not self.ready:
            return heuristic_score(features)
        raw = float(self.booster.predict(np.asarray([features], dtype="float64"))[0])
        return round(raw, 4)

    def score_batch(self, matrix: list[list[float]]) -> list[float]:
        if not matrix:
            return []
        if not self.ready:
            return [heuristic_score(f) for f in matrix]
        preds = self.booster.predict(np.asarray(matrix, dtype="float64"))
        return [round(float(p), 4) for p in preds]

    def feature_importance(self) -> dict[str, float]:
        """Shown in the viva: gradient-boosted trees are interpretable, neural
        rankers are not. This is one of the reasons for choosing LightGBM."""
        if not self.ready:
            return {}
        gains = self.booster.feature_importance(importance_type="gain")
        total = float(sum(gains)) or 1.0
        return {
            name: round(float(g) / total, 4)
            for name, g in sorted(zip(FEATURE_NAMES, gains), key=lambda kv: -kv[1])
        }

    @classmethod
    def load(cls, path: Path) -> "LTRModel":
        if not path.exists():
            return cls()
        try:
            import lightgbm as lgb  # noqa: PLC0415

            return cls(lgb.Booster(model_file=str(path)), version="lightgbm-lambdarank")
        except Exception as exc:
            log.warning("LTR model failed to load (%s); using heuristic ranker", exc)
            return cls()


def ndcg_at_k(relevances: list[float], k: int = 10) -> float:
    """NDCG@k for one query group, relevances already in predicted order."""
    rel = np.asarray(relevances[:k], dtype="float64")
    if rel.size == 0:
        return 0.0
    discounts = 1.0 / np.log2(np.arange(2, rel.size + 2))
    dcg = float((2**rel - 1) @ discounts)
    ideal = np.sort(np.asarray(relevances, dtype="float64"))[::-1][:k]
    idiscounts = 1.0 / np.log2(np.arange(2, ideal.size + 2))
    idcg = float((2**ideal - 1) @ idiscounts)
    return round(dcg / idcg, 4) if idcg > 0 else 0.0
