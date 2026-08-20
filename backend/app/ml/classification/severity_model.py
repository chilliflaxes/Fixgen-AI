"""Layer 1d — severity and component classification (inference side).

Two backends again:

  roberta : a fine-tuned roberta-base classification head, produced by
            scripts/train_models.py --roberta. Loaded from ml-artifacts.
  sklearn : TF-IDF -> calibrated LinearSVC, produced by the same script.
            This is also the M15 baseline the report promises, so it is not a
            throwaway: it is the number RoBERTa has to beat.

Both expose predict() returning a full probability distribution, because the
priority ranker consumes the confidence, not just the argmax.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

from app.config import settings

log = logging.getLogger(__name__)

SEVERITY_CLASSES = ["Blocker", "Critical", "Major", "Minor", "Trivial"]


class SklearnClassifier:
    """TF-IDF + calibrated LinearSVC. Trains in seconds, runs anywhere."""

    backend = "tfidf_linearsvc"

    def __init__(self, model=None, classes: list[str] | None = None, version: str = "untrained"):
        self.model = model
        self.classes = classes or []
        self.version = version

    @classmethod
    def load(cls, path: Path):
        import joblib  # noqa: PLC0415

        if not path.exists():
            return cls()
        blob = joblib.load(path)
        return cls(blob["model"], list(blob["classes"]), blob.get("version", "v1"))

    @property
    def ready(self) -> bool:
        return self.model is not None

    def predict(self, text: str) -> tuple[str | None, float, dict[str, float]]:
        if not self.ready:
            return None, 0.0, {}
        probs = self.model.predict_proba([text])[0]
        dist = {c: round(float(p), 4) for c, p in zip(self.classes, probs)}
        best = max(dist, key=dist.get)
        return best, dist[best], dist

    def predict_topk(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        _, _, dist = self.predict(text)
        return sorted(dist.items(), key=lambda kv: -kv[1])[:k]


class RobertaClassifier:
    """Fine-tuned transformer head. Same interface as SklearnClassifier."""

    backend = "roberta"

    def __init__(self, model_dir: Path):
        import torch  # noqa: PLC0415
        from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.model = AutoModelForSequenceClassification.from_pretrained(str(model_dir))
        self.model.eval()
        labels = json.loads((model_dir / "labels.json").read_text())
        self.classes = labels["classes"]
        self.version = labels.get("version", "roberta-v1")

    @property
    def ready(self) -> bool:
        return True

    def predict(self, text: str) -> tuple[str | None, float, dict[str, float]]:
        batch = self.tokenizer(
            text or " ", truncation=True, max_length=512, return_tensors="pt"
        )
        with self.torch.no_grad():
            logits = self.model(**batch).logits[0]
        probs = self.torch.softmax(logits, dim=-1).tolist()
        dist = {c: round(float(p), 4) for c, p in zip(self.classes, probs)}
        best = max(dist, key=dist.get)
        return best, dist[best], dist

    def predict_topk(self, text: str, k: int = 3) -> list[tuple[str, float]]:
        _, _, dist = self.predict(text)
        return sorted(dist.items(), key=lambda kv: -kv[1])[:k]


def load_classifier(kind: str):
    """kind is 'severity' or 'component'."""
    models_dir = settings.artifacts_dir / "models"
    roberta_dir = models_dir / f"{kind}_roberta"
    if settings.classifier_backend in ("auto", "roberta") and (roberta_dir / "labels.json").exists():
        try:
            clf = RobertaClassifier(roberta_dir)
            log.info("%s classifier: fine-tuned RoBERTa (%s)", kind, clf.version)
            return clf
        except Exception as exc:
            log.warning("RoBERTa %s classifier failed to load (%s); using sklearn", kind, exc)
    clf = SklearnClassifier.load(models_dir / f"{kind}_sklearn.joblib")
    log.info("%s classifier: %s (%s)", kind, clf.backend, clf.version)
    return clf
