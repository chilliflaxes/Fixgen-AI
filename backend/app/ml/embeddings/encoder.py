"""Layer 1c — text and code encoders.

Two backends, one interface:

  transformer : sentence-transformers/all-MiniLM-L6-v2 (384-d) for prose,
                microsoft/codebert-base (768-d, mean-pooled, projected to 384)
                for stack traces. This is what the report specifies.
  lite        : TF-IDF -> TruncatedSVD(384), fitted on the project's own corpus.
                No torch, no model download, no GPU. Used automatically when
                sentence-transformers is not installed so the demo always runs.

Whichever backend is active, EVERY vector in a given index must come from the
same encoder. Mixing encoders is the classic RAG bug: the vectors live in
different spaces and similarity search returns noise. `signature()` is written
into the index metadata so a mismatch is detected instead of silently ruining
retrieval.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.config import settings

log = logging.getLogger(__name__)
DIM = 384


def _l2(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (mat / norms).astype("float32")


class BaseEncoder:
    name = "base"

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def encode_one(self, text: str) -> np.ndarray:
        return self.encode([text])[0]

    def signature(self) -> str:
        return f"{self.name}:{DIM}"


class TransformerEncoder(BaseEncoder):
    name = "minilm"

    def __init__(self, model_name: str = settings.embedding_model):
        from sentence_transformers import SentenceTransformer  # noqa: PLC0415

        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = self.model.encode(
            [t or " " for t in texts],
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype="float32")

    def signature(self) -> str:
        return f"st:{self.model_name}:{self.model.get_sentence_embedding_dimension()}"


class LiteEncoder(BaseEncoder):
    """TF-IDF + SVD. Deterministic, CPU-only, and genuinely good at lexical
    near-duplicates. Falls back to a fit-free hashing encoder until fitted."""

    name = "lite"

    def __init__(self) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer  # noqa: PLC0415

        self.fitted = False
        self.vectorizer = None
        self.svd = None
        self._hasher = HashingVectorizer(
            n_features=DIM,
            alternate_sign=False,
            norm="l2",
            ngram_range=(1, 2),
            stop_words="english",
        )

    def fit(self, corpus: list[str]) -> "LiteEncoder":
        from sklearn.decomposition import TruncatedSVD  # noqa: PLC0415
        from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415

        corpus = [c for c in corpus if c and c.strip()]
        if len(corpus) < 50:
            log.warning("LiteEncoder.fit: only %d docs, staying on hashing backend", len(corpus))
            return self
        self.vectorizer = TfidfVectorizer(
            max_features=40000, ngram_range=(1, 2), min_df=2, sublinear_tf=True,
            stop_words="english",
        )
        matrix = self.vectorizer.fit_transform(corpus)
        n_comp = min(DIM, matrix.shape[1] - 1, max(2, len(corpus) - 1))
        self.svd = TruncatedSVD(n_components=n_comp, random_state=42)
        self.svd.fit(matrix)
        self.fitted = True
        log.info("LiteEncoder fitted on %d docs -> %d dims", len(corpus), n_comp)
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        texts = [t if (t and t.strip()) else "empty" for t in texts]
        if not self.fitted:
            return _l2(np.asarray(self._hasher.transform(texts).todense(), dtype="float32"))
        reduced = self.svd.transform(self.vectorizer.transform(texts))
        out = np.zeros((len(texts), DIM), dtype="float32")
        out[:, : reduced.shape[1]] = reduced
        return _l2(out)

    def signature(self) -> str:
        return f"lite:{'tfidf-svd' if self.fitted else 'hashing'}:{DIM}"

    def save(self, path: Path) -> None:
        import joblib  # noqa: PLC0415

        if self.fitted:
            joblib.dump({"vectorizer": self.vectorizer, "svd": self.svd}, path)

    @classmethod
    def load(cls, path: Path) -> "LiteEncoder":
        import joblib  # noqa: PLC0415

        enc = cls()
        if path.exists():
            blob = joblib.load(path)
            enc.vectorizer, enc.svd, enc.fitted = blob["vectorizer"], blob["svd"], True
        return enc


class CodeEncoder(BaseEncoder):
    """CodeBERT mean-pooled to 768-d, then truncated/padded to 384 so both
    encoders share an index dimension. Falls back to the lite encoder."""

    name = "codebert"

    def __init__(self, fallback: BaseEncoder):
        self.fallback = fallback
        self.model = None
        self.tokenizer = None
        if settings.encoder_backend in ("auto", "transformer"):
            try:
                import torch  # noqa: PLC0415,F401
                from transformers import AutoModel, AutoTokenizer  # noqa: PLC0415

                self.tokenizer = AutoTokenizer.from_pretrained(settings.code_model)
                self.model = AutoModel.from_pretrained(settings.code_model)
                self.model.eval()
            except Exception as exc:  # pragma: no cover - depends on environment
                log.info("CodeBERT unavailable (%s); using fallback encoder for code", exc)

    def encode(self, texts: list[str]) -> np.ndarray:
        if self.model is None:
            return self.fallback.encode(texts)
        import torch  # noqa: PLC0415

        batch = self.tokenizer(
            [t or " " for t in texts], padding=True, truncation=True,
            max_length=512, return_tensors="pt",
        )
        with torch.no_grad():
            hidden = self.model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).float()
        pooled = (hidden * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
        vecs = pooled.numpy().astype("float32")
        out = np.zeros((len(texts), DIM), dtype="float32")
        out[:, :DIM] = vecs[:, :DIM]
        return _l2(out)

    def signature(self) -> str:
        return "codebert:384" if self.model is not None else self.fallback.signature()


def build_text_encoder() -> BaseEncoder:
    """Pick the text encoder according to settings.encoder_backend."""
    want = settings.encoder_backend
    if want in ("auto", "transformer"):
        try:
            enc = TransformerEncoder()
            log.info("Text encoder: %s", enc.signature())
            return enc
        except Exception as exc:
            if want == "transformer":
                raise RuntimeError(
                    "encoder_backend='transformer' but sentence-transformers failed to load: "
                    f"{exc}. Install it or set ENCODER_BACKEND=lite."
                ) from exc
            log.info("sentence-transformers unavailable (%s); falling back to lite encoder", exc)
    enc = LiteEncoder.load(settings.artifacts_dir / "models" / "lite_encoder.joblib")
    log.info("Text encoder: %s", enc.signature())
    return enc
