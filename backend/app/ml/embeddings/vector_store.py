"""FAISS wrapper with a NumPy fallback.

Two indexes exist in this system and they are NOT interchangeable:

  bug_index : embeddings of every bug report      -> duplicate detection (Layer 2)
  fix_index : embeddings of historical bug texts  -> patch retrieval  (Layer 4)

Vectors are L2-normalised, so inner product == cosine similarity.
IDs are the Postgres primary keys, carried through an IndexIDMap.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

try:  # pragma: no cover
    import faiss

    HAS_FAISS = True
except Exception:  # pragma: no cover
    faiss = None
    HAS_FAISS = False


class VectorIndex:
    def __init__(self, name: str, dim: int = 384, signature: str = "unknown"):
        self.name = name
        self.dim = dim
        self.signature = signature
        self._ids: list[int] = []
        self._vectors = np.zeros((0, dim), dtype="float32")
        self._faiss = faiss.IndexIDMap(faiss.IndexFlatIP(dim)) if HAS_FAISS else None

    # ---------------------------------------------------------------- write
    def add(self, ids: list[int], vectors: np.ndarray) -> None:
        if len(ids) == 0:
            return
        vectors = np.ascontiguousarray(np.asarray(vectors, dtype="float32"))
        if vectors.shape[1] != self.dim:
            raise ValueError(f"{self.name}: expected dim {self.dim}, got {vectors.shape[1]}")
        keep = [i for i, _id in enumerate(ids) if _id not in set(self._ids)]
        if not keep:
            return
        ids = [ids[i] for i in keep]
        vectors = vectors[keep]
        self._ids.extend(ids)
        self._vectors = np.vstack([self._vectors, vectors])
        if self._faiss is not None:
            self._faiss.add_with_ids(vectors, np.asarray(ids, dtype="int64"))

    def remove(self, ids: list[int]) -> None:
        keep = [i for i, _id in enumerate(self._ids) if _id not in set(ids)]
        self._ids = [self._ids[i] for i in keep]
        self._vectors = self._vectors[keep]
        self._rebuild_faiss()

    # ---------------------------------------------------------------- read
    def search(self, vector: np.ndarray, k: int = 10, exclude: set[int] | None = None):
        """Return [(id, cosine_similarity), ...] sorted by similarity desc."""
        if len(self._ids) == 0:
            return []
        vector = np.ascontiguousarray(np.asarray(vector, dtype="float32").reshape(1, -1))
        want = min(k + (len(exclude) if exclude else 0), len(self._ids))
        if self._faiss is not None:
            scores, ids = self._faiss.search(vector, want)
            pairs = [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]
        else:
            sims = (self._vectors @ vector.T).ravel()
            order = np.argsort(-sims)[:want]
            pairs = [(int(self._ids[i]), float(sims[i])) for i in order]
        if exclude:
            pairs = [p for p in pairs if p[0] not in exclude]
        return pairs[:k]

    @property
    def size(self) -> int:
        return len(self._ids)

    def matrix(self) -> tuple[list[int], np.ndarray]:
        """All vectors — used by HDBSCAN for corpus-wide clustering."""
        return list(self._ids), self._vectors.copy()

    # ---------------------------------------------------------- persistence
    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / f"{self.name}.npy", self._vectors)
        (directory / f"{self.name}_meta.json").write_text(
            json.dumps({"ids": self._ids, "dim": self.dim, "signature": self.signature}, indent=2)
        )
        if self._faiss is not None:
            faiss.write_index(self._faiss, str(directory / f"{self.name}.faiss"))

    @classmethod
    def load(cls, name: str, directory: Path, dim: int = 384, signature: str = "unknown"):
        idx = cls(name, dim, signature)
        meta_path = directory / f"{name}_meta.json"
        vec_path = directory / f"{name}.npy"
        if not (meta_path.exists() and vec_path.exists()):
            return idx
        meta = json.loads(meta_path.read_text())
        stored_sig = meta.get("signature", "unknown")
        if signature != "unknown" and stored_sig != signature:
            log.warning(
                "%s was built with encoder '%s' but the active encoder is '%s'. "
                "Rebuild with scripts/build_indexes.py — mixing encoders returns noise.",
                name, stored_sig, signature,
            )
            return idx
        idx._ids = [int(i) for i in meta["ids"]]
        idx._vectors = np.load(vec_path).astype("float32")
        idx.signature = stored_sig
        idx._rebuild_faiss()
        return idx

    def _rebuild_faiss(self) -> None:
        if not HAS_FAISS:
            return
        self._faiss = faiss.IndexIDMap(faiss.IndexFlatIP(self.dim))
        if len(self._ids):
            self._faiss.add_with_ids(
                np.ascontiguousarray(self._vectors), np.asarray(self._ids, dtype="int64")
            )
