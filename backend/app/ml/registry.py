"""Lazy singleton registry for every model, index and graph.

Loading a transformer takes seconds; doing it per request would make the API
unusable. Everything is loaded once on first use and shared across requests.
This is also the single place that knows how to rebuild an index, which keeps
that logic out of the route handlers.
"""
from __future__ import annotations

import logging
import pickle
import threading
from pathlib import Path

import networkx as nx

from app.config import settings
from app.ml.classification.severity_model import load_classifier
from app.ml.embeddings.encoder import DIM, CodeEncoder, build_text_encoder
from app.ml.embeddings.vector_store import HAS_FAISS, VectorIndex
from app.ml.ranking.ltr_model import LTRModel

log = logging.getLogger(__name__)


class MLRegistry:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._text_encoder = None
        self._code_encoder = None
        self._severity = None
        self._component = None
        self._bug_index = None
        self._fix_index = None
        self._ltr = None
        self._graphs: dict[int, nx.DiGraph] = {}

    # ------------------------------------------------------------ encoders
    @property
    def text_encoder(self):
        if self._text_encoder is None:
            with self._lock:
                if self._text_encoder is None:
                    self._text_encoder = build_text_encoder()
        return self._text_encoder

    @property
    def code_encoder(self):
        if self._code_encoder is None:
            with self._lock:
                if self._code_encoder is None:
                    self._code_encoder = CodeEncoder(self.text_encoder)
        return self._code_encoder

    # --------------------------------------------------------- classifiers
    @property
    def severity_clf(self):
        if self._severity is None:
            self._severity = load_classifier("severity")
        return self._severity

    @property
    def component_clf(self):
        if self._component is None:
            self._component = load_classifier("component")
        return self._component

    # -------------------------------------------------------------- indexes
    @property
    def index_dir(self) -> Path:
        return settings.artifacts_dir / "indexes"

    @property
    def bug_index(self) -> VectorIndex:
        if self._bug_index is None:
            self._bug_index = VectorIndex.load(
                "bug_index", self.index_dir, DIM, self.text_encoder.signature()
            )
            if self._bug_index.signature == "unknown":
                self._bug_index.signature = self.text_encoder.signature()
        return self._bug_index

    @property
    def fix_index(self) -> VectorIndex:
        if self._fix_index is None:
            self._fix_index = VectorIndex.load(
                "fix_index", self.index_dir, DIM, self.text_encoder.signature()
            )
            if self._fix_index.signature == "unknown":
                self._fix_index.signature = self.text_encoder.signature()
        return self._fix_index

    def persist_indexes(self) -> None:
        if self._bug_index is not None:
            self._bug_index.save(self.index_dir)
        if self._fix_index is not None:
            self._fix_index.save(self.index_dir)

    # ------------------------------------------------------------ ranking
    @property
    def ltr(self) -> LTRModel:
        if self._ltr is None:
            self._ltr = LTRModel.load(settings.artifacts_dir / "models" / "ltr_lightgbm.txt")
        return self._ltr

    # ------------------------------------------------------- code graphs
    def graph(self, project_id: int) -> nx.DiGraph:
        if project_id in self._graphs:
            return self._graphs[project_id]
        path = settings.artifacts_dir / "models" / f"graph_project_{project_id}.pkl"
        if path.exists():
            with path.open("rb") as fh:
                self._graphs[project_id] = pickle.load(fh)
        else:
            self._graphs[project_id] = nx.DiGraph()
        return self._graphs[project_id]

    def set_graph(self, project_id: int, graph: nx.DiGraph) -> None:
        self._graphs[project_id] = graph
        path = settings.artifacts_dir / "models" / f"graph_project_{project_id}.pkl"
        with path.open("wb") as fh:
            pickle.dump(graph, fh)

    # ------------------------------------------------------------- status
    def status(self) -> dict:
        return {
            "text_encoder": self.text_encoder.signature(),
            "code_encoder": self.code_encoder.signature(),
            "severity_classifier": getattr(self.severity_clf, "backend", "none"),
            "severity_ready": bool(getattr(self.severity_clf, "ready", False)),
            "component_classifier": getattr(self.component_clf, "backend", "none"),
            "component_ready": bool(getattr(self.component_clf, "ready", False)),
            "ltr_model": self.ltr.version,
            "faiss": HAS_FAISS,
            "bug_index_size": self.bug_index.size,
            "fix_index_size": self.fix_index.size,
            "llm_provider": settings.llm_provider,
            "llm_model": settings.llm_model if settings.llm_provider != "offline" else "offline-template-engine",
        }

    def reset(self) -> None:
        """Force a reload — used after training or index rebuilds."""
        self.__init__()


ML = MLRegistry()
