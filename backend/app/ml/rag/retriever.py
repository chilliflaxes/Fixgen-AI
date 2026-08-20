"""Layer 4a — retrieval over the historical-fix corpus.

Design decision worth defending in the viva: we embed the BUG DESCRIPTION side
of each (bug -> fix) pair, not the diff. At query time we hold a new bug
description, so the indexed side must be the side that matches the query. The
diff is the retrieved payload, stored in Postgres and fetched by id.

Retrieval is followed by a rerank/filter step because five irrelevant fixes are
worse than two good ones: irrelevant context actively degrades generation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.config import settings


@dataclass
class RetrievedFix:
    id: int
    similarity: float
    bug_description: str
    root_cause: str | None
    file_path: str | None
    diff: str
    component: str | None
    template: str | None
    source: str

    def as_dict(self) -> dict:
        return {
            "id": self.id,
            "similarity": round(self.similarity, 4),
            "bug_description": self.bug_description,
            "root_cause": self.root_cause,
            "file_path": self.file_path,
            "diff": self.diff,
            "source": self.source,
        }


def retrieve(
    fix_index,
    query_vector: np.ndarray,
    fetch_rows,
    k: int | None = None,
    floor: float | None = None,
    component: str | None = None,
) -> list[RetrievedFix]:
    """fetch_rows(ids) -> {id: HistoricalFix row}. Kept as a callable so this
    module stays free of database imports and is unit-testable in isolation."""
    k = k or settings.retrieval_k
    floor = settings.retrieval_floor if floor is None else floor

    hits = fix_index.search(query_vector, k=k * 3)
    if not hits:
        return []
    rows = fetch_rows([i for i, _ in hits])

    results: list[RetrievedFix] = []
    for fix_id, score in hits:
        row = rows.get(fix_id)
        if row is None or score < floor:
            continue
        boost = 0.05 if (component and row.component == component) else 0.0
        results.append(
            RetrievedFix(
                id=row.id,
                similarity=min(1.0, score + boost),
                bug_description=row.bug_description,
                root_cause=row.root_cause,
                file_path=row.file_path,
                diff=row.diff,
                component=row.component,
                template=row.template,
                source=row.source,
            )
        )
    results.sort(key=lambda r: -r.similarity)
    return results[:k]
