"""The BugLocator-style IR baseline (M15).

Pure text similarity between the bug report and each source file. It ignores
program structure entirely — which is exactly the information the graph adds.
Running both is what turns 'graph localisation is better' from a claim into a
measurement.
"""
from __future__ import annotations

from pathlib import Path

SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "build", "dist", ".pytest_cache"}


def load_corpus(root: Path, language: str = "python") -> tuple[list[str], list[str]]:
    ext = "*.java" if language.lower() == "java" else "*.py"
    paths, docs = [], []
    for path in sorted(Path(root).rglob(ext)):
        if any(p in SKIP_DIRS for p in path.parts):
            continue
        paths.append(path.relative_to(root).as_posix())
        docs.append(path.read_text(encoding="utf-8", errors="ignore"))
    return paths, docs


def ir_localize(query: str, paths: list[str], docs: list[str], top_k: int = 5) -> list[dict]:
    if not docs:
        return []
    from sklearn.feature_extraction.text import TfidfVectorizer  # noqa: PLC0415

    vec = TfidfVectorizer(
        token_pattern=r"[A-Za-z_][A-Za-z0-9_]{2,}", sublinear_tf=True, max_features=20000
    )
    matrix = vec.fit_transform(docs + [query])
    sims = (matrix[:-1] @ matrix[-1].T).toarray().ravel()
    order = sims.argsort()[::-1][:top_k]
    return [
        {"rank": i + 1, "file_path": paths[j], "score": round(float(sims[j]), 4),
         "evidence": {"method": "tfidf_cosine"}}
        for i, j in enumerate(order)
        if sims[j] > 0
    ]
