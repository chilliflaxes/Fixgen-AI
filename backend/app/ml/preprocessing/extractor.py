"""Layer 1b — regex/NER extraction of the structured fields hiding in a report."""
from __future__ import annotations

import re

EXCEPTION_RE = re.compile(r"\b([A-Z][A-Za-z0-9_]*(?:Error|Exception|Fault|Warning))\b")
JAVA_FRAME_RE = re.compile(r"at\s+([\w$.]+)\.([\w$<>]+)\(([\w$]+\.java):(\d+)\)")
PY_FRAME_RE = re.compile(r'File\s+"([^"]+)",\s+line\s+(\d+),\s+in\s+([\w<>.]+)')
PY_MODULE_RE = re.compile(r"\b((?:[a-z_][\w]*\.)+[a-z_][\w]*)\b")
FILE_RE = re.compile(r"\b([\w./-]+\.(?:py|java|js|jsx|ts|tsx|go|rb|c|cpp|h))\b")
VERSION_RE = re.compile(r"\bv?(\d+\.\d+(?:\.\d+)?)\b")


def extract(title: str, description: str, code_blocks: list[str]) -> dict:
    """Pull exception types, frames, files and versions out of the raw report."""
    blob = "\n".join([title or "", description or "", *code_blocks])

    exceptions = _dedupe(EXCEPTION_RE.findall(blob))
    files = _dedupe(FILE_RE.findall(blob))
    versions = _dedupe(VERSION_RE.findall(blob))[:3]

    frames: list[dict] = []
    for cls, method, fname, line in JAVA_FRAME_RE.findall(blob):
        frames.append(
            {
                "language": "java",
                "node_key": f"{cls}#{method}",
                "file": fname,
                "line": int(line),
                "depth": len(frames),
            }
        )
    for path, line, func in PY_FRAME_RE.findall(blob):
        module = path.replace("\\", "/").rstrip(".py").replace("/", ".").lstrip(".")
        module = module.split("site-packages.")[-1]
        frames.append(
            {
                "language": "python",
                "node_key": f"{module}:{func}",
                "file": path.replace("\\", "/").split("/")[-1],
                "line": int(line),
                "depth": len(frames),
            }
        )

    return {
        "exceptions": exceptions,
        "primary_exception": exceptions[0] if exceptions else None,
        "files": files,
        "versions": versions,
        "frames": frames,
        "has_stack_trace": bool(frames),
    }


def _dedupe(items: list[str]) -> list[str]:
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out
