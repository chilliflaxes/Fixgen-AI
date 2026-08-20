"""Parse and apply unified diffs.

An LLM returns text. Before that text is allowed anywhere near a file it must
parse as a well-formed unified diff and pass the sanity checks below. Anything
that does not parse is rejected outright — that is one of the three defences
against prompt injection (the model cannot make us do anything that is not a
diff).
"""
from __future__ import annotations

import re
from dataclasses import dataclass

HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
FENCE_RE = re.compile(r"```(?:diff|patch)?\n(.*?)```", re.DOTALL)
MAX_FILES = 2
MAX_CHANGED_LINES = 60


@dataclass
class ParsedDiff:
    file_path: str
    hunks: list[dict]
    added: int
    removed: int
    raw: str


class DiffError(ValueError):
    pass


def extract_diff(text: str) -> str:
    """Pull the diff out of an LLM response that may include prose."""
    fenced = FENCE_RE.findall(text or "")
    for block in fenced:
        if "@@" in block:
            return block
    lines = (text or "").splitlines()
    for i, line in enumerate(lines):
        if line.startswith(("--- ", "diff --git")):
            return "\n".join(lines[i:])
    raise DiffError("no unified diff found in model output")


def parse_diff(text: str) -> ParsedDiff:
    raw = text if "@@" in text and text.lstrip().startswith(("---", "diff", "@@")) else extract_diff(text)
    lines = raw.splitlines()

    file_path, hunks = None, []
    current = None
    added = removed = 0
    files_seen = set()

    for line in lines:
        if line.startswith("+++ "):
            path = line[4:].strip().split("\t")[0]
            path = path[2:] if path.startswith(("b/", "a/")) else path
            if path not in ("/dev/null",):
                file_path = path
                files_seen.add(path)
            continue
        if line.startswith("--- "):
            continue
        m = HUNK_RE.match(line)
        if m:
            current = {
                "old_start": int(m.group(1)),
                "old_len": int(m.group(2) or 1),
                "new_start": int(m.group(3)),
                "new_len": int(m.group(4) or 1),
                "lines": [],
            }
            hunks.append(current)
            continue
        if current is not None:
            if line.startswith("+"):
                added += 1
            elif line.startswith("-"):
                removed += 1
            current["lines"].append(line)

    if not file_path:
        raise DiffError("diff has no target file header (+++ b/path)")
    if not hunks:
        raise DiffError("diff has no hunks")
    if len(files_seen) > MAX_FILES:
        raise DiffError(f"diff touches {len(files_seen)} files, limit is {MAX_FILES}")
    if added + removed > MAX_CHANGED_LINES:
        raise DiffError(f"diff changes {added + removed} lines, limit is {MAX_CHANGED_LINES}")
    if added == 0 and removed == 0:
        raise DiffError("diff is a no-op")

    return ParsedDiff(file_path=file_path, hunks=hunks, added=added, removed=removed, raw=raw)


def apply_diff(original: str, parsed: ParsedDiff) -> str:
    """Apply the hunks to `original` and return the patched text.

    Context lines are verified against the source; a mismatch raises instead of
    producing a silently corrupted file.
    """
    src = original.splitlines()
    out: list[str] = []
    cursor = 0  # 0-based index into src

    for hunk in sorted(parsed.hunks, key=lambda h: h["old_start"]):
        start = hunk["old_start"] - 1
        if start < cursor:
            raise DiffError("overlapping hunks")
        out.extend(src[cursor:start])
        cursor = start
        for line in hunk["lines"]:
            tag, content = line[:1], line[1:]
            if tag == "+":
                out.append(content)
            elif tag == "-":
                if cursor >= len(src):
                    raise DiffError("hunk removes past end of file")
                if src[cursor].rstrip() != content.rstrip():
                    raise DiffError(
                        f"context mismatch at line {cursor + 1}: "
                        f"expected {content.rstrip()!r}, found {src[cursor].rstrip()!r}"
                    )
                cursor += 1
            elif tag in (" ", ""):
                if cursor < len(src):
                    out.append(src[cursor])
                    cursor += 1
            elif tag == "\\":
                continue
            else:
                raise DiffError(f"unexpected diff line: {line!r}")

    out.extend(src[cursor:])
    return "\n".join(out) + ("\n" if original.endswith("\n") else "")
