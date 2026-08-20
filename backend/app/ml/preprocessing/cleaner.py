"""Layer 1a — turn a raw bug report into clean prose, code blocks and metadata.

Bug reports are markdown with code fenced inside them. Feeding the whole blob to
a sentence encoder pollutes the vector with stack-trace tokens, so we split
first and encode the two halves with different models.
"""
from __future__ import annotations

import re

FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\n(.*?)```", re.DOTALL)
INDENT_BLOCK_RE = re.compile(r"(?:^[ \t]{4,}\S.*\n?){2,}", re.MULTILINE)
INLINE_CODE_RE = re.compile(r"`([^`]+)`")
URL_RE = re.compile(r"https?://\S+")
HTML_RE = re.compile(r"<[^>]{1,80}>")
MD_NOISE_RE = re.compile(r"[*_#>|]{1,3}")
WS_RE = re.compile(r"[ \t]+")

# A line looks like a stack frame if it matches any of these.
TRACE_LINE_RE = re.compile(
    r"""(
        ^\s*at\s+[\w$.]+\(.*?\)          |   # Java:   at com.foo.Bar.baz(Bar.java:42)
        ^\s*File\s+"[^"]+",\s+line\s+\d+ |   # Python: File "x.py", line 12
        ^\s*Traceback\s*\(most\s+recent  |
        ^[\w.]+(Error|Exception)\b       |   # NullPointerException: ...
        ^\s*Caused\s+by:
    )""",
    re.VERBOSE | re.MULTILINE,
)


def split_code_and_prose(text: str) -> tuple[str, list[str]]:
    """Return (prose, code_blocks). Fenced blocks and indented blocks are code."""
    if not text:
        return "", []
    blocks: list[str] = [b.strip() for b in FENCE_RE.findall(text) if b.strip()]
    prose = FENCE_RE.sub(" ", text)

    for match in INDENT_BLOCK_RE.findall(prose):
        if match.strip():
            blocks.append(match.strip())
    prose = INDENT_BLOCK_RE.sub(" ", prose)

    # Loose stack-trace lines that were never fenced.
    trace_lines, prose_lines = [], []
    for line in prose.splitlines():
        (trace_lines if TRACE_LINE_RE.search(line) else prose_lines).append(line)
    if trace_lines:
        blocks.append("\n".join(trace_lines).strip())
    prose = "\n".join(prose_lines)

    return prose.strip(), [b for b in blocks if b]


def clean_prose(text: str) -> str:
    """Normalise natural-language text. Never applied to code — see module docstring."""
    if not text:
        return ""
    text = URL_RE.sub(" ", text)
    text = HTML_RE.sub(" ", text)
    text = INLINE_CODE_RE.sub(r"\1", text)
    text = MD_NOISE_RE.sub(" ", text)
    text = WS_RE.sub(" ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def preprocess(title: str, description: str, stack_trace: str | None = None) -> dict:
    """The single entry point used by the pipeline."""
    body = f"{description or ''}"
    prose, blocks = split_code_and_prose(body)
    if stack_trace:
        blocks.append(stack_trace.strip())

    clean_title = clean_prose(title or "")
    clean_body = clean_prose(prose)
    return {
        "title": clean_title,
        "prose": clean_body,
        # what the text encoder sees: title carries the strongest signal, so repeat it
        "text_for_embedding": f"{clean_title}. {clean_title}. {clean_body}".strip(),
        "code_blocks": blocks,
        "code_for_embedding": "\n".join(blocks)[:4000],
    }
