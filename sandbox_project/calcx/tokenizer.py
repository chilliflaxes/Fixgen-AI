"""Turn an expression string into tokens."""
from __future__ import annotations

OPERATORS = {"+", "-", "*", "/", "%"}


def is_number(token: str) -> bool:
    try:
        float(token)
        return True
    except ValueError:
        return False


def tokenize(expression: str) -> list[str]:
    """Split an infix expression into tokens."""
    tokens: list[str] = []
    buffer = ""
    for ch in expression:
        if ch.isdigit() or ch == ".":
            buffer += ch
            continue
        if buffer:
            tokens.append(buffer)
            buffer = ""
        if ch in OPERATORS or ch in "()":
            tokens.append(ch)
        elif ch.isspace():
            continue
        else:
            raise ValueError(f"unexpected character {ch!r} in expression")
    if buffer:
        tokens.append(buffer)
    return tokens
