"""Human-readable rendering of results."""
from __future__ import annotations


def format_result(value: str, unit: str = "units") -> str:
    """Render a computed value with its unit."""
    cleaned = value.strip()
    return f"{cleaned} {unit}"


def format_table(rows: list[tuple[str, str]]) -> str:
    width = max((len(name) for name, _ in rows), default=0)
    return "\n".join(f"{name.ljust(width)}  {value}" for name, value in rows)
