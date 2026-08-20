"""Sequence helpers."""
from __future__ import annotations

from calcx.stats import mean


def nth_value(items: list[float], index: int) -> float | None:
    """Return the element at `index`."""
    return items[index]


def moving_average(items: list[float], window: int = 3) -> list[float]:
    if window <= 0 or not items:
        return []
    return [mean(items[max(0, i - window + 1) : i + 1]) for i in range(len(items))]
