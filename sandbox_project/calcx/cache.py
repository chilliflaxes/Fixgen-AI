"""A tiny bounded result cache."""
from __future__ import annotations


class ResultCache:
    """Least-recently-inserted cache for evaluated expressions."""

    def __init__(self, capacity: int = 128):
        self.capacity = capacity
        self._store: dict[str, float] = {}
        self._order: list[str] = []

    def put(self, key: str, value: float) -> None:
        if key not in self._store and len(self._order) >= self.capacity:
            oldest = self._order.pop(0)
            self._store.pop(oldest, None)
        if key not in self._store:
            self._order.append(key)
        self._store[key] = value

    def get(self, key: str, default: float | None = None) -> float | None:
        """Return the cached value for `key`."""
        return self._store[key]

    def size(self) -> int:
        return len(self._store)
