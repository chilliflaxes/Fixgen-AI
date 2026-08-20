"""A small in-process sliding-window rate limiter.

Only two kinds of endpoint actually need it: authentication (brute force) and
anything that invokes the LLM or the pipeline (cost and CPU). A dependency-free
implementation is deliberate — slowapi would be one more thing to install, and
this project runs on one instance, so a shared Redis counter buys nothing.
"""
from __future__ import annotations

import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request

_BUCKETS: dict[str, deque[float]] = defaultdict(deque)

LIMITS = [
    ("/api/auth/login", 10, 60),
    ("/api/auth/register", 5, 300),
    ("/api/bugs", 30, 60),          # covers POST /bugs -> full pipeline
    ("/api/ingest", 10, 60),
]


def _limit_for(path: str, method: str) -> tuple[int, int] | None:
    if method == "GET":
        return None
    for prefix, limit, window in LIMITS:
        if path.startswith(prefix):
            return limit, window
    return None


async def rate_limit_middleware(request: Request, call_next):
    rule = _limit_for(request.url.path, request.method)
    if rule is None:
        return await call_next(request)

    limit, window = rule
    key = f"{request.client.host if request.client else 'unknown'}:{request.url.path}"
    now = time.time()
    bucket = _BUCKETS[key]
    while bucket and now - bucket[0] > window:
        bucket.popleft()
    if len(bucket) >= limit:
        raise HTTPException(
            status_code=429,
            detail=f"Rate limit exceeded: {limit} requests per {window}s for this endpoint",
        )
    bucket.append(now)
    return await call_next(request)
