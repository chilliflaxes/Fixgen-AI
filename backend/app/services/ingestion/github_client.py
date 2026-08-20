"""GitHub Issues ingestion.

Unauthenticated requests are limited to 60/hour, which runs out during a demo.
Set GITHUB_TOKEN in .env (a classic token with public_repo scope is enough).
Pull requests are filtered out — the Issues API returns them too.
"""
from __future__ import annotations

import logging

import httpx

from app.config import settings

log = logging.getLogger(__name__)
API = "https://api.github.com"


class GitHubError(RuntimeError):
    pass


def fetch_issues(repo: str, limit: int = 25, state: str = "all") -> list[dict]:
    headers = {"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28"}
    if settings.github_token:
        headers["Authorization"] = f"Bearer {settings.github_token}"

    issues: list[dict] = []
    page = 1
    with httpx.Client(timeout=30) as client:
        while len(issues) < limit and page <= 10:
            resp = client.get(
                f"{API}/repos/{repo}/issues",
                headers=headers,
                params={"state": state, "per_page": min(100, limit), "page": page,
                        "sort": "created", "direction": "desc"},
            )
            if resp.status_code == 404:
                raise GitHubError(f"repository '{repo}' not found")
            if resp.status_code == 403:
                raise GitHubError(
                    "GitHub rate limit reached. Set GITHUB_TOKEN in .env to raise it to 5000/hour."
                )
            resp.raise_for_status()
            batch = resp.json()
            if not batch:
                break
            issues.extend([i for i in batch if "pull_request" not in i])
            page += 1
    return issues[:limit]
