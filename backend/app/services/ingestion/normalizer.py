"""One internal schema, many platforms.

Everything downstream consumes NormalisedBug, so adding Jira, Bugzilla or a CSV
never touches the NLP, triage or patch layers. That decoupling is the point of
having an ingestion service at all.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

TRACE_BLOCK_RE = re.compile(
    r"(Traceback \(most recent call last\):.*?(?=\n\S|\Z)|(?:\s*at [\w$.]+\(.*?\)\n?)+)",
    re.DOTALL,
)


@dataclass
class NormalisedBug:
    external_id: str
    source_platform: str
    title: str
    description: str = ""
    stack_trace: str | None = None
    reporter: str | None = None
    reported_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    raw_payload: dict = field(default_factory=dict)
    true_severity: str | None = None
    true_component: str | None = None
    true_fault_file: str | None = None
    true_duplicate_of: int | None = None


def split_trace(body: str) -> tuple[str, str | None]:
    """Lift the stack trace out of the description into its own column."""
    if not body:
        return "", None
    matches = TRACE_BLOCK_RE.findall(body)
    if not matches:
        return body, None
    trace = max(matches, key=len).strip()
    return body.replace(trace, " ").strip(), trace


def from_github(issue: dict) -> NormalisedBug:
    body, trace = split_trace(issue.get("body") or "")
    return NormalisedBug(
        external_id=str(issue.get("number")),
        source_platform="github",
        title=issue.get("title") or "(no title)",
        description=body,
        stack_trace=trace,
        reporter=(issue.get("user") or {}).get("login"),
        reported_at=_parse_dt(issue.get("created_at")),
        raw_payload={
            "labels": [l.get("name") for l in issue.get("labels", [])],
            "state": issue.get("state"),
            "url": issue.get("html_url"),
            "comments": issue.get("comments"),
        },
        true_severity=_severity_from_labels([l.get("name", "") for l in issue.get("labels", [])]),
    )


def from_jira(issue: dict) -> NormalisedBug:
    """Jira REST v3. Same output shape as GitHub — that is the whole point."""
    fields = issue.get("fields", {})
    body, trace = split_trace(fields.get("description") or "")
    priority = (fields.get("priority") or {}).get("name")
    return NormalisedBug(
        external_id=str(issue.get("key")),
        source_platform="jira",
        title=fields.get("summary") or "(no summary)",
        description=body,
        stack_trace=trace,
        reporter=((fields.get("reporter") or {}).get("displayName")),
        reported_at=_parse_dt(fields.get("created")),
        raw_payload={"priority": priority, "status": (fields.get("status") or {}).get("name")},
        true_severity=_JIRA_PRIORITY.get((priority or "").lower()),
        true_component=next(
            (c.get("name") for c in fields.get("components", []) if c.get("name")), None
        ),
    )


def from_dataset_row(row: dict) -> NormalisedBug:
    return NormalisedBug(
        external_id=str(row.get("id") or row.get("bug_id") or row.get("external_id")),
        source_platform="dataset",
        title=str(row.get("title") or row.get("short_desc") or "")[:490],
        description=str(row.get("description") or row.get("long_desc") or ""),
        stack_trace=(str(row["stack_trace"]) if row.get("stack_trace") else None),
        reporter=row.get("reporter"),
        reported_at=_parse_dt(row.get("reported_at")),
        true_severity=_normalise_severity(row.get("severity")),
        true_component=row.get("component"),
        true_fault_file=row.get("fault_file"),
        true_duplicate_of=int(row["duplicate_of"]) if row.get("duplicate_of") not in (None, "", "nan") else None,
        raw_payload={"dataset_row": True},
    )


_JIRA_PRIORITY = {
    "highest": "Blocker", "high": "Critical", "medium": "Major",
    "low": "Minor", "lowest": "Trivial",
}
_LABEL_SEVERITY = {
    "blocker": "Blocker", "critical": "Critical", "p0": "Blocker", "p1": "Critical",
    "major": "Major", "bug": "Major", "minor": "Minor", "trivial": "Trivial",
    "enhancement": "Trivial", "documentation": "Trivial",
}


def _severity_from_labels(labels: list[str]) -> str | None:
    for label in labels:
        hit = _LABEL_SEVERITY.get((label or "").strip().lower())
        if hit:
            return hit
    return None


def _normalise_severity(value) -> str | None:
    if not value:
        return None
    v = str(value).strip().lower()
    mapping = {
        "blocker": "Blocker", "critical": "Critical", "major": "Major",
        "normal": "Major", "minor": "Minor", "trivial": "Trivial",
        "enhancement": "Trivial",
    }
    return mapping.get(v)


def _parse_dt(value) -> datetime:
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=timezone.utc)
    if not value:
        return datetime.now(timezone.utc)
    try:
        return datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return datetime.now(timezone.utc)
