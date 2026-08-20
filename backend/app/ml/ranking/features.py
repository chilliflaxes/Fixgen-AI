"""Layer 2c — the ~10 tabular features the Learning-to-Rank model consumes.

Severity alone is a bad priority: a Minor bug on the payment button matters more
than a Critical bug in an admin tool two people use. Priority is a function of
several signals whose relative weights you cannot hand-tune sensibly — which is
exactly the argument for learning them.
"""
from __future__ import annotations

from datetime import datetime, timezone

SEVERITY_WEIGHT = {"Blocker": 1.0, "Critical": 0.8, "Major": 0.55, "Minor": 0.3, "Trivial": 0.1}

FEATURE_NAMES = [
    "severity_weight",
    "severity_confidence",
    "component_criticality",
    "duplicate_cluster_size",
    "distinct_reporters",
    "has_stack_trace",
    "description_length",
    "component_defect_rate",
    "age_days",
    "reopen_count",
]


def build_features(
    *,
    severity: str | None,
    severity_conf: float,
    component_criticality: float,
    cluster_size: int,
    distinct_reporters: int,
    has_stack_trace: bool,
    description_length: int,
    component_defect_rate: float,
    reported_at: datetime | None,
    reopen_count: int = 0,
) -> list[float]:
    if reported_at is None:
        age_days = 0.0
    else:
        if reported_at.tzinfo is None:
            reported_at = reported_at.replace(tzinfo=timezone.utc)
        age_days = max(0.0, (datetime.now(timezone.utc) - reported_at).total_seconds() / 86400.0)

    return [
        SEVERITY_WEIGHT.get(severity or "Major", 0.5),
        float(severity_conf or 0.0),
        float(component_criticality),
        float(cluster_size),
        float(distinct_reporters),
        1.0 if has_stack_trace else 0.0,
        min(float(description_length) / 1000.0, 5.0),
        float(component_defect_rate),
        min(age_days, 365.0),
        float(reopen_count),
    ]


def heuristic_score(features: list[float]) -> float:
    """Used before the LTR model is trained, and as the cold-start fallback.

    Deliberately simple and monotone so the queue is never empty or arbitrary;
    the trained LambdaRank model replaces it as soon as it exists.
    """
    f = dict(zip(FEATURE_NAMES, features))
    return round(
        4.0 * f["severity_weight"]
        + 1.5 * f["severity_confidence"]
        + 2.0 * f["component_criticality"]
        + 0.35 * min(f["duplicate_cluster_size"], 10)
        + 0.30 * min(f["distinct_reporters"], 10)
        + 0.60 * f["has_stack_trace"]
        + 1.2 * f["component_defect_rate"]
        + 0.02 * min(f["age_days"], 60)
        + 0.40 * min(f["reopen_count"], 5),
        4,
    )
