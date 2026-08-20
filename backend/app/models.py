"""All ORM models.

Design note: statuses / roles / enums are stored as plain VARCHAR with the
allowed values listed in a module-level tuple rather than as native database
ENUM types. Native enums are painful to migrate and differ between SQLite and
Postgres; validation happens in the Pydantic layer, which is where user input
actually arrives.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    JSON,
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base

ROLES = ("engineer", "admin")
SOURCES = ("github", "jira", "dataset")
BUG_STATUSES = ("new", "triaged", "localized", "patched", "resolved", "duplicate")
SEVERITIES = ("Blocker", "Critical", "Major", "Minor", "Trivial")
PATCH_STATUSES = ("pending", "accepted", "edited", "rejected")
FEEDBACK_TARGETS = ("severity", "component", "duplicate", "localization", "patch")
FEEDBACK_ACTIONS = ("accept", "edit", "reject")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(primary_key=True)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[str | None] = mapped_column(String(255))
    role: Mapped[str] = mapped_column(String(20), default="engineer", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    feedback_events: Mapped[list["FeedbackEvent"]] = relationship(back_populates="user")


class Project(Base):
    __tablename__ = "projects"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    repo_url: Mapped[str | None] = mapped_column(String(500))
    repo_path: Mapped[str | None] = mapped_column(String(500))  # local checkout used by Layer 3/4
    language: Mapped[str] = mapped_column(String(50), default="python")
    source_platform: Mapped[str] = mapped_column(String(20), default="dataset")
    graph_built_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    bugs: Mapped[list["BugReport"]] = relationship(back_populates="project")


class BugReport(Base):
    __tablename__ = "bug_reports"
    __table_args__ = (
        UniqueConstraint("source_platform", "external_id", name="uq_bug_source_external"),
        Index("ix_bugs_project_status", "project_id", "status"),
        Index("ix_bugs_reported_at", "reported_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    external_id: Mapped[str | None] = mapped_column(String(120))
    source_platform: Mapped[str] = mapped_column(String(20), default="dataset")
    title: Mapped[str] = mapped_column(Text, nullable=False)
    description: Mapped[str] = mapped_column(Text, default="")
    stack_trace: Mapped[str | None] = mapped_column(Text)
    code_blocks: Mapped[list | None] = mapped_column(JSON)
    reporter: Mapped[str | None] = mapped_column(String(200))
    raw_payload: Mapped[dict | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(20), default="new")
    # ground-truth labels, present only for dataset rows -> used for evaluation
    true_severity: Mapped[str | None] = mapped_column(String(20))
    true_component: Mapped[str | None] = mapped_column(String(100))
    true_duplicate_of: Mapped[int | None] = mapped_column(Integer)
    true_fault_file: Mapped[str | None] = mapped_column(String(500))
    reported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    project: Mapped["Project"] = relationship(back_populates="bugs")
    triage: Mapped["TriageResult | None"] = relationship(
        back_populates="bug", uselist=False, cascade="all, delete-orphan"
    )
    patches: Mapped[list["PatchCandidate"]] = relationship(
        back_populates="bug", cascade="all, delete-orphan"
    )
    localizations: Mapped[list["LocalizationResult"]] = relationship(
        back_populates="bug", cascade="all, delete-orphan"
    )


class TriageResult(Base):
    __tablename__ = "triage_results"
    __table_args__ = (Index("ix_triage_priority", "priority_score"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    bug_id: Mapped[int] = mapped_column(
        ForeignKey("bug_reports.id", ondelete="CASCADE"), unique=True
    )
    pred_severity: Mapped[str | None] = mapped_column(String(20))
    severity_conf: Mapped[float] = mapped_column(Float, default=0.0)
    severity_dist: Mapped[dict | None] = mapped_column(JSON)
    pred_component: Mapped[str | None] = mapped_column(String(100))
    component_conf: Mapped[float] = mapped_column(Float, default=0.0)
    component_topk: Mapped[list | None] = mapped_column(JSON)
    priority_score: Mapped[float] = mapped_column(Float, default=0.0)
    cluster_id: Mapped[int | None] = mapped_column(Integer, index=True)
    embedding_ref: Mapped[int | None] = mapped_column(Integer)
    model_version: Mapped[str | None] = mapped_column(String(60))
    human_severity: Mapped[str | None] = mapped_column(String(20))
    human_component: Mapped[str | None] = mapped_column(String(100))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    bug: Mapped["BugReport"] = relationship(back_populates="triage")


class DuplicateLink(Base):
    __tablename__ = "duplicate_links"
    __table_args__ = (
        CheckConstraint("bug_id <> master_bug_id", name="ck_no_self_duplicate"),
        Index("ix_dup_master", "master_bug_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    bug_id: Mapped[int] = mapped_column(ForeignKey("bug_reports.id", ondelete="CASCADE"))
    master_bug_id: Mapped[int] = mapped_column(ForeignKey("bug_reports.id", ondelete="CASCADE"))
    similarity: Mapped[float] = mapped_column(Float, default=0.0)
    method: Mapped[str] = mapped_column(String(30), default="faiss_knn")
    confirmed: Mapped[bool | None] = mapped_column(Boolean, default=None)
    confirmed_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DependencyNode(Base):
    __tablename__ = "dependency_nodes"
    __table_args__ = (UniqueConstraint("project_id", "node_key", name="uq_node_key"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    node_key: Mapped[str] = mapped_column(String(500), nullable=False)  # calcx.parser:tokenize
    node_type: Mapped[str] = mapped_column(String(20), default="function")
    file_path: Mapped[str] = mapped_column(String(500))
    lineno: Mapped[int] = mapped_column(Integer, default=0)
    defect_count: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class DependencyEdge(Base):
    __tablename__ = "dependency_edges"
    __table_args__ = (
        Index("ix_edges_src", "src_node_id"),
        Index("ix_edges_dst", "dst_node_id"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    src_node_id: Mapped[int] = mapped_column(ForeignKey("dependency_nodes.id", ondelete="CASCADE"))
    dst_node_id: Mapped[int] = mapped_column(ForeignKey("dependency_nodes.id", ondelete="CASCADE"))
    edge_type: Mapped[str] = mapped_column(String(20), default="calls")
    weight: Mapped[float] = mapped_column(Float, default=1.0)


class LocalizationResult(Base):
    __tablename__ = "localization_results"

    id: Mapped[int] = mapped_column(primary_key=True)
    bug_id: Mapped[int] = mapped_column(ForeignKey("bug_reports.id", ondelete="CASCADE"))
    node_key: Mapped[str] = mapped_column(String(500))
    file_path: Mapped[str] = mapped_column(String(500))
    rank: Mapped[int] = mapped_column(Integer)
    score: Mapped[float] = mapped_column(Float)
    evidence: Mapped[dict | None] = mapped_column(JSON)
    method: Mapped[str] = mapped_column(String(30), default="graph_ppr")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    bug: Mapped["BugReport"] = relationship(back_populates="localizations")


class HistoricalFix(Base):
    """The RAG corpus. One row = one (bug description -> real fix) pair."""

    __tablename__ = "historical_fixes"

    id: Mapped[int] = mapped_column(primary_key=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="SET NULL"))
    source: Mapped[str] = mapped_column(String(30), default="dataset")  # dataset|github_mined|user_accepted
    bug_description: Mapped[str] = mapped_column(Text, nullable=False)
    root_cause: Mapped[str | None] = mapped_column(Text)
    file_path: Mapped[str | None] = mapped_column(String(500))
    code_before: Mapped[str | None] = mapped_column(Text)
    code_after: Mapped[str | None] = mapped_column(Text)
    diff: Mapped[str] = mapped_column(Text, nullable=False)
    language: Mapped[str] = mapped_column(String(30), default="python")
    component: Mapped[str | None] = mapped_column(String(100))
    template: Mapped[str | None] = mapped_column(String(60))  # e.g. "null_guard", "bounds_check"
    embedding_ref: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class PatchCandidate(Base):
    __tablename__ = "patch_candidates"
    __table_args__ = (Index("ix_patch_bug_rank", "bug_id", "rank"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    bug_id: Mapped[int] = mapped_column(ForeignKey("bug_reports.id", ondelete="CASCADE"))
    rank: Mapped[int] = mapped_column(Integer, default=1)
    file_path: Mapped[str | None] = mapped_column(String(500))
    diff: Mapped[str] = mapped_column(Text, nullable=False)
    rationale: Mapped[str | None] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    confidence_breakdown: Mapped[dict | None] = mapped_column(JSON)
    retrieved_fix_ids: Mapped[list | None] = mapped_column(JSON)
    template: Mapped[str | None] = mapped_column(String(60))
    llm_model: Mapped[str | None] = mapped_column(String(80))
    compiles: Mapped[bool | None] = mapped_column(Boolean)
    tests_passed: Mapped[bool | None] = mapped_column(Boolean)
    test_output: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(20), default="pending")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    bug: Mapped["BugReport"] = relationship(back_populates="patches")


class FeedbackEvent(Base):
    __tablename__ = "feedback_events"
    __table_args__ = (Index("ix_feedback_target", "target_type", "target_id"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    bug_id: Mapped[int] = mapped_column(ForeignKey("bug_reports.id", ondelete="CASCADE"))
    target_type: Mapped[str] = mapped_column(String(20))
    target_id: Mapped[int | None] = mapped_column(Integer)
    action: Mapped[str] = mapped_column(String(20))
    corrected_value: Mapped[str | None] = mapped_column(Text)
    comment: Mapped[str | None] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped["User"] = relationship(back_populates="feedback_events")


class ConfidencePrior(Base):
    """Beta(alpha, beta) posterior over 'will this kind of suggestion be accepted?'"""

    __tablename__ = "confidence_priors"
    __table_args__ = (UniqueConstraint("scope_type", "scope_key", name="uq_prior_scope"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    scope_type: Mapped[str] = mapped_column(String(30))  # component | patch_template | retrieval_source
    scope_key: Mapped[str] = mapped_column(String(120))
    alpha: Mapped[float] = mapped_column(Float, default=1.0)
    beta: Mapped[float] = mapped_column(Float, default=1.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class BanditWeight(Base):
    """LinUCB state, serialised per arm (patch template)."""

    __tablename__ = "bandit_weights"
    __table_args__ = (UniqueConstraint("arm", name="uq_bandit_arm"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    arm: Mapped[str] = mapped_column(String(60))
    a_matrix: Mapped[list] = mapped_column(JSON)   # d x d
    b_vector: Mapped[list] = mapped_column(JSON)   # d
    pulls: Mapped[int] = mapped_column(Integer, default=0)
    rewards: Mapped[float] = mapped_column(Float, default=0.0)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(primary_key=True)
    model_name: Mapped[str] = mapped_column(String(80))
    version: Mapped[str] = mapped_column(String(40))
    metrics: Mapped[dict | None] = mapped_column(JSON)
    trained_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
