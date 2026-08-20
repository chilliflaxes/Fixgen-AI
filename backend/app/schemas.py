"""Pydantic request/response models. This is the API contract."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

ORM = ConfigDict(from_attributes=True)


# --------------------------------------------------------------- auth
class UserCreate(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    full_name: str | None = Field(default=None, max_length=200)


class UserLogin(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    model_config = ORM
    id: int
    email: str
    full_name: str | None
    role: str


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user: UserOut


# --------------------------------------------------------------- projects
class ProjectOut(BaseModel):
    model_config = ORM
    id: int
    name: str
    language: str
    repo_url: str | None
    graph_built_at: datetime | None


# --------------------------------------------------------------- bugs
class BugCreate(BaseModel):
    project_id: int = 1
    title: str = Field(min_length=3, max_length=500)
    description: str = Field(default="", max_length=20000)
    stack_trace: str | None = Field(default=None, max_length=20000)
    reporter: str | None = Field(default=None, max_length=200)
    source_platform: Literal["github", "jira", "dataset"] = "dataset"
    external_id: str | None = None


class TriageOut(BaseModel):
    model_config = ORM
    pred_severity: str | None
    severity_conf: float
    severity_dist: dict | None
    pred_component: str | None
    component_conf: float
    component_topk: list | None
    priority_score: float
    cluster_id: int | None
    human_severity: str | None
    human_component: str | None
    model_version: str | None


class DuplicateOut(BaseModel):
    id: int
    master_bug_id: int
    master_title: str
    similarity: float
    method: str
    confirmed: bool | None


class LocalizationOut(BaseModel):
    model_config = ORM
    id: int
    node_key: str
    file_path: str
    rank: int
    score: float
    evidence: dict | None
    method: str


class RetrievedFixOut(BaseModel):
    id: int
    bug_description: str
    root_cause: str | None
    file_path: str | None
    diff: str
    similarity: float
    source: str


class PatchOut(BaseModel):
    model_config = ORM
    id: int
    rank: int
    file_path: str | None
    diff: str
    rationale: str | None
    confidence: float
    confidence_breakdown: dict | None
    retrieved_fix_ids: list | None
    template: str | None
    llm_model: str | None
    compiles: bool | None
    tests_passed: bool | None
    test_output: str | None
    status: str


class BugSummary(BaseModel):
    id: int
    title: str
    status: str
    reporter: str | None
    source_platform: str
    reported_at: datetime
    pred_severity: str | None = None
    severity_conf: float | None = None
    pred_component: str | None = None
    priority_score: float | None = None
    duplicate_of: int | None = None
    duplicate_similarity: float | None = None
    patch_count: int = 0


class BugDetail(BaseModel):
    id: int
    project_id: int
    title: str
    description: str
    stack_trace: str | None
    reporter: str | None
    source_platform: str
    external_id: str | None
    status: str
    reported_at: datetime
    true_severity: str | None
    true_component: str | None
    true_fault_file: str | None
    triage: TriageOut | None
    duplicates: list[DuplicateOut]
    localization: list[LocalizationOut]
    patches: list[PatchOut]


class QueuePage(BaseModel):
    total: int
    items: list[BugSummary]


# --------------------------------------------------------------- pipeline
class PipelineRequest(BaseModel):
    force: bool = False
    generate_patches: bool = True


class PipelineResult(BaseModel):
    bug_id: int
    severity: str | None
    component: str | None
    priority_score: float
    duplicate_of: int | None
    duplicate_similarity: float | None
    suspect_files: list[str]
    patch_ids: list[int]
    elapsed_ms: int
    stages: dict[str, Any]


# --------------------------------------------------------------- ingestion
class GitHubIngestRequest(BaseModel):
    repo: str = Field(examples=["psf/requests"])
    project_id: int = 1
    limit: int = Field(default=25, ge=1, le=200)
    state: Literal["open", "closed", "all"] = "all"


class DatasetIngestRequest(BaseModel):
    path: str | None = None
    project_id: int = 1
    limit: int | None = None


class IngestResult(BaseModel):
    fetched: int
    inserted: int
    skipped_existing: int
    source: str


# --------------------------------------------------------------- feedback
class FeedbackCreate(BaseModel):
    bug_id: int
    target_type: Literal["severity", "component", "duplicate", "localization", "patch"]
    target_id: int | None = None
    action: Literal["accept", "edit", "reject"]
    corrected_value: str | None = Field(default=None, max_length=2000)
    comment: str | None = Field(default=None, max_length=2000)


class FeedbackOut(BaseModel):
    id: int
    bug_id: int
    target_type: str
    action: str
    prior_before: dict | None
    prior_after: dict | None
    corpus_size: int
    message: str


# --------------------------------------------------------------- metrics
class PriorOut(BaseModel):
    model_config = ORM
    scope_type: str
    scope_key: str
    alpha: float
    beta: float
    mean: float = 0.0
    observations: int = 0


class ModelMetricOut(BaseModel):
    model_config = ORM
    model_name: str
    version: str
    metrics: dict | None
    trained_at: datetime
    is_active: bool


class SystemStats(BaseModel):
    bugs_total: int
    bugs_triaged: int
    duplicates_flagged: int
    patches_generated: int
    patches_accepted: int
    patches_validated: int
    feedback_events: int
    corpus_size: int
    severity_breakdown: dict[str, int]
    component_breakdown: dict[str, int]
