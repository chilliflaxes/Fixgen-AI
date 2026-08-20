# API reference

Base URL `http://localhost:8000`. Every route is prefixed `/api` except `/health`.

Interactive docs, generated from the code and always current, are at
**http://localhost:8000/docs**.

## Authentication

Every endpoint except `/health` and the two auth entry points requires a bearer
token:

```
Authorization: Bearer <access_token>
```

Tokens are HS256 JWTs carrying `sub` (user id), `role` and `exp`. They expire
after `jwt_expire_minutes` (default 1440). A 401 from any endpoint means the
token is missing, malformed or expired — the frontend's axios interceptor
handles this by clearing storage and redirecting to `/login`.

## Rate limits

Applied per client IP by a sliding window in `app/core/ratelimit.py`. Exceeding a
limit returns **429** with a `Retry-After` header.

| Route | Limit |
|---|---|
| `POST /api/auth/login` | 10 / 60s |
| `POST /api/auth/register` | 5 / 300s |
| `POST /api/bugs` | 30 / 60s |
| `POST /api/ingest/*` | 10 / 60s |

Login is limited because it is the one endpoint where guessing pays. Registration
is limited harder because it writes rows.

---

## Health

### `GET /health`

No authentication. Intended for a load balancer or the Docker healthcheck.

```json
{ "status": "ok", "app": "FixGen AI", "database": "connected" }
```

---

## Auth

### `POST /api/auth/register`

The first account created becomes `admin`; every later one is `engineer`.

**Request**
```json
{ "email": "you@example.com", "password": "AtLeast8Chars", "full_name": "Your Name" }
```

**Response 200**
```json
{
  "access_token": "eyJhbGci...",
  "token_type": "bearer",
  "user": { "id": 3, "email": "you@example.com", "full_name": "Your Name", "role": "engineer" }
}
```

**422** — password shorter than 8 characters, or the email is not an email.
**409** — that email already exists.

### `POST /api/auth/login`

**Request**
```json
{ "email": "engineer@fixgen.ai", "password": "FixGen@2026" }
```

**Response 200** — identical shape to register.

**401** — wrong password *or* no such account. The message is deliberately
identical in both cases; distinguishing them is how an attacker enumerates valid
email addresses.

### `GET /api/auth/me`

**Response 200**
```json
{ "id": 2, "email": "engineer@fixgen.ai", "full_name": "Aastha Singh", "role": "engineer" }
```

---

## Projects

### `GET /api/projects`

```json
[{ "id": 1, "name": "calcx", "language": "python", "repo_url": null, "graph_built_at": "2026-08-19T11:20:04Z" }]
```

`graph_built_at` being null means `scripts/build_graph.py` has not run, and
localisation will return nothing.

---

## Bugs

### `GET /api/bugs`

The triage queue. Priority-ordered, filterable, paginated.

| Parameter | Type | Default | Meaning |
|---|---|---|---|
| `status` | string | — | `open`, `triaged`, `resolved` |
| `severity` | string | — | Filter on the *predicted* severity |
| `component` | string | — | Filter on the predicted component |
| `q` | string | — | Substring match on title and description |
| `project_id` | int | — | Restrict to one project |
| `hide_duplicates` | bool | `false` | Fold duplicates into their master |
| `limit` | int | 50 | 1–200 |
| `offset` | int | 0 | |

`hide_duplicates` is the one that matters in a demo: it collapses 700 reports to
368 distinct pieces of work.

**Response 200**
```json
{
  "total": 368,
  "items": [
    {
      "id": 517,
      "title": "Negative indices are silently accepted and then crash the export",
      "status": "triaged",
      "reporter": "priya.n",
      "source_platform": "dataset",
      "reported_at": "2026-04-02T09:14:00Z",
      "pred_severity": "Blocker",
      "severity_conf": 0.71,
      "pred_component": "Series",
      "priority_score": 6.89,
      "duplicate_of": null,
      "duplicate_similarity": null,
      "patch_count": 1
    }
  ]
}
```

### `GET /api/bugs/{bug_id}`

Everything the system knows about one bug, in one round trip — this is what the
detail page renders.

**Response 200** (abbreviated)
```json
{
  "id": 517,
  "project_id": 1,
  "title": "...",
  "description": "...",
  "stack_trace": "Traceback (most recent call last):\n...",
  "status": "triaged",
  "reported_at": "2026-04-02T09:14:00Z",
  "true_severity": "Blocker",
  "true_component": "Series",
  "true_fault_file": "calcx/series.py",
  "triage": {
    "pred_severity": "Blocker",
    "severity_conf": 0.71,
    "severity_dist": { "Blocker": 0.71, "Critical": 0.18, "Major": 0.07 },
    "pred_component": "Series",
    "component_conf": 0.64,
    "component_topk": [["Series", 0.64], ["Statistics", 0.21], ["Evaluator", 0.09]],
    "priority_score": 6.89,
    "cluster_id": 42,
    "human_severity": null,
    "human_component": null,
    "model_version": "tfidf-linearsvc-v1"
  },
  "duplicates": [
    { "id": 88, "master_bug_id": 301, "master_title": "...", "similarity": 0.74, "method": "embedding_knn", "confirmed": null }
  ],
  "localization": [
    { "id": 12, "node_key": "calcx.stats:mean", "file_path": "calcx/stats.py", "rank": 1, "score": 0.847,
      "evidence": { "seed": "stack_trace", "depth": 0 }, "method": "graph_ppr" }
  ],
  "patches": [
    { "id": 7, "rank": 1, "file_path": "calcx/series.py", "diff": "--- a/...\n+++ b/...\n@@ ...",
      "rationale": "The index is used without a bounds check...",
      "confidence": 0.637,
      "confidence_breakdown": { "retrieval": 0.71, "consistency": 1.0, "tests": 0.0, "prior": 0.5 },
      "retrieved_fix_ids": [44, 91, 12], "template": "bounds_guard", "llm_model": null,
      "compiles": true, "tests_passed": false, "test_output": "...", "status": "proposed" }
  ]
}
```

`true_*` fields are populated only for the seeded evaluation corpus. They are what
`scripts/run_evaluation.py` scores against and are absent for real ingested bugs.

**404** — no such bug.

### `POST /api/bugs`

File a report **and run the full pipeline synchronously**. Takes 1–3 seconds
because patch validation actually executes a test suite.

**Request**
```json
{
  "project_id": 1,
  "title": "Nightly rollup dies computing the mean when the filter matches no rows",
  "description": "The summary job aborts for tenants whose filter returns nothing.",
  "stack_trace": "Traceback (most recent call last):\n  File \"calcx/stats.py\", line 14, in mean\n    return total / len(values)\nZeroDivisionError: division by zero",
  "reporter": "you@example.com",
  "source_platform": "dataset"
}
```

**Response 200**
```json
{
  "bug_id": 701,
  "severity": "Critical",
  "component": "Statistics",
  "priority_score": 3.905,
  "duplicate_of": null,
  "duplicate_similarity": null,
  "suspect_files": ["calcx/stats.py", "calcx/series.py"],
  "patch_ids": [16],
  "elapsed_ms": 2018,
  "stages": {
    "layer1": { "exception": "ZeroDivisionError", "frames": 3, "code_blocks": 1 },
    "layer2": { "candidates": 4, "best_similarity": 0.61, "threshold": 0.68, "linked": false },
    "layer3": { "features": 10, "score": 3.905, "model": "lightgbm-lambdarank" },
    "layer4": { "seeds": 2, "method": "graph_ppr", "ranked": 2 },
    "layer5": { "retrieved": 5, "top_similarity": 0.7303, "generated": 1, "validated": 1 }
  }
}
```

The `stages` object is not decoration — it is how you show a panel that each
layer did something, and how you debug which one went wrong.

### `POST /api/bugs/{bug_id}/pipeline`

Re-run the pipeline on an existing bug, typically after retraining.

**Request**
```json
{ "force": false, "generate_patches": true }
```

Response is identical to `POST /api/bugs`.

---

## Ingestion

### `POST /api/ingest/github`

Pull issues from a public repository and normalise them into bug reports.

**Request**
```json
{ "repo": "psf/requests", "project_id": 1, "limit": 25, "state": "all" }
```

**Response 200**
```json
{ "fetched": 25, "inserted": 22, "skipped_existing": 3, "source": "github:psf/requests" }
```

Idempotent on `(source_platform, external_id)`, so re-running inserts nothing new.
Unauthenticated GitHub allows 60 requests/hour; set `GITHUB_TOKEN` for 5000.

### `POST /api/ingest/dataset`

Load a labelled CSV.

**Request**
```json
{ "path": "data/bug_reports.csv", "project_id": 1, "limit": 100 }
```

Expected columns: `title`, `description`, `stack_trace`, `severity`, `component`,
`duplicate_of`, `fault_file`, `reported_at`, `reporter`. Only `title` is required.

---

## Feedback

### `POST /api/feedback`

The learning loop's only entry point. Three actions, five targets.

**Request**
```json
{
  "bug_id": 517,
  "target_type": "patch",
  "target_id": 7,
  "action": "accept",
  "corrected_value": null,
  "comment": null
}
```

| Field | Values |
|---|---|
| `target_type` | `severity`, `component`, `duplicate`, `localization`, `patch` |
| `action` | `accept`, `edit`, `reject` |
| `corrected_value` | Required for `edit` on severity/component |

**Response 200**
```json
{
  "id": 1,
  "bug_id": 517,
  "target_type": "patch",
  "action": "accept",
  "prior_before": { "alpha": 1.0, "beta": 1.0, "mean": 0.5, "observations": 0, "ci95": [0.025, 0.975] },
  "prior_after":  { "alpha": 2.0, "beta": 1.0, "mean": 0.6667, "observations": 1, "ci95": [0.158, 0.987] },
  "corpus_size": 161,
  "message": "Patch accepted. It was embedded and appended to the retrieval corpus (now 161 fixes) — the next similar bug will retrieve it."
}
```

Three things happen on an accepted patch, and the response reports all of them:
the Beta posterior for that template moves, the LinUCB bandit's arm weights
update, and the patch is embedded and appended to the retrieval corpus so the
next similar bug can retrieve it.

Feedback on an untriaged bug returns 200 but says so in `message` rather than
silently doing nothing.

**422** — unknown `target_type` or `action`.

### `GET /api/feedback/recent`

The last 20 review events, newest first.

### `GET /api/patches/{patch_id}`

One patch candidate in full, including `test_output`.

---

## Metrics

All read-only. These back the Evidence page.

### `GET /api/metrics/stats`

```json
{
  "bugs_total": 700, "bugs_triaged": 700, "duplicates_flagged": 445,
  "patches_generated": 15, "patches_accepted": 1, "patches_validated": 8,
  "feedback_events": 1, "corpus_size": 161,
  "severity_breakdown": { "Blocker": 68, "Critical": 142, "Major": 271, "Minor": 143, "Trivial": 76 },
  "component_breakdown": { "Statistics": 155, "Evaluator": 148, "Series": 141, "Cache": 130, "Formatter": 126 }
}
```

### `GET /api/metrics/priors`

Beta posteriors per scope — the "is it learning?" evidence.

```json
[{ "scope_type": "patch_template", "scope_key": "empty_input_guard", "alpha": 2.0, "beta": 1.0, "mean": 0.6667, "observations": 1 }]
```

### `GET /api/metrics/calibration`

Reliability diagram data: predicted patch confidence against observed accept
rate. A bin sitting below the diagonal means the system was more confident than
it deserved.

### `GET /api/metrics/bandit`

LinUCB arm statistics — pulls, mean reward and the exploration bonus per arm.

### `GET /api/metrics/models`

Trained model versions with their metrics and training timestamps.

### `GET /api/metrics/evaluation`

The contents of `ml-artifacts/evaluation.json` — the last run of
`scripts/run_evaluation.py`. Returns `{"error": "..."}` if the file is absent.

### `GET /api/metrics/system`

Which backends are *actually* live right now. This is the endpoint that answers
"is this really running a transformer?" honestly.

```json
{
  "text_encoder": "lite:tfidf-svd:384",
  "code_encoder": "lite:tfidf-svd:384",
  "severity_classifier": "tfidf_linearsvc",
  "component_classifier": "tfidf_linearsvc",
  "ltr_model": "lightgbm-lambdarank",
  "faiss": false,
  "bug_index_size": 700,
  "fix_index_size": 161,
  "llm_provider": "offline",
  "llm_model": "offline-template-engine",
  "dup_threshold": 0.68,
  "retrieval_k": 5,
  "patch_validation": true,
  "ranker_feature_importance": { "severity_weight": 0.6337, "has_stack_trace": 0.1276 }
}
```

---

## Errors

Consistent shape throughout:

```json
{ "detail": "bug 999999 does not exist" }
```

Validation errors from Pydantic return the standard FastAPI array:

```json
{ "detail": [{ "loc": ["body", "password"], "msg": "String should have at least 8 characters", "type": "string_too_short" }] }
```

| Status | Meaning |
|---|---|
| 400 | Malformed request the schema could not catch |
| 401 | Missing, malformed or expired token; or wrong credentials |
| 403 | Valid token, insufficient role |
| 404 | No such resource |
| 409 | Conflict — usually a duplicate email |
| 422 | Schema validation failed |
| 429 | Rate limit exceeded; see `Retry-After` |
| 500 | Unhandled — logged with a traceback server-side, generic message to the client |

Unhandled exceptions never leak a traceback to the client. The full stack goes to
the server log; the response says only that something failed.
