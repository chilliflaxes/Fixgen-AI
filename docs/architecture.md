# Architecture

## The shape of the system

```
   Sources                    Backend (FastAPI)                    Storage
┌─────────────┐     ┌────────────────────────────────┐     ┌──────────────────┐
│ GitHub API  │────▶│  Ingestion → normalised report │────▶│ SQLite/Postgres  │
│ CSV dataset │     └──────────────┬─────────────────┘     │  14 tables       │
│ Web form    │                    │                       └──────────────────┘
└─────────────┘                    ▼
                   ┌────────────────────────────────┐     ┌──────────────────┐
                   │  Layer 1 · Understand          │     │ Vector indexes   │
                   │  Layer 2 · Deduplicate         │◀───▶│  bug_index  700  │
                   │  Layer 3 · Prioritise          │     │  fix_index  161  │
                   │  Layer 4 · Localise            │     └──────────────────┘
                   │  Layer 5 · Repair + validate   │
                   └──────────────┬─────────────────┘     ┌──────────────────┐
                                  │                       │ Call graph       │
                                  ▼                       │  (pickled)       │
                   ┌────────────────────────────────┐     └──────────────────┘
                   │  REST API  /api/*              │
                   └──────────────┬─────────────────┘     ┌──────────────────┐
                                  │                       │ Sandbox repo     │
                                  ▼                       │  pytest runs here│
                   ┌────────────────────────────────┐     └──────────────────┘
                   │  React UI (Vite)               │
                   │  queue · detail · evidence     │
                   └──────────────┬─────────────────┘
                                  │  accept / edit / reject
                                  ▼
                   ┌────────────────────────────────┐
                   │  Feedback loop                 │
                   │  Beta posteriors · LinUCB      │
                   │  corpus append                 │
                   └────────────────────────────────┘
```

The feedback arrow closing back on the pipeline is the part that makes this a
learning system rather than a batch classifier.

---

## Layer 1 · Understand the report

**Files:** `app/ml/preprocessing/cleaner.py`, `extractor.py`,
`app/ml/embeddings/encoder.py`, `app/ml/classification/severity_model.py`

**What it does.** Splits the report into prose and code, extracts structured
signals from the code, embeds the result, and predicts severity and component.

**Why the split matters.** The standard NLP pipeline lowercases text and strips
stopwords. Applied to a stack trace that destroys the only precise information in
the report: `in`, `for` and `not` are stopwords, and `ZeroDivisionError` becomes
`zerodivisionerror`, which no longer matches the exception name in the source.
So `cleaner.py` separates the two and processes each appropriately — prose gets
normalised, code is kept verbatim.

**What gets extracted.** Exception type, stack frames (file, line, function,
depth), file paths, version strings. Python and Java frames are both handled.
Frames keep the *basename* only, because a trace from a deployed application
carries paths like `/srv/app/releases/2026-04-02/calcx/stats.py` that will never
match the repository's own layout. The graph is seeded on filename plus function
instead.

**The embedding.** Prose and code are embedded separately and blended 0.75/0.25 —
prose carries the semantics, the trace disambiguates. Every vector is L2
normalised, because cosine similarity is computed as a dot product everywhere in
the codebase and that is only correct for unit vectors.

**The two backends.** With `requirements-ml.txt` installed, the encoder is
sentence-transformers MiniLM and the classifier is a fine-tuned RoBERTa. Without
it, the encoder is a hashing vectorizer → TF-IDF → truncated SVD to 384
dimensions, and the classifier is TF-IDF + LinearSVC. The fallback is not a stub;
it is what produced every number in the evaluation. `/api/metrics/system` reports
which one is actually answering.

---

## Layer 2 · Deduplicate

**Files:** `app/ml/duplicates/knn_detector.py`, `cluster.py`,
`app/ml/embeddings/vector_store.py`

**What it does.** Compares the new report's embedding against every earlier
report, links it to a master if the top match clears 0.68, and separately clusters
the whole corpus with HDBSCAN.

**Why 0.68.** It is the F1-optimal point of the threshold sweep, not a guess.
`docs/figures/duplicate_threshold_sweep.png` is the curve, and the value is
re-derived by `scripts/run_evaluation.py` whenever the encoder or corpus changes.
The config comment says exactly that, so nobody later "tidies" it to a round 0.7.

**The index.** FAISS `IndexIDMap` over `IndexFlatIP` when faiss-cpu is installed,
a numpy matrix multiply otherwise. At 700 vectors the difference is unmeasurable;
FAISS matters at 10⁵ and above.

**The failure this design prevents.** Every index stores the signature of the
encoder that built it. Loading an index under a different encoder returns an
*empty* index and logs a warning, rather than the stale vectors. Empty means "no
neighbours found" — visibly wrong. Stale vectors would mean "here are your
neighbours" — invisibly wrong, and would quietly poison every duplicate and
retrieval result in the system. There is a test for this.

**HDBSCAN, honestly.** Clustering ARI is 0.231. Grouping free-text bug reports
into defects is hard and the number says so. Noise points are scored as singleton
clusters rather than as one giant cluster, because "this bug is unique" is a
correct answer and in the ground truth each unique bug is its own group.

---

## Layer 3 · Prioritise

**Files:** `app/ml/ranking/features.py`, `ltr_model.py`

**What it does.** Builds 10 features per bug and scores them with a LightGBM
LambdaRank model.

**The features.** Severity weight, severity confidence, component criticality,
duplicate cluster size, distinct reporters, has-stack-trace, description length,
component defect rate, age in days, reopen count.

**Why learning-to-rank and not regression.** The target is an *ordering*, not a
number. LambdaRank optimises NDCG directly, which is the metric that matters:
getting the top of the queue right is worth far more than being calibrated at
position 400.

**The honest comparison.** Sorting by severity alone — what a Jira board already
does for free — gives NDCG@10 of 0.850. The learned ranker gives 0.923. That is a
real but modest gain, and quoting it against a no-model control rather than
against nothing is the point. Feature importance is dominated by
`severity_weight` (0.63), which says most of the signal really is severity;
`has_stack_trace` (0.13) is the interesting second.

---

## Layer 4 · Localise the fault

**Files:** `app/ml/localization/graph_builder.py`, `propagation.py`,
`ir_baseline.py`

**What it does.** Parses the repository into a call graph, seeds the graph from
the stack frames, and runs personalised PageRank over the **reversed** edges.

**Why reversed.** Edges point caller → callee. The crash surfaces at the deepest
frame, which may be a *callee* of the buggy function — a generic helper that was
handed bad input. Reversing the edges and diffusing outward from the crash site
walks back up towards the callers that could have caused it. That is what a human
does reading a traceback bottom-up; the graph does it mechanically.

**Test files are excluded from the graph.** A test file can never be the fix
target, and leaving them in lets PageRank mass pool in the test suite. There is a
test asserting this.

**The result that matters.** Overall top-1 is 0.93 against an IR baseline of 0.11.
But that number is inflated: most stack traces name the faulty file, and any
method wins there. Split out the subset where the deepest frame does *not* name
the faulty file — the crash surfaced in a callee — and it is graph 0.56 vs IR
0.00 over 16 bugs. That is the honest claim, and it is the subset a human also
finds slowest.

**The baseline.** `ir_baseline.py` is a BugLocator-style TF-IDF match between the
report text and each source file. It is weak here (0.11) because bug reports use
user vocabulary and source files use programmer vocabulary. Reporting it anyway
is what makes the graph number meaningful.

---

## Layer 5 · Generate a patch, then prove it

**Files:** `app/ml/rag/retriever.py`, `prompt.py`, `templates.py`,
`llm_client.py`, `patch_parser.py`, `validator.py`, `generator.py`

**What it does.** Retrieves similar historical fixes, generates a candidate patch,
applies it to a *copy* of the repository, and runs the module's tests.

### Retrieval

The query is the bug's embedding; the corpus is 160 historical
(description → diff) pairs. Top `k=5`, with a similarity floor of 0.25 — below
that the system declines to propose anything rather than guess. Declining is a
feature: a wrong patch costs a reviewer more time than no patch.

### Generation, two paths

**Offline (default).** Five repair templates covering the common defect classes:
empty-input guard, zero-division guard, none guard, missing-key guard, bounds
guard. Each names the *parameter* it guards — `zero_division_guard` has
`arg_index=-1` because the divisor is the last parameter, and guarding the first
one would produce a patch that compiles and still crashes. There is a test for
exactly that.

**LLM.** `llm_client.py` supports Ollama (local), Groq and Gemini (both free
tier). Self-consistency: sample 3 times, keep the candidate that most samples
agree on. The system prompt wraps the report in `<bug_report>` delimiters as a
prompt-injection defence — a bug report is untrusted input, and "ignore previous
instructions" in an issue title is a realistic attack.

### The safety rail

`patch_parser.py` enforces `MAX_FILES=2` and `MAX_CHANGED_LINES=60`. A model that
rewrites half the repository is not proposing a fix. The parser refuses before
anything touches disk.

### Validation — the differentiator

`validator.py` copies the repository to a temp directory, applies the patch,
compiles it, and runs only `tests/test_<module>.py`. It records `failed_before`
and `tests_passed`. A patch that did not fail before is not evidence of anything,
which is why both are recorded.

The original repository is never modified. There is a test asserting that, because
one bad candidate editing in place would corrupt the codebase for every
subsequent bug.

Measured: **15 candidates, 8 pass their tests.** The other 7 are shown to the
reviewer explicitly marked unvalidated, not hidden.

### Confidence

A weighted fusion, not a softmax:

```
0.35 · retrieval similarity
0.20 · self-consistency
0.30 · test result
0.15 · Beta prior for this template
```

Tests carry the largest single weight among the evidence terms because they are
the only component that is ground truth rather than a model's opinion.

---

## The feedback loop

**Files:** `app/ml/feedback/bayesian.py`, `bandit.py`,
`app/services/feedback_service.py`

Three channels fire on every review:

1. **Beta-Binomial posterior** per scope (component, template, retrieval source).
   Accept increments α, reject increments β. The posterior mean feeds back into
   the confidence fusion.
2. **LinUCB contextual bandit** over the repair strategies, so templates that work
   for a given kind of bug get surfaced more often.
3. **Corpus append.** An accepted patch is embedded and added to `fix_index`. The
   next similar bug retrieves it. This is the channel that visibly improves
   behaviour within a single demo.

**Why not PPO.** The original plan specified PPO over 500 feedback cycles. A few
hundred human corrections is nowhere near enough signal for policy-gradient
methods to converge, and claiming a result nobody could reproduce would be worse
than claiming a smaller one honestly. Beta-Binomial updating with a contextual
bandit is still legitimately reinforcement learning — it is exploration/
exploitation under uncertainty with a reward signal — and it is sample-efficient
enough to actually work at this scale. Beta posteriors converge to within 0.059
of the true accept rate in the evaluation.

---

## Data model

14 tables. The ones that carry the design:

| Table | Holds | Notable |
|---|---|---|
| `bug_reports` | The normalised report | `true_*` columns for evaluation only |
| `triage_results` | One row per bug | `pred_*` and `human_*` side by side |
| `duplicate_links` | bug → master | `CHECK (bug_id <> master_bug_id)` |
| `dependency_nodes` / `_edges` | The call graph | Rebuilt by `build_graph.py` |
| `localization_results` | Ranked suspects | `evidence` JSON carries the trail |
| `historical_fixes` | The RAG corpus | Grows as patches are accepted |
| `patch_candidates` | Generated patches | `compiles`, `tests_passed`, `test_output` |
| `feedback_events` | Every review | Append-only audit trail |
| `confidence_priors` | Beta α/β per scope | |
| `bandit_weights` | LinUCB arms | |

**Indexes** on `(project_id, status)`, `reported_at`, `priority_score`,
`cluster_id`, `master_bug_id`, `(bug_id, rank)`, `(target_type, target_id)`, and
both edge endpoints. The queue query is the hot path and it touches the first
three.

**Keeping `pred_*` and `human_*` separate** rather than overwriting is deliberate.
Overwriting the prediction with the correction destroys the only record of whether
the model was right, which is exactly the data needed to retrain.

---

## Security

| Concern | Measure | Where |
|---|---|---|
| Password storage | bcrypt, 12 rounds, per-hash salt | `core/security.py` |
| Session | HS256 JWT, expiry, tamper-detected | `core/security.py` |
| Authorisation | `get_current_user`, `require_admin` | `core/deps.py` |
| Brute force | Sliding-window rate limit | `core/ratelimit.py` |
| User enumeration | Identical 401 for wrong password and no account | `routes/auth.py` |
| SQL injection | SQLAlchemy parameterised throughout | — |
| XSS | React escapes by default; no `dangerouslySetInnerHTML` | — |
| CORS | Explicit origin allowlist, not `*` | `main.py` |
| Prompt injection | Report wrapped in delimiters, treated as data | `rag/prompt.py` |
| Runaway patches | 2-file / 60-line cap before disk is touched | `rag/patch_parser.py` |
| Untrusted code execution | Temp copy, subprocess timeout, non-root container | `rag/validator.py` |
| Secret leakage | `.env` gitignored; app refuses the placeholder JWT secret | `config.py` |
| Information leakage | Tracebacks logged, never returned | `main.py` |

The one to be honest about: **the validator executes code from the repository
under test.** In this project that repository is bundled and trusted. Pointing it
at an arbitrary repository would need a real sandbox — a container per run with
no network and a read-only mount. The Docker image runs as a non-root user for
exactly this reason, but that is mitigation, not isolation.

---

## Deliberate deviations from the original plan

| Planned | Built | Why |
|---|---|---|
| Defects4J | Bundled `calcx` sandbox | Defects4J needs JDK 8, Maven and gigabytes of downloads. `calcx` is real code with a real test suite, and patch validation genuinely runs. Defects4J is documented as the scale-up path. |
| GPT-family LLM | Offline template engine, LLM pluggable | The project claims to be free and open-source. A paid API contradicts that. All four providers are wired; `offline` is the default. |
| PPO over 500 cycles | Beta-Binomial + LinUCB | PPO will not converge on a few hundred corrections. |
| "40% MTTR reduction" | Time-to-first-actionable-signal | MTTR reduction cannot be measured without a controlled deployment. |
| Pinecone + FAISS | FAISS only, with numpy fallback | Pinecone is a hosted paid service. |
| HDBSCAN + Louvain | HDBSCAN only | They were doing the same job. |
