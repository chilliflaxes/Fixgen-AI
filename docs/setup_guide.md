# Setup guide

Everything here runs offline. No API key, no GPU, no downloads at runtime.

---

## 1 · Prerequisites

| Need | Version | Check with |
|---|---|---|
| Python | 3.11 or newer | `python --version` |
| Node | 20 or newer | `node --version` |
| pip | any recent | `pip --version` |

On Ubuntu, if `python3.11-venv` is missing:

```bash
sudo apt install python3.11-venv python3-pip
```

Optional, for the Docker route: Docker 24+ with Compose v2.

---

## 2 · Get the code and set the secret

```bash
git clone <your-repo-url> fixgen-ai
cd fixgen-ai
cp .env.example .env
```

Generate a signing key and paste it into `.env` as `JWT_SECRET`:

```bash
python -c "import secrets; print(secrets.token_urlsafe(48))"
```

The API refuses to start on the shipped placeholder when
`FIXGEN_ALLOW_DEFAULT_SECRET=0`, because a known signing key means anyone can mint
an admin token.

---

## 3 · Backend dependencies

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r backend/requirements.txt
```

This installs FastAPI, SQLAlchemy, scikit-learn, LightGBM, NetworkX and pytest.
Roughly 200 MB, one to two minutes.

### Optional: the transformer backends

```bash
pip install -r backend/requirements-ml.txt
```

Adds torch, transformers, sentence-transformers, faiss-cpu, hdbscan and umap-learn
— about 2.5 GB, and it downloads model weights on first use. **You do not need
this.** Every number in the evaluation was produced without it. Install it only if
you want to demonstrate the transformer path, and note that
`/api/metrics/system` will then report `sentence-transformers/all-MiniLM-L6-v2`
instead of `lite:tfidf-svd:384`.

---

## 4 · Build the data, models and indexes

Six commands, once, in order. About two minutes total.

```bash
python scripts/make_sample_data.py    # generate the corpora
python scripts/seed_db.py             # schema + load reports and fixes
python scripts/train_models.py        # fit classifiers and the ranker
python scripts/build_graph.py         # parse the sandbox repo into a call graph
python scripts/build_indexes.py       # embed everything, cluster duplicates
python scripts/triage_corpus.py       # run the pipeline across all 700 reports
```

What each one leaves behind:

| Script | Output |
|---|---|
| `make_sample_data.py` | `data/bug_reports.csv` (700), `data/historical_fixes.csv` (160) |
| `seed_db.py` | `data/fixgen.db` with 14 tables and 2 users |
| `train_models.py` | `ml-artifacts/models/*.joblib`, `ltr_lightgbm.txt` |
| `build_graph.py` | `ml-artifacts/models/graph_project_1.pkl` |
| `build_indexes.py` | `ml-artifacts/indexes/{bug,fix}_index.npy` + metadata |
| `triage_corpus.py` | 700 triage rows, 445 duplicate links, patches for the top of the queue |

**`triage_corpus.py` is the one people forget.** `seed_db.py` only stores reports;
it does not triage them. Skip this step and the UI loads with an empty-looking
queue where every priority is 0.00.

Useful flags:

```bash
python scripts/seed_db.py --reset              # drop every table first
python scripts/triage_corpus.py --patch-top 0  # triage only, skip patch generation
python scripts/triage_corpus.py --limit 100    # quick pass for a rehearsal
```

---

## 5 · Run it

Two terminals.

**Terminal 1 — API**

```bash
cd backend
uvicorn app.main:app --reload
```

Serves on `http://localhost:8000`. Interactive docs at `/docs`.

**Terminal 2 — UI**

```bash
cd frontend
npm install
npm run dev
```

Serves on `http://localhost:5173`. Vite proxies `/api` to port 8000, so the
browser never makes a cross-origin request and CORS never comes up in
development.

Sign in with `engineer@fixgen.ai` / `FixGen@2026`.

---

## 6 · Verify it works

```bash
pytest tests/ -q
```

Expect **41 passed** in about 11 seconds. If the integration tests pass, patch
validation is genuinely running pytest against generated patches — that is the
claim the whole project rests on.

Then the demo:

```bash
python scripts/demo_walkthrough.py
```

---

## Docker route

```bash
docker compose up --build
```

Then populate, once:

```bash
docker compose exec api python ../scripts/seed_db.py
docker compose exec api python ../scripts/train_models.py
docker compose exec api python ../scripts/build_graph.py
docker compose exec api python ../scripts/build_indexes.py
docker compose exec api python ../scripts/triage_corpus.py
```

UI on `http://localhost:3000`, API on `http://localhost:8000`. Postgres replaces
SQLite; its port is deliberately not published, since nothing outside the compose
network needs it.

---

## Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| `ModuleNotFoundError: app` | Running a script from the wrong directory | Scripts run from the repo root; uvicorn runs from `backend/` |
| `RuntimeError: JWT_SECRET is still the placeholder` | `.env` not filled in | Generate a secret and set `JWT_SECRET` |
| Queue is empty, all priorities 0.00 | `triage_corpus.py` never ran | `python scripts/triage_corpus.py` |
| `no such table: bug_reports` | `seed_db.py` never ran | `python scripts/seed_db.py` |
| Localisation returns nothing | Call graph not built | `python scripts/build_graph.py` |
| No patches, ever | Fix index empty, or floor too high | `python scripts/build_indexes.py`; check `retrieval_floor` |
| Log: *"built with encoder X but active encoder is Y"* | Indexes built with a different encoder — often after installing `requirements-ml.txt` | `python scripts/build_indexes.py` to rebuild |
| `npm run dev` → API calls 404 | Backend not running | Start uvicorn in the other terminal |
| CORS error in the browser console | UI on a port not in the allowlist | Add it to `CORS_ORIGINS` in `.env` |
| 401 on every request after a while | Token expired (24h default) | Sign out and in; or raise `jwt_expire_minutes` |
| 429 on login | Rate limit — 10 attempts per minute | Wait for the window in `Retry-After` |
| `libgomp.so.1: cannot open shared object file` | LightGBM's OpenMP runtime missing | `sudo apt install libgomp1` |
| Patch validation times out | Test suite slower than the 120s ceiling | Raise `timeout` in `validator.py` |
| `sqlite3.OperationalError: database is locked` | Two writers on SQLite | Stop the other process, or switch to Postgres via `DATABASE_URL` |
| Docker: `JWT_SECRET` required error at startup | Compose reads `.env` from the repo root | Ensure `.env` exists before `docker compose up` |
| Frontend build warns about chunk size | Recharts is large | Already split into its own chunk; the warning is informational |

---

## Pointing it at your own repository

The sandbox is a stand-in. To triage bugs against real code:

1. Set `SANDBOX_REPO=/path/to/your/repo` in `.env`.
2. Rebuild the graph: `python scripts/build_graph.py`.
3. Ingest real issues: `POST /api/ingest/github` with `{"repo": "owner/name"}`.

Two caveats. Patch validation runs your test suite, so it needs to be runnable
with `pytest` from the repo root. And the validator *executes code from that
repository* — fine for a project you trust, but pointing it at an arbitrary repo
would need a real sandbox: a container per run, no network, read-only mount.
