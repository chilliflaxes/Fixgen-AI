# Slim, not alpine: LightGBM and scikit-learn ship manylinux wheels that alpine's
# musl libc cannot use, so alpine would force a source build of the whole stack.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

# libgomp is LightGBM's OpenMP runtime; git is needed only if you point the
# ingester at a repository you want cloned.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 git curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Requirements first so a code change does not invalidate the dependency layer.
COPY backend/requirements.txt ./requirements.txt
RUN pip install -r requirements.txt

COPY backend/ ./backend/
COPY scripts/ ./scripts/
COPY sandbox_project/ ./sandbox_project/
COPY data/ ./data/

# Patch validation runs pytest inside a copy of the sandbox repo, so pytest has
# to exist in this image even though it is not an application dependency.
RUN pip install pytest

# Run as a non-root user. The patch validator executes code from the repo under
# test, so the blast radius of a bad patch should not include root.
RUN useradd --create-home --uid 1000 fixgen \
    && mkdir -p /app/ml-artifacts \
    && chown -R fixgen:fixgen /app
USER fixgen

WORKDIR /app/backend
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD curl -fsS http://localhost:8000/health || exit 1

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
