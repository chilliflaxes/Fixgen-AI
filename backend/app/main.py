"""FastAPI application entry point.

Run:  uvicorn app.main:app --reload --port 8000
Docs: http://localhost:8000/docs   (auto-generated OpenAPI — show this in the viva)
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.api.routes import auth, bugs, feedback, ingest, metrics
from app.config import settings
from app.core.ratelimit import rate_limit_middleware
from app.database import init_db

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("fixgen")


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    log.info("FixGen AI API ready | db=%s", settings.database_url.split("@")[-1])
    yield
    from app.ml.registry import ML

    ML.persist_indexes()
    log.info("indexes flushed to disk")


app = FastAPI(
    title="FixGen AI",
    description=(
        "Intelligent Bug Triage and Patch Generation Framework.\n\n"
        "Layer 1 ingestion + NLP · Layer 2 severity/dedup/ranking · "
        "Layer 3 graph fault localisation · Layer 4 RAG patch generation · "
        "Layer 5 human-in-the-loop learning."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_list,   # explicit origins, never "*"
    allow_credentials=True,
    allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
)
app.middleware("http")(rate_limit_middleware)


@app.exception_handler(RequestValidationError)
async def validation_handler(request: Request, exc: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={"detail": "Invalid request", "errors": exc.errors()[:5]},
    )


@app.exception_handler(HTTPException)
async def http_handler(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail},
                        headers=getattr(exc, "headers", None))


@app.exception_handler(Exception)
async def unhandled_handler(request: Request, exc: Exception):
    # Log the trace server-side; never leak internals to the client.
    log.exception("unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(status_code=500, content={"detail": "Internal server error"})


@app.get("/health", tags=["health"])
def health():
    return {"status": "ok", "service": settings.app_name, "version": app.version}


api = settings.api_v1_prefix
app.include_router(auth.router, prefix=api)
app.include_router(bugs.router, prefix=api)
app.include_router(ingest.router, prefix=api)
app.include_router(feedback.router, prefix=api)
app.include_router(metrics.router, prefix=api)
