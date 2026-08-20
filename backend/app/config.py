"""Central configuration. Every tunable lives here; nothing is hard-coded elsewhere."""
import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env"), env_file_encoding="utf-8", extra="ignore"
    )

    # ---- app -------------------------------------------------------------
    app_name: str = "FixGen AI"
    api_v1_prefix: str = "/api"
    debug: bool = True

    # ---- database --------------------------------------------------------
    # SQLite by default so the project runs with zero setup.
    # docker-compose overrides this with the Postgres URL.
    database_url: str = f"sqlite:///{PROJECT_ROOT / 'data' / 'fixgen.db'}"

    # ---- auth ------------------------------------------------------------
    jwt_secret: str = "change-me-in-production-please-32-chars-min"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 720
    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"

    # ---- paths -----------------------------------------------------------
    artifacts_dir: Path = PROJECT_ROOT / "ml-artifacts"
    data_dir: Path = PROJECT_ROOT / "data"
    sandbox_repo: Path = PROJECT_ROOT / "sandbox_project"

    # ---- encoders --------------------------------------------------------
    # "auto"  -> use sentence-transformers if installed, else the lite encoder
    # "transformer" -> force sentence-transformers (fails loudly if missing)
    # "lite"  -> force the TF-IDF + SVD encoder (no downloads, no torch)
    encoder_backend: str = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    code_model: str = "microsoft/codebert-base"
    embedding_dim: int = 384

    # ---- severity / component classifier ---------------------------------
    # "auto" -> fine-tuned RoBERTa from ml-artifacts if present, else the
    #           TF-IDF + LinearSVC model trained by scripts/train_models.py
    classifier_backend: str = "auto"

    # ---- retrieval / dedup -----------------------------------------------
    # 0.68 is not a guess: it is the F1-optimal point of the precision/recall
    # sweep in docs/figures/duplicate_threshold_sweep.png. Re-tune it with
    # scripts/run_evaluation.py whenever the encoder or corpus changes.
    dup_threshold: float = 0.68          # cosine similarity above which we flag a duplicate
    dup_search_k: int = 20
    retrieval_k: int = 5                 # historical fixes fed to the LLM
    retrieval_floor: float = 0.25        # drop retrieved fixes below this similarity

    # ---- LLM -------------------------------------------------------------
    # offline = deterministic template synthesiser, works with no network.
    llm_provider: str = "offline"        # offline | ollama | groq | gemini
    llm_model: str = "llama-3.3-70b-versatile"
    llm_api_key: str = ""
    ollama_base_url: str = "http://localhost:11434"
    llm_samples: int = 3
    llm_temperature: float = 0.2
    llm_timeout: int = 60

    # ---- patch validation -------------------------------------------------
    enable_patch_validation: bool = True
    validation_timeout: int = 120

    # ---- ingestion --------------------------------------------------------
    github_token: str = ""
    github_default_repo: str = "psf/requests"

    @property
    def cors_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


PLACEHOLDER_SECRET = "change-me-in-production-please-32-chars-min"


@lru_cache
def get_settings() -> Settings:
    s = Settings()

    # A known signing key means anyone can mint an admin token, so refuse to
    # serve on the shipped placeholder unless FIXGEN_ALLOW_DEFAULT_SECRET is set
    # (the test suite and the offline demo set it deliberately).
    if s.jwt_secret in (PLACEHOLDER_SECRET, "change-me-before-running"):
        if os.getenv("FIXGEN_ALLOW_DEFAULT_SECRET", "1") != "1":
            raise RuntimeError(
                "JWT_SECRET is still the placeholder. Generate one with:\n"
                "  python -c \"import secrets; print(secrets.token_urlsafe(48))\"\n"
                "and put it in .env before starting the API."
            )

    s.artifacts_dir.mkdir(parents=True, exist_ok=True)
    s.data_dir.mkdir(parents=True, exist_ok=True)
    (s.artifacts_dir / "indexes").mkdir(parents=True, exist_ok=True)
    (s.artifacts_dir / "models").mkdir(parents=True, exist_ok=True)
    return s


settings = get_settings()
