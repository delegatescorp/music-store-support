"""Application settings, read once from environment variables (.env in development)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv
from langsmith.utils import get_env_var

DEFAULT_CHINOOK_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/master/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


def _flag(name: str) -> bool:
    return (_env(name, "false") or "").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_model: str
    openai_base_url: str | None
    openai_temperature: float
    anthropic_api_key: str | None
    anthropic_model: str
    anthropic_effort: str | None
    llm_primary: str
    llm_max_retries: int
    llm_timeout_seconds: float
    llm_max_tokens: int
    demo_force_primary_failure: bool
    chinook_sql_url: str
    data_dir: Path
    memory_backend: str
    memory_db_path: Path
    verify_max_attempts: int
    log_level: str
    log_dir: Path
    log_payload_max_chars: int
    embedding_provider: str
    embedding_model: str
    chroma_dir: Path
    rag_top_k: int
    rag_max_distance: float
    rag_keyword_weight: float
    rag_vector_weight: float
    langsmith_tracing: bool
    langsmith_api_key: str | None
    langsmith_project: str
    langsmith_endpoint: str
    langsmith_hide_inputs_prod: bool
    app_env: str
    app_version: str
    gradio_server_name: str
    gradio_server_port: int

    @property
    def chinook_sql_path(self) -> Path:
        return self.data_dir / "Chinook_Sqlite.sql"


def _turn_off_automatic_tracing() -> None:
    """LangChain traces by itself, unmasked, when these variables are 'true'. Switch that off.

    Traces are sent only by the masked tracer in src/observability/tracing.py.
    """
    for name in ("LANGSMITH_TRACING", "LANGSMITH_TRACING_V2", "LANGCHAIN_TRACING", "LANGCHAIN_TRACING_V2"):
        os.environ[name] = "false"
    get_env_var.cache_clear()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load .env (if present) and build the settings object. Cached for the process."""
    load_dotenv()
    settings = Settings(
        openai_api_key=_env("OPENAI_API_KEY"),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        openai_base_url=_env("OPENAI_BASE_URL"),
        openai_temperature=float(_env("OPENAI_TEMPERATURE", "0")),
        anthropic_api_key=_env("ANTHROPIC_API_KEY"),
        anthropic_model=_env("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
        anthropic_effort=os.environ.get("ANTHROPIC_EFFORT", "low").strip() or None,  # empty = don't send it
        llm_primary=_env("LLM_PRIMARY", "openai").strip().lower(),
        llm_max_retries=int(_env("LLM_MAX_RETRIES", "2")),
        llm_timeout_seconds=float(_env("LLM_TIMEOUT_SECONDS", "30")),
        llm_max_tokens=int(_env("LLM_MAX_TOKENS", "4096")),
        demo_force_primary_failure=_flag("DEMO_FORCE_PRIMARY_FAILURE"),
        chinook_sql_url=_env("CHINOOK_SQL_URL", DEFAULT_CHINOOK_URL),
        data_dir=Path(_env("DATA_DIR", "data")),
        memory_backend=_env("MEMORY_BACKEND", "sqlite"),
        memory_db_path=Path(_env("MEMORY_DB_PATH", "data/memory.sqlite")),
        verify_max_attempts=int(_env("VERIFY_MAX_ATTEMPTS", "0")),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
        log_dir=Path(_env("LOG_DIR", "logs")),
        log_payload_max_chars=int(_env("LOG_PAYLOAD_MAX_CHARS", "2000")),
        embedding_provider=_env("EMBEDDING_PROVIDER", "local").strip().lower(),
        embedding_model=_env("EMBEDDING_MODEL", "text-embedding-3-small"),
        chroma_dir=Path(_env("CHROMA_DIR", str(Path(_env("DATA_DIR", "data")) / "chroma"))),
        rag_top_k=int(_env("RAG_TOP_K", "4")),
        rag_max_distance=float(_env("RAG_MAX_DISTANCE", "0.8")),
        rag_keyword_weight=float(_env("RAG_KEYWORD_WEIGHT", "1.0")),
        rag_vector_weight=float(_env("RAG_VECTOR_WEIGHT", "1.0")),
        langsmith_tracing=_flag("LANGSMITH_TRACING"),
        langsmith_api_key=_env("LANGSMITH_API_KEY"),
        langsmith_project=_env("LANGSMITH_PROJECT", "music-store-support-dev"),
        langsmith_endpoint=_env("LANGSMITH_ENDPOINT", "https://api.smith.langchain.com").rstrip("/"),
        langsmith_hide_inputs_prod=_flag("LANGSMITH_HIDE_INPUTS_PROD"),
        app_env=_env("APP_ENV", "dev"),
        app_version=_env("APP_VERSION", "1.0.0"),
        gradio_server_name=_env("GRADIO_SERVER_NAME", "127.0.0.1"),
        gradio_server_port=int(_env("GRADIO_SERVER_PORT", "7860")),
    )
    _turn_off_automatic_tracing()
    return settings
