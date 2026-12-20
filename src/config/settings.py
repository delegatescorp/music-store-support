"""Application settings, read once from environment variables (.env in development)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

DEFAULT_CHINOOK_URL = (
    "https://raw.githubusercontent.com/lerocha/chinook-database/master/"
    "ChinookDatabase/DataSources/Chinook_Sqlite.sql"
)


def _env(name: str, default: str | None = None) -> str | None:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None
    openai_model: str
    openai_base_url: str | None
    openai_temperature: float
    chinook_sql_url: str
    data_dir: Path
    memory_backend: str
    memory_db_path: Path
    verify_max_attempts: int
    log_level: str
    log_dir: Path
    gradio_server_name: str
    gradio_server_port: int

    @property
    def chinook_sql_path(self) -> Path:
        return self.data_dir / "Chinook_Sqlite.sql"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load .env (if present) and build the settings object. Cached for the process."""
    load_dotenv()
    return Settings(
        openai_api_key=_env("OPENAI_API_KEY"),
        openai_model=_env("OPENAI_MODEL", "gpt-4o-mini"),
        openai_base_url=_env("OPENAI_BASE_URL"),
        openai_temperature=float(_env("OPENAI_TEMPERATURE", "0")),
        chinook_sql_url=_env("CHINOOK_SQL_URL", DEFAULT_CHINOOK_URL),
        data_dir=Path(_env("DATA_DIR", "data")),
        memory_backend=_env("MEMORY_BACKEND", "sqlite"),
        memory_db_path=Path(_env("MEMORY_DB_PATH", "data/memory.sqlite")),
        verify_max_attempts=int(_env("VERIFY_MAX_ATTEMPTS", "0")),
        log_level=_env("LOG_LEVEL", "INFO").upper(),
        log_dir=Path(_env("LOG_DIR", "logs")),
        gradio_server_name=_env("GRADIO_SERVER_NAME", "127.0.0.1"),
        gradio_server_port=int(_env("GRADIO_SERVER_PORT", "7860")),
    )
