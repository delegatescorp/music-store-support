"""The only place chat-model clients are created. Every agent and node calls get_llm()."""
from __future__ import annotations

from langchain_openai import ChatOpenAI

from src.config import get_settings

REQUEST_TIMEOUT_SECONDS = 60
SDK_MAX_RETRIES = 2


class MissingAPIKeyError(RuntimeError):
    pass


def get_llm(role: str = "default") -> ChatOpenAI:
    """Return the configured chat model.

    ``role`` names the caller (supervisor, music_agent, ...). It is attached as
    metadata so traces and logs show which part of the app made each call.
    Model name, base URL, temperature and key all come from environment variables.
    """
    settings = get_settings()
    if not settings.openai_api_key:
        raise MissingAPIKeyError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=settings.openai_temperature,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        timeout=REQUEST_TIMEOUT_SECONDS,
        max_retries=SDK_MAX_RETRIES,
        metadata={"role": role, "provider": "openai"},
    )
