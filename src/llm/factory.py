"""The only place chat-model clients are created. Every agent and node calls get_llm()."""
from __future__ import annotations

import logging
from functools import lru_cache

from langchain_anthropic import ChatAnthropic
from langchain_core.language_models import BaseChatModel
from langchain_openai import ChatOpenAI

from src.config import Settings, get_settings
from src.llm.resilient import Provider, ResilientChatModel

log = logging.getLogger(__name__)

PROVIDERS = ("openai", "anthropic")
UNREACHABLE_URL = "http://127.0.0.1:9/v1"  # used only by DEMO_FORCE_PRIMARY_FAILURE


class MissingAPIKeyError(RuntimeError):
    pass


def _openai(settings: Settings, broken: bool) -> BaseChatModel:
    return ChatOpenAI(
        model=settings.openai_model,
        temperature=settings.openai_temperature,
        api_key=settings.openai_api_key,
        base_url=UNREACHABLE_URL if broken else settings.openai_base_url,
        timeout=settings.llm_timeout_seconds,
        max_tokens=settings.llm_max_tokens,
        max_retries=0,  # ResilientChatModel retries, so every attempt shows up in the logs and traces
    )


def _anthropic(settings: Settings, broken: bool) -> BaseChatModel:
    # No temperature: current Claude models reject it. Effort is their equivalent control.
    options = {"effort": settings.anthropic_effort} if settings.anthropic_effort else {}
    return ChatAnthropic(
        model=settings.anthropic_model,
        api_key=settings.anthropic_api_key,
        timeout=settings.llm_timeout_seconds,
        max_tokens=settings.llm_max_tokens,
        max_retries=0,
        **({"base_url": UNREACHABLE_URL} if broken else {}),
        **options,
    )


_BUILDERS = {"openai": _openai, "anthropic": _anthropic}


@lru_cache(maxsize=None)
def _warn_once(message: str) -> None:
    log.warning(message)


def get_llm(role: str = "default", settings: Settings | None = None) -> ResilientChatModel:
    """Return the configured chat model: the primary provider, then the other one if its key is set.

    ``role`` names the caller (supervisor, music_agent, ...) and is attached to every model call,
    so traces and logs show which part of the app made it.
    """
    settings = settings or get_settings()
    primary = settings.llm_primary
    if primary not in PROVIDERS:
        raise ValueError(f"LLM_PRIMARY must be 'openai' or 'anthropic', not {primary!r}")
    keys = {"openai": settings.openai_api_key, "anthropic": settings.anthropic_api_key}
    if not keys[primary]:
        name = f"{primary.upper()}_API_KEY"
        raise MissingAPIKeyError(f"{name} is not set. Copy .env.example to .env and add your key.")

    if settings.demo_force_primary_failure:
        _warn_once("DEMO_FORCE_PRIMARY_FAILURE is on: every call to the primary model will fail")
    providers = [Provider(primary, _BUILDERS[primary](settings, settings.demo_force_primary_failure))]

    secondary = next(p for p in PROVIDERS if p != primary)
    if keys[secondary]:
        providers.append(Provider(secondary, _BUILDERS[secondary](settings, False)))
    else:
        _warn_once(f"model fallback is off: {secondary.upper()}_API_KEY is not set")
    return ResilientChatModel(providers=providers, role=role, max_retries=settings.llm_max_retries)
