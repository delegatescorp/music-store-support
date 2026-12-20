"""LangSmith tracing, masked and optional. Nothing here may ever break a customer's turn.

LangChain's automatic, unmasked tracing is switched off in src/config/settings.py. Traces leave the
app only through new_tracer(), whose client masks inputs, outputs, errors and metadata before sending.
"""
from __future__ import annotations

import functools
import logging
import threading
from collections.abc import Callable, Iterable
from typing import Any
from uuid import UUID

import requests
from langchain_core.tracers.langchain import LangChainTracer
from langsmith import Client, traceable
from langsmith.run_helpers import get_current_run_tree

from src.config import Settings, get_settings
from src.observability.masking import mask

log = logging.getLogger(__name__)

STARTUP_TIMEOUT_SECONDS = 3
_lock = threading.Lock()
_ready = False
_client: Client | None = None


def build_client(settings: Settings) -> Client | None:
    """A masking client, or None (with one warning) when tracing is off, has no key or can't be reached."""
    if not settings.langsmith_tracing:
        return None
    if not settings.langsmith_api_key:
        log.warning("tracing is off: LANGSMITH_TRACING=true but LANGSMITH_API_KEY is not set")
        return None
    try:
        requests.get(f"{settings.langsmith_endpoint}/info", timeout=STARTUP_TIMEOUT_SECONDS).raise_for_status()
        return Client(
            api_url=settings.langsmith_endpoint,
            api_key=settings.langsmith_api_key,
            # An anonymizer, not hide_inputs/hide_outputs: it also covers error text and metadata.
            anonymizer=mask,
            hide_inputs=True if settings.langsmith_hide_inputs_prod and settings.app_env == "prod" else None,
        )
    except Exception as exc:
        log.warning("tracing is off: LangSmith could not be reached",
                    extra={"fields": {"endpoint": settings.langsmith_endpoint, "reason": type(exc).__name__}})
        return None


def get_tracing_client() -> Client | None:
    """The process-wide client. The startup check runs once; its result lasts until restart."""
    global _ready, _client
    with _lock:
        if not _ready:
            _client = build_client(get_settings())
            _ready = True
    return _client


def new_tracer() -> LangChainTracer | None:
    client = get_tracing_client()
    return LangChainTracer(client=client, project_name=get_settings().langsmith_project) if client else None


def annotate_run(handlers: Iterable[Any], run_id: UUID, tags: Iterable[str] = (), metadata: dict | None = None) -> None:
    """Add tags and metadata to a run that is still open, in every tracer that holds it."""
    for handler in handlers:
        try:
            run = getattr(handler, "run_map", {}).get(str(run_id))
            if run is not None:
                run.add_tags([t for t in tags if t not in (run.tags or [])])
                run.add_metadata(metadata or {})
        except Exception:
            log.warning("could not annotate trace", exc_info=True)


def trace_url(run_id: str) -> str | None:
    """Link to a finished trace. Waits for pending uploads, so use it in scripts, not during a chat turn."""
    client = get_tracing_client()
    if client is None:
        return None
    try:
        client.flush()
        return client.get_run_url(run=client.read_run(run_id), project_name=get_settings().langsmith_project)
    except Exception as exc:
        log.warning("could not build trace URL", extra={"fields": {"reason": type(exc).__name__}})
        return None


def traced(name: str, run_type: str = "chain", inputs: Callable[[dict], dict] | None = None):
    """Show a plain function as a child run of the current trace. Outside a trace it is called directly."""

    def decorate(func):
        with_trace = traceable(run_type=run_type, name=name, process_inputs=inputs)(func)

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            target = func if get_current_run_tree() is None else with_trace
            return target(*args, **kwargs)

        return wrapper

    return decorate
