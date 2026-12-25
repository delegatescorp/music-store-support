"""Start the Music Store Support chat app:  python app.py"""
from __future__ import annotations

import logging
import sys

from src.config import get_settings
from src.db import health_check
from src.graph.builder import build_graph
from src.llm.factory import MissingAPIKeyError
from src.observability.logging import setup_logging
from src.observability.tracing import get_tracing_client
from src.rag import get_knowledge_base
from src.ui import build_ui

log = logging.getLogger("app")


def main() -> int:
    settings = get_settings()
    setup_logging(settings.log_level, settings.log_dir)

    health = health_check()  # downloads Chinook on first run, then uses the cached copy
    if health["status"] != "ok":
        log.error("database not ready", extra={"fields": health})
        print("The Chinook database could not be loaded. Check your internet connection and CHINOOK_SQL_URL.")
        return 1
    log.info("database ready", extra={"fields": health})

    try:  # builds the help-center index on first run (and after an article changes), then reuses it
        kb = get_knowledge_base()
        log.info("knowledge base ready", extra={"fields": {
            "chunks": len(kb.chunks), "embedder": kb.embedder.name, "rebuilt": kb.rebuilt}})
    except Exception as exc:  # noqa: BLE001 - the help agent reports it; music and invoices still work
        log.warning("knowledge base not ready: help-center answers are unavailable",
                    extra={"fields": {"reason": f"{type(exc).__name__}: {exc}"}})

    try:
        graph = build_graph()
    except MissingAPIKeyError as exc:
        print(exc)
        return 1

    if get_tracing_client():  # checks LangSmith once, at startup, and warns if it can't be used
        log.info("tracing is on", extra={"fields": {"project": settings.langsmith_project}})

    demo = build_ui(graph)
    # Several customers can chat at once; each tab is its own thread, so their turns never mix.
    demo.queue(default_concurrency_limit=8)
    demo.launch(server_name=settings.gradio_server_name, server_port=settings.gradio_server_port)
    return 0


if __name__ == "__main__":
    sys.exit(main())
