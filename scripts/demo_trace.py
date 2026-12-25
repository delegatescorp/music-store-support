"""Demo of tracing and the model fallback, with real models (costs a few cents).

    python scripts/demo_trace.py

Runs a music question, an invoice question, and the music question again with the primary model
forced to fail. Prints the provider that answered, the trace ID and, when LangSmith is on, the trace
URL. The third run needs the second provider's key; without it, it is skipped.
"""
from __future__ import annotations

import sys
import uuid
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.store.memory import InMemoryStore  # noqa: E402

from src.agents.supervisor import build_supervisor  # noqa: E402
from src.config import get_settings  # noqa: E402
from src.graph.builder import CREATE_MEMORY, VERIFY, build_graph  # noqa: E402
from src.graph.runner import send_message  # noqa: E402
from src.graph.verification import llm_identifier_extractor  # noqa: E402
from src.llm import get_llm  # noqa: E402
from src.memory import llm_preference_extractor  # noqa: E402
from src.observability.logging import setup_logging  # noqa: E402
from src.observability.tracing import get_tracing_client, trace_url  # noqa: E402


def graph_with(settings):
    supervisor = build_supervisor(
        get_llm("supervisor", settings), get_llm("music_agent", settings), get_llm("invoice_agent", settings),
        get_llm("help_agent", settings),
    ).compile(name="supervisor")
    return build_graph(
        supervisor=supervisor,
        identifier_extractor=llm_identifier_extractor(get_llm(VERIFY, settings)),
        preference_extractor=llm_preference_extractor(get_llm(CREATE_MEMORY, settings)),
        store=InMemoryStore(),
    )


def ask(graph, title: str, question: str):
    thread_id = str(uuid.uuid4())
    send_message(graph, thread_id, "My customer ID is 5")
    turn = send_message(graph, thread_id, question)
    print(f"\n=== {title}\nUSER: {question}\nBOT:  {turn.replies[-1] if turn.replies else '(no reply)'}")
    print(f"answered by: {', '.join(turn.providers)}   agents: {', '.join(turn.agents)}")
    if turn.fallback_reason:
        print(f"fallback reason: {turn.fallback_reason}")
    print(f"trace ID:  {turn.trace_id}")
    if get_tracing_client():
        print(f"trace URL: {trace_url(turn.trace_id)}")
    return turn


def main() -> int:
    settings = get_settings()
    setup_logging("ERROR")  # keep the demo output readable
    if not get_tracing_client():
        print("LangSmith is off, so no URLs are printed. Set LANGSMITH_TRACING=true and LANGSMITH_API_KEY to see them.")

    graph = graph_with(settings)
    ask(graph, "1. Music", "Do you have songs by AC/DC?")
    ask(graph, "2. Invoices", "Show my recent invoices")

    if not (settings.openai_api_key and settings.anthropic_api_key):
        print("\n=== 3. Forced fallback: skipped (needs both OPENAI_API_KEY and ANTHROPIC_API_KEY)")
        return 0
    broken = graph_with(replace(settings, demo_force_primary_failure=True))
    turn = ask(broken, "3. Forced fallback", "Do you have songs by AC/DC?")
    return 0 if turn.fallback_reason else 1


if __name__ == "__main__":
    raise SystemExit(main())
