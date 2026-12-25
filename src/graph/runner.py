"""One customer message in, the replies to show out. Decides between a new turn and resuming an interrupt."""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.utils.uuid import uuid7
from langgraph.types import Command

from src.agents.help_agent import NAME as HELP_AGENT
from src.agents.invoice_agent import NAME as INVOICE_AGENT
from src.agents.music_agent import NAME as MUSIC_AGENT
from src.agents.supervisor import NAME as SUPERVISOR
from src.config import get_settings
from src.graph.builder import VERIFIER
from src.observability.step_logger import StepLogger
from src.observability.tracing import annotate_run, new_tracer

AGENTS = (MUSIC_AGENT, INVOICE_AGENT, HELP_AGENT)
ROOT_RUN = "support_query"
SHOWN = (VERIFIER, SUPERVISOR)  # agents' own drafts are summarised by the supervisor, so not shown twice


@dataclass
class TurnResult:
    replies: list[str]
    waiting_for_input: bool
    customer_id: int | None
    agents: list[str] = field(default_factory=list)
    trace_id: str | None = None  # the same ID in logs/agent_trace.jsonl and in LangSmith
    providers: list[str] = field(default_factory=list)
    fallback_reason: str | None = None


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def is_waiting(graph, thread_id: str) -> bool:
    return bool(graph.get_state(config_for(thread_id)).interrupts)


def send_message(graph, thread_id: str, text: str, callbacks: Sequence = ()) -> TurnResult:
    """Run one turn as a single trace named support_query. ``callbacks`` adds extra handlers (tests)."""
    config = config_for(thread_id)
    before = graph.get_state(config)
    seen = len(before.values.get("messages", [])) if before.values else 0

    payload = Command(resume=text) if before.interrupts else {"messages": [HumanMessage(content=text)]}
    settings = get_settings()
    tracer = new_tracer()
    handlers = [*callbacks, *([tracer] if tracer else [])]
    run_id = uuid7()
    customer_id = before.values.get("customer_id") if before.values else None

    def annotate(tags: list[str], metadata: dict) -> None:
        annotate_run(handlers, run_id, tags, metadata)

    steps = StepLogger(thread_id, max_chars=settings.log_payload_max_chars,
                       max_retries=settings.llm_max_retries, annotate=annotate)
    graph.invoke(payload, {
        **config,
        "run_id": run_id,
        "run_name": ROOT_RUN,
        "tags": [f"env:{settings.app_env}"],
        "metadata": {
            "session_id": thread_id,  # LangGraph adds thread_id itself
            "app_version": settings.app_version,
            "environment": settings.app_env,
            **({"customer_id": customer_id} if customer_id else {}),
        },
        "callbacks": [*handlers, steps],
    })

    after = graph.get_state(config)
    new = [m for m in after.values["messages"][seen:] if isinstance(m, AIMessage)]
    replies = [str(m.text) for m in new if m.name in SHOWN and not m.tool_calls and str(m.text).strip()]
    used = [m.name for m in new if m.name in AGENTS]
    return TurnResult(
        replies=replies,
        waiting_for_input=bool(after.interrupts),
        customer_id=after.values.get("customer_id"),
        agents=list(dict.fromkeys(used)),
        trace_id=str(run_id),
        providers=steps.providers,
        fallback_reason=steps.fallback_reason,
    )
