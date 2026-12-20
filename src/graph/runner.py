"""One customer message in, the replies to show out. Decides between a new turn and resuming an interrupt."""
from __future__ import annotations

from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.types import Command

from src.agents.invoice_agent import NAME as INVOICE_AGENT
from src.agents.music_agent import NAME as MUSIC_AGENT
from src.agents.supervisor import NAME as SUPERVISOR
from src.graph.builder import VERIFIER

AGENTS = (MUSIC_AGENT, INVOICE_AGENT)
SHOWN = (VERIFIER, SUPERVISOR)  # agents' own drafts are summarised by the supervisor, so not shown twice


@dataclass
class TurnResult:
    replies: list[str]
    waiting_for_input: bool
    customer_id: int | None
    agents: list[str] = field(default_factory=list)


def config_for(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def is_waiting(graph, thread_id: str) -> bool:
    return bool(graph.get_state(config_for(thread_id)).interrupts)


def send_message(graph, thread_id: str, text: str) -> TurnResult:
    config = config_for(thread_id)
    before = graph.get_state(config)
    seen = len(before.values.get("messages", [])) if before.values else 0

    payload = Command(resume=text) if before.interrupts else {"messages": [HumanMessage(content=text)]}
    graph.invoke(payload, config)

    after = graph.get_state(config)
    new = [m for m in after.values["messages"][seen:] if isinstance(m, AIMessage)]
    replies = [str(m.text) for m in new if m.name in SHOWN and not m.tool_calls and str(m.text).strip()]
    used = [m.name for m in new if m.name in AGENTS]
    return TurnResult(
        replies=replies,
        waiting_for_input=bool(after.interrupts),
        customer_id=after.values.get("customer_id"),
        agents=list(dict.fromkeys(used)),
    )
