"""The supervisor routes each request to the music, invoice or help agent, or answers off-topic requests itself."""
from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph_supervisor import create_supervisor

from src.agents.handoff import make_handoff_tool
from src.agents.help_agent import NAME as HELP_AGENT
from src.agents.help_agent import build_help_agent
from src.agents.invoice_agent import NAME as INVOICE_AGENT
from src.agents.invoice_agent import build_invoice_agent
from src.agents.music_agent import NAME as MUSIC_AGENT
from src.agents.music_agent import build_music_agent
from src.agents.prompts import supervisor_prompt
from src.graph.state import SupportState
from src.llm import get_llm

NAME = "supervisor"

HANDOFF_TOOLS = [
    make_handoff_tool(
        MUSIC_AGENT,
        "Send the request to the music catalog specialist (songs, albums, artists, genres, "
        "track details, music preferences). Give a one-sentence reason.",
    ),
    make_handoff_tool(
        INVOICE_AGENT,
        "Send the request to the invoice specialist (the customer's invoices, purchases, total "
        "spending, line items, support representative). Give a one-sentence reason.",
    ),
    make_handoff_tool(
        HELP_AGENT,
        "Send the request to the help center specialist (store policies: refunds, returns, file formats, "
        "downloads, devices, payment methods, privacy, gift cards, support hours and contact). "
        "Give a one-sentence reason.",
    ),
]


def build_supervisor(
    supervisor_model: BaseChatModel | None = None,
    music_model: BaseChatModel | None = None,
    invoice_model: BaseChatModel | None = None,
    help_model: BaseChatModel | None = None,
):
    """Return the uncompiled supervisor StateGraph (the parent graph adds it as a node in Phase 4).

    Models can be passed in for tests; by default each comes from get_llm().
    """
    return create_supervisor(
        [build_music_agent(music_model), build_invoice_agent(invoice_model), build_help_agent(help_model)],
        model=supervisor_model or get_llm(NAME),
        tools=HANDOFF_TOOLS,
        prompt=SystemMessage(supervisor_prompt()),
        state_schema=SupportState,
        output_mode="last_message",
        parallel_tool_calls=False,
        supervisor_name=NAME,
    )
