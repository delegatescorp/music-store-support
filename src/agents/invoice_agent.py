from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from src.agents.prompts import invoice_agent_prompt
from src.agents.tools import INVOICE_TOOLS
from src.graph.state import SupportState
from src.llm import get_llm

NAME = "invoice_agent"


def build_invoice_agent(model: BaseChatModel | None = None):
    return create_react_agent(
        model=model or get_llm(NAME),
        tools=INVOICE_TOOLS,
        prompt=SystemMessage(invoice_agent_prompt()),
        state_schema=SupportState,
        name=NAME,
    )
