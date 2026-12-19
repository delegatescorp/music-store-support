from __future__ import annotations

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langgraph.prebuilt import create_react_agent

from src.agents.prompts import music_agent_prompt
from src.agents.tools import MUSIC_TOOLS
from src.graph.state import SupportState
from src.llm import get_llm

NAME = "music_agent"


def _prompt(state: SupportState) -> list:
    # Built on every call so freshly loaded preferences are always included.
    return [SystemMessage(music_agent_prompt(state.get("loaded_memory")))] + state["messages"]


def build_music_agent(model: BaseChatModel | None = None):
    return create_react_agent(
        model=model or get_llm(NAME),
        tools=MUSIC_TOOLS,
        prompt=_prompt,
        state_schema=SupportState,
        name=NAME,
    )
