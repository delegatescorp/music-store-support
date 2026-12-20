"""Conversation state shared by the parent graph, the supervisor and both agents."""
from __future__ import annotations

from typing import NotRequired

from langgraph.prebuilt.chat_agent_executor import AgentState


class SupportState(AgentState):
    """messages (merged with add_messages) and remaining_steps come from AgentState."""

    customer_id: NotRequired[int | None]       # set only by the verification node
    loaded_memory: NotRequired[str]            # "Known preferences: ..." for the music agent
    verification_attempts: NotRequired[int]
    memory_cursor: NotRequired[int]            # messages already checked for preferences
