"""Handoff tools for the supervisor, with a 'reason' argument so every routing decision is explained."""
from __future__ import annotations

from typing import Annotated

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool, InjectedToolCallId, tool
from langgraph.prebuilt import InjectedState
from langgraph.types import Command
from langgraph_supervisor.handoff import METADATA_KEY_HANDOFF_DESTINATION


def make_handoff_tool(agent_name: str, description: str) -> BaseTool:
    tool_name = f"transfer_to_{agent_name}"

    @tool(tool_name, description=description)
    def handoff(
        reason: str,
        state: Annotated[dict, InjectedState],
        tool_call_id: Annotated[str, InjectedToolCallId],
    ) -> Command:
        message = ToolMessage(
            content=f"Transferred to {agent_name}. Reason: {reason}",
            name=tool_name,
            tool_call_id=tool_call_id,
            response_metadata={METADATA_KEY_HANDOFF_DESTINATION: agent_name, "reason": reason},
        )
        return Command(
            goto=agent_name,
            graph=Command.PARENT,
            # remaining_steps is managed by LangGraph and must not be copied across graphs.
            update={
                **{k: v for k, v in state.items() if k != "remaining_steps"},
                "messages": state["messages"] + [message],
            },
        )

    handoff.metadata = {METADATA_KEY_HANDOFF_DESTINATION: agent_name}
    return handoff
