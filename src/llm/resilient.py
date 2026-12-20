"""A chat model that retries the primary provider, then falls back to the second one.

LangChain's own retry + fallback chain has no bind_tools(), which create_react_agent and
langgraph-supervisor call. This class provides it: bound tools are kept in OpenAI format and
bound to each provider's model when the call is made.
"""
from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.utils.function_calling import convert_to_openai_tool

from src.llm.errors import TRANSIENT
from src.llm.messages import end_with_user_turn, normalise

MAX_BACKOFF_SECONDS = 10


@dataclass(frozen=True)
class Provider:
    name: str  # "openai" or "anthropic"
    model: BaseChatModel


class ResilientChatModel(BaseChatModel):
    providers: list[Provider]  # primary first, then the optional fallback
    role: str = "default"
    max_retries: int = 2
    backoff_seconds: float = 1.0

    @property
    def _llm_type(self) -> str:
        return "resilient-chat"

    # --- building the chain ---
    def _chain(self, runnables: list[Runnable]) -> Runnable:
        """runnables: one per provider. Only the primary is retried; the fallback gets one attempt."""
        labelled = []
        for i, (provider, runnable) in enumerate(zip(self.providers, runnables)):
            labelled.append(runnable.with_config(
                metadata={"role": self.role, "provider": provider.name, "is_fallback": i > 0},
                tags=[f"fallback:{provider.name}" if i else f"provider:{provider.name}"],
            ))
        primary = labelled[0].with_retry(
            retry_if_exception_type=TRANSIENT,
            stop_after_attempt=self.max_retries + 1,
            wait_exponential_jitter=self.backoff_seconds > 0,
            exponential_jitter_params={"initial": self.backoff_seconds, "max": MAX_BACKOFF_SECONDS},
        )
        if len(labelled) == 1:
            return primary
        return primary.with_fallbacks(labelled[1:], exceptions_to_handle=TRANSIENT)

    def _chat_chain(self, kwargs: dict[str, Any]) -> Runnable:
        tools = kwargs.pop("tools", None)
        runnables = []
        for provider in self.providers:
            bound = provider.model.bind_tools(tools, **kwargs) if tools else provider.model.bind(**kwargs)
            if provider.name == "anthropic":
                bound = RunnableLambda(end_with_user_turn) | bound
            runnables.append(bound)
        return self._chain(runnables)

    # --- the chat model interface ---
    # invoke/ainvoke are overridden, not just _generate, so this wrapper adds no model run of its own:
    # traces and logs show the real ChatOpenAI and ChatAnthropic calls.
    def invoke(self, input, config=None, *, stop=None, **kwargs) -> BaseMessage:
        messages = normalise(self._convert_input(input).to_messages())
        return self._chat_chain({**kwargs, **({"stop": stop} if stop else {})}).invoke(messages, config)

    async def ainvoke(self, input, config=None, *, stop=None, **kwargs) -> BaseMessage:
        messages = normalise(self._convert_input(input).to_messages())
        return await self._chat_chain({**kwargs, **({"stop": stop} if stop else {})}).ainvoke(messages, config)

    def _generate(self, messages, stop=None, run_manager=None, **kwargs) -> ChatResult:
        config = {"callbacks": run_manager.get_child()} if run_manager else None
        return ChatResult(generations=[ChatGeneration(message=self.invoke(messages, config, stop=stop, **kwargs))])

    def bind_tools(self, tools: Sequence, *, tool_choice=None, parallel_tool_calls: bool | None = None, **kwargs):
        if tool_choice is not None:
            kwargs["tool_choice"] = tool_choice
        if parallel_tool_calls is not None:
            kwargs["parallel_tool_calls"] = parallel_tool_calls
        return self.bind(tools=[convert_to_openai_tool(t) for t in tools], **kwargs)

    def with_structured_output(self, schema, **kwargs) -> Runnable:
        # json_schema, not a forced tool call: current Claude models reject a forced tool_choice.
        kwargs.setdefault("method", "json_schema")
        return self._chain([p.model.with_structured_output(schema, **kwargs) for p in self.providers])
