"""Make one conversation history acceptable to both OpenAI and Claude."""
from __future__ import annotations

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

# Claude rejects a conversation that ends with an assistant message. Ours does right after
# verification ("Thank you, ... You're verified"), just before the supervisor is called.
CONTINUE = "(Your last message has been sent to the customer. Continue, following your instructions.)"
_THINKING = ("thinking", "redacted_thinking")


def _without_thinking(message: BaseMessage) -> BaseMessage:
    # Claude ties a thinking block to the exact prompt that produced it. Our agents share one history
    # under different system prompts, so replaying those blocks could be rejected.
    if not isinstance(message, AIMessage) or not isinstance(message.content, list):
        return message
    kept = [b for b in message.content if not (isinstance(b, dict) and b.get("type") in _THINKING)]
    return message if len(kept) == len(message.content) else message.model_copy(update={"content": kept or ""})


def normalise(messages: list[BaseMessage]) -> list[BaseMessage]:
    """One leading system message, no thinking blocks. Applied for every provider."""
    system = [m for m in messages if isinstance(m, SystemMessage)]
    rest = [_without_thinking(m) for m in messages if not isinstance(m, SystemMessage)]
    if len(system) > 1:
        system = [SystemMessage("\n\n".join(str(m.text) for m in system))]
    return [*system, *rest]


def end_with_user_turn(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Claude only: add a short user turn when the history ends with an assistant message."""
    if messages and isinstance(messages[-1], AIMessage):
        return [*messages, HumanMessage(CONTINUE)]
    return messages
