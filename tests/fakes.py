"""A scripted chat model so agent wiring can be tested without calling an LLM."""
from itertools import count

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

_ids = count(1)


class ScriptedModel(GenericFakeChatModel):
    """Replies with the given messages in order. Tool binding is accepted and ignored."""

    def bind_tools(self, tools, **kwargs):
        return self


def scripted(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies))


def call(name: str, **args) -> AIMessage:
    """An AI message that calls one tool."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"}])


def say(text: str) -> AIMessage:
    return AIMessage(content=text)
