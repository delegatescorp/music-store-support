"""A scripted chat model so agent wiring can be tested without calling an LLM."""
from itertools import count

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from langgraph.store.memory import InMemoryStore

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


def love_extractor(texts):
    """Stands in for the memory model: 'I love X' is a preference, anything ending in '?' is not."""
    return [t.split("love ", 1)[1].rstrip(".!") for t in texts if "love " in t and not t.strip().endswith("?")]


def make_graph(supervisor_replies=(), music_replies=(), invoice_replies=(), store=None, **kwargs):
    """The full graph with scripted models, regex identifier extraction and an in-memory store."""
    from src.agents.supervisor import build_supervisor
    from src.graph.builder import build_graph
    from src.graph.verification import regex_identifier_extractor

    supervisor = build_supervisor(
        scripted(*supervisor_replies), scripted(*music_replies), scripted(*invoice_replies)
    ).compile(name="supervisor")
    kwargs.setdefault("identifier_extractor", regex_identifier_extractor)
    kwargs.setdefault("preference_extractor", love_extractor)
    return build_graph(supervisor=supervisor, store=store if store is not None else InMemoryStore(), **kwargs)


class FailOnceModel(ScriptedModel):
    """Raises a connection error on its first call, then replies as scripted (an API blip)."""

    def _generate(self, *args, **kwargs):
        if not getattr(self, "_failed", False):
            object.__setattr__(self, "_failed", True)
            raise ConnectionError("API unavailable")
        return super()._generate(*args, **kwargs)
