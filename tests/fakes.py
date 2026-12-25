"""A scripted chat model so agent wiring can be tested without calling an LLM."""
import hashlib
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


def make_graph(supervisor_replies=(), music_replies=(), invoice_replies=(), store=None, help_replies=(), **kwargs):
    """The full graph with scripted models, regex identifier extraction and an in-memory store."""
    from src.agents.supervisor import build_supervisor
    from src.graph.builder import build_graph
    from src.graph.verification import regex_identifier_extractor

    supervisor = build_supervisor(
        scripted(*supervisor_replies), scripted(*music_replies), scripted(*invoice_replies), scripted(*help_replies)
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


# Words that mean the same thing share a concept, so the fake embedder finds synonyms the way a real
# model does, while staying deterministic and offline.
CONCEPTS = {
    "money": "refund", "refund": "refund", "reimburse": "refund", "return": "refund", "cashback": "refund",
    "format": "format", "mp3": "format", "codec": "format", "aac": "format", "mpeg": "format",
    "download": "download", "offline": "download", "internet": "download",
    "pay": "payment", "payment": "payment", "card": "payment", "paypal": "payment", "price": "payment",
    "privacy": "privacy", "data": "privacy", "delete": "privacy", "gdpr": "privacy",
    "support": "support", "hour": "support", "phone": "support", "contact": "support", "open": "support",
    "gift": "gift", "voucher": "gift", "promotion": "gift", "discount": "gift",
}
_AXES = sorted(set(CONCEPTS.values()))
_NOISE = 256


def fake_embedder(calls: list | None = None):
    """A deterministic concept-count embedder. ``calls`` (a list) records every batch it embeds."""
    from src.rag.embeddings import Embedder
    from src.rag.keyword import tokenize

    def embed(texts):
        if calls is not None:
            calls.append(list(texts))
        vectors = []
        for text in texts:
            v = [0.0] * (len(_AXES) + _NOISE)
            for token in tokenize(text):
                concept = CONCEPTS.get(token)
                if concept:
                    v[_AXES.index(concept)] += 1.0
            if not any(v):  # no known words: a direction of its own, so unrelated texts don't match each other
                v[len(_AXES) + int(hashlib.sha256(text.encode()).hexdigest(), 16) % _NOISE] = 1.0
            vectors.append(v)
        return vectors

    return Embedder("fake:concepts", embed)
