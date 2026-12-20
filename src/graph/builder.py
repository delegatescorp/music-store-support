"""The parent graph: verify_info -> (human_input) -> load_memory -> supervisor -> create_memory.

verify_info is the only node that reads an identifier from the customer's text. It writes
customer_id to state after a successful database lookup; the agents only ever read it from state.
"""
from __future__ import annotations

import logging

from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.types import Command, interrupt

from src.agents.supervisor import NAME as SUPERVISOR, build_supervisor
from src.config import get_settings
from src.graph.state import SupportState
from src.graph.verification import (
    ASK_FOR_IDENTIFIER,
    KIND_LABEL,
    NOT_FOUND,
    TOO_MANY_ATTEMPTS,
    VERIFIED,
    IdentifierExtractor,
    extract_identifier,
    find_customer,
    latest_human_text,
    llm_identifier_extractor,
)
from src.llm import get_llm
from src.memory import (
    PreferenceExtractor,
    add_preferences,
    build_store,
    format_preferences,
    llm_preference_extractor,
    load_profile,
)

log = logging.getLogger(__name__)

VERIFY = "verify_info"
HUMAN_INPUT = "human_input"
LOAD_MEMORY = "load_memory"
CREATE_MEMORY = "create_memory"
VERIFIER = "verifier"  # name on the messages verify_info writes, so the UI can show them


def _say(text: str) -> AIMessage:
    return AIMessage(content=text, name=VERIFIER)


def make_verify_info(extractor: IdentifierExtractor, max_attempts: int):
    def verify_info(state: SupportState) -> Command:
        if state.get("customer_id"):
            return Command(goto=LOAD_MEMORY)

        found = extract_identifier(latest_human_text(state["messages"]), extractor)
        if not found.identifier:
            log.info("verification: no identifier in message")
            return Command(update={"messages": [_say(ASK_FOR_IDENTIFIER)]}, goto=HUMAN_INPUT)

        customer = find_customer(found)
        if customer is None:
            attempts = state.get("verification_attempts", 0) + 1
            log.info("verification failed", extra={"fields": {"kind": found.kind, "attempt": attempts}})
            if max_attempts and attempts >= max_attempts:
                return Command(update={"messages": [_say(TOO_MANY_ATTEMPTS)], "verification_attempts": 0}, goto=END)
            message = NOT_FOUND.format(kind=KIND_LABEL.get(found.kind, "identifier"))
            return Command(update={"messages": [_say(message)], "verification_attempts": attempts}, goto=HUMAN_INPUT)

        customer_id = int(customer["customer_id"])
        log.info("verification succeeded", extra={"fields": {"kind": found.kind, "customer_id": customer_id}})
        confirmation = VERIFIED.format(first_name=customer["first_name"], customer_id=customer_id)
        return Command(
            update={"customer_id": customer_id, "verification_attempts": 0, "messages": [_say(confirmation)]},
            goto=LOAD_MEMORY,
        )

    return verify_info


def human_input(state: SupportState) -> dict:
    """Pause the graph until the customer replies. The reply is resumed in as a new human message."""
    prompt = next((str(m.text) for m in reversed(state["messages"]) if isinstance(m, AIMessage)), ASK_FOR_IDENTIFIER)
    reply = interrupt(prompt)
    return {"messages": [HumanMessage(content=str(reply))]}


def load_memory(state: SupportState, *, store: BaseStore) -> dict:
    profile = load_profile(store, state["customer_id"])
    return {"loaded_memory": format_preferences(profile.music_preferences)}


def make_create_memory(extractor: PreferenceExtractor):
    def create_memory(state: SupportState, *, store: BaseStore) -> dict:
        messages = state["messages"]
        cursor = state.get("memory_cursor", 0)
        texts = [str(m.text) for m in messages[cursor:] if isinstance(m, HumanMessage) and str(m.text).strip()]
        update: dict = {"memory_cursor": len(messages)}
        if not texts:
            return update
        try:
            new = extractor(texts)
        except Exception:  # saving preferences must never break the reply the customer already has
            log.warning("preference extraction failed; nothing saved this turn", exc_info=True)
            return update
        profile, added = add_preferences(store, state["customer_id"], new)
        if added:
            log.info("preferences saved", extra={"fields": {"customer_id": state["customer_id"], "added": added}})
            update["loaded_memory"] = format_preferences(profile.music_preferences)
        return update

    return create_memory


def build_graph(
    *,
    supervisor=None,
    identifier_extractor: IdentifierExtractor | None = None,
    preference_extractor: PreferenceExtractor | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    max_attempts: int | None = None,
):
    """Compile the full support graph. Every dependency can be replaced in tests."""
    settings = get_settings()
    supervisor = supervisor if supervisor is not None else build_supervisor().compile(name=SUPERVISOR)
    identifier_extractor = identifier_extractor or llm_identifier_extractor(get_llm(VERIFY))
    preference_extractor = preference_extractor or llm_preference_extractor(get_llm(CREATE_MEMORY))
    max_attempts = settings.verify_max_attempts if max_attempts is None else max_attempts

    graph = StateGraph(SupportState)
    graph.add_node(VERIFY, make_verify_info(identifier_extractor, max_attempts), destinations=(HUMAN_INPUT, LOAD_MEMORY, END))
    graph.add_node(HUMAN_INPUT, human_input)
    graph.add_node(LOAD_MEMORY, load_memory)
    graph.add_node(SUPERVISOR, supervisor)
    graph.add_node(CREATE_MEMORY, make_create_memory(preference_extractor))

    graph.add_edge(START, VERIFY)
    graph.add_edge(HUMAN_INPUT, VERIFY)
    graph.add_edge(LOAD_MEMORY, SUPERVISOR)
    graph.add_edge(SUPERVISOR, CREATE_MEMORY)
    graph.add_edge(CREATE_MEMORY, END)

    return graph.compile(
        checkpointer=checkpointer if checkpointer is not None else InMemorySaver(),
        store=store if store is not None else build_store(settings),
    )
