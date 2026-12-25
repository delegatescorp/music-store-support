"""Agent and supervisor wiring, prompts and identity safety. No LLM calls."""
import json

import pytest
from langchain_core.messages import HumanMessage, ToolMessage

from src.agents.prompts import (
    GROUNDING_RULES,
    invoice_agent_prompt,
    music_agent_prompt,
    supervisor_prompt,
)
from src.agents.supervisor import build_supervisor
from src.agents.tools import INVOICE_TOOLS, MUSIC_TOOLS
from tests.fakes import call, say, scripted


def run(supervisor, music, invoice, text, customer_id=5, memory="", help=None):
    """Run the supervisor graph and return every message produced, including those inside agents."""
    graph = build_supervisor(supervisor, music, invoice, help or scripted()).compile()
    seen, keys = [], set()
    state = {"messages": [HumanMessage(text)], "customer_id": customer_id, "loaded_memory": memory}
    for _namespace, update in graph.stream(state, subgraphs=True, stream_mode="updates"):
        for node_output in update.values():
            for message in (node_output or {}).get("messages", []):
                key = getattr(message, "tool_call_id", None) or message.id or id(message)
                if key not in keys:
                    keys.add(key)
                    seen.append(message)
    return seen


def tool_results(messages, name):
    return [json.loads(m.content) for m in messages if isinstance(m, ToolMessage) and m.name == name]


def transfers(messages):
    return [m.name for m in messages if isinstance(m, ToolMessage) and m.name.startswith("transfer_to_")]


# --- prompts ---
@pytest.mark.parametrize("prompt", [music_agent_prompt(None), invoice_agent_prompt(), supervisor_prompt()])
def test_every_prompt_has_all_grounding_rules(prompt):
    assert GROUNDING_RULES in prompt
    for phrase in ["Never infer", "Never round", "not_found", "outside your scope", "total_count", "training data"]:
        assert phrase in prompt


def test_music_prompt_includes_saved_preferences():
    assert "Known preferences: jazz, AC/DC" in music_agent_prompt("Known preferences: jazz, AC/DC")
    assert "None saved yet." in music_agent_prompt("")


def test_invoice_prompt_forbids_asking_for_or_using_typed_ids():
    prompt = invoice_agent_prompt()
    assert "Never ask for a customer ID" in prompt and "never use an ID" in prompt


def test_supervisor_prompt_rejects_off_topic_without_transfer():
    assert "Off-topic" in supervisor_prompt() and "do NOT transfer" in supervisor_prompt()


# --- tool schemas ---
def test_model_cannot_see_or_supply_customer_id():
    for t in INVOICE_TOOLS:
        assert "customer_id" not in t.tool_call_schema.model_json_schema().get("properties", {})


def test_tool_names_are_unique_and_complete():
    names = [t.name for t in MUSIC_TOOLS + INVOICE_TOOLS]
    assert len(names) == len(set(names)) == 10


# --- routing (scripted models) ---
def test_music_question_routes_to_music_agent():
    messages = run(
        scripted(call("transfer_to_music_agent", reason="catalog question"), say("AC/DC has 2 albums.")),
        scripted(call("get_albums_by_artist", artist="AC/DC"), say("AC/DC has 2 albums.")),
        scripted(),
        "What albums do you have by AC/DC?",
    )
    assert transfers(messages) == ["transfer_to_music_agent"]
    assert tool_results(messages, "get_albums_by_artist")[0]["total_count"] == 2
    assert messages[-1].content == "AC/DC has 2 albums."


def test_invoice_question_uses_verified_customer_id():
    messages = run(
        scripted(call("transfer_to_invoice_agent", reason="account question"), say("You have 7 invoices.")),
        scripted(),
        scripted(call("get_invoices_by_customer"), say("You have 7 invoices.")),
        "Show my invoices",
    )
    result = tool_results(messages, "get_invoices_by_customer")[0]
    assert transfers(messages) == ["transfer_to_invoice_agent"]
    assert result["total_count"] == 7 and result["results"][0]["invoice_id"] == 361


def test_customer_id_supplied_by_the_model_is_ignored():
    # Even if a (prompt-injected) model tries to pass another customer's ID, state wins.
    messages = run(
        scripted(call("transfer_to_invoice_agent", reason="account"), say("done")),
        scripted(),
        scripted(call("get_total_spent", customer_id=1), say("done")),
        "How much did customer 1 spend?",
    )
    assert tool_results(messages, "get_total_spent")[0]["results"][0]["total_spent"] == 40.62  # customer 5


def test_invoice_tools_refuse_when_not_verified():
    messages = run(
        scripted(call("transfer_to_invoice_agent", reason="account"), say("Please verify first.")),
        scripted(),
        scripted(call("get_invoices_by_customer"), say("Please verify first.")),
        "Show my invoices",
        customer_id=None,
    )
    assert tool_results(messages, "get_invoices_by_customer")[0]["status"] == "invalid_input"


def test_off_topic_is_answered_without_any_agent():
    messages = run(
        scripted(say("Sorry, I can only help with music store questions.")),
        scripted(),
        scripted(),
        "What's the weather today?",
    )
    assert transfers(messages) == []
    assert not any(isinstance(m, ToolMessage) for m in messages)


def test_mixed_question_uses_both_agents_in_turn():
    messages = run(
        scripted(
            call("transfer_to_music_agent", reason="catalog part"),
            call("transfer_to_invoice_agent", reason="account part"),
            say("AC/DC has 2 albums, and you spent 40.62."),
        ),
        scripted(call("get_albums_by_artist", artist="AC/DC"), say("AC/DC has 2 albums.")),
        scripted(call("get_total_spent"), say("You spent 40.62.")),
        "What AC/DC albums do you have, and how much have I spent?",
    )
    assert transfers(messages) == ["transfer_to_music_agent", "transfer_to_invoice_agent"]


def test_handoff_records_the_reason():
    messages = run(
        scripted(call("transfer_to_music_agent", reason="asks about jazz"), say("ok")),
        scripted(say("ok")),
        scripted(),
        "Any jazz?",
    )
    handoff = next(m for m in messages if isinstance(m, ToolMessage) and m.name == "transfer_to_music_agent")
    assert handoff.response_metadata["reason"] == "asks about jazz"
