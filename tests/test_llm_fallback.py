"""Retry and fallback between providers. Scripted models raise the providers' real exception types."""
import json
import logging
from dataclasses import replace

import anthropic
import httpx
import openai
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from src.agents.supervisor import build_supervisor
from src.agents.tools import MUSIC_TOOLS
from src.config import get_settings
from src.graph.builder import build_graph
from src.graph.runner import send_message
from src.graph.verification import IdentifierExtraction, regex_identifier_extractor
from src.llm.factory import MissingAPIKeyError, get_llm
from src.llm.messages import CONTINUE, end_with_user_turn, normalise
from src.llm.resilient import Provider, ResilientChatModel
from tests.fakes import ScriptedModel, call, love_extractor, say, scripted


def openai_error(cls, status):
    # The SDK may be built on httpx or httpx2; the exception only stores these objects.
    request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
    return cls(f"simulated {status}", response=httpx.Response(status, request=request), body=None)


RATE_LIMIT = openai_error(openai.RateLimitError, 429)
CONNECTION = openai.APIConnectionError(request=httpx.Request("POST", "https://api.openai.com"))


class FailingModel(ScriptedModel):
    """Raises the same error on every call and counts the calls."""

    error: Exception
    calls: list = []

    def _generate(self, *args, **kwargs):
        self.calls.append(1)
        raise self.error


def failing(error):
    return FailingModel(messages=iter(()), error=error, calls=[])


def resilient(primary, fallback=None, role="test", retries=2):
    providers = [Provider("openai", primary)] + ([Provider("anthropic", fallback)] if fallback else [])
    return ResilientChatModel(providers=providers, role=role, max_retries=retries, backoff_seconds=0)


@pytest.fixture
def settings():
    return replace(get_settings(), openai_api_key="test", anthropic_api_key=None, llm_primary="openai",
                   anthropic_model="claude-sonnet-5-5", anthropic_effort="low", demo_force_primary_failure=False)


@pytest.mark.parametrize("error", [RATE_LIMIT, CONNECTION, openai_error(openai.InternalServerError, 503)])
def test_transient_error_is_retried_then_falls_back(error):
    primary = failing(error)
    assert resilient(primary, scripted(say("from Claude"))).invoke("hi").text == "from Claude"
    assert len(primary.calls) == 3  # first call + LLM_MAX_RETRIES


@pytest.mark.parametrize("cls,status", [(openai.BadRequestError, 400), (openai.AuthenticationError, 401),
                                        (openai.UnprocessableEntityError, 422)])
def test_other_errors_are_raised_at_once(cls, status):
    primary = failing(openai_error(cls, status))
    with pytest.raises(cls):
        resilient(primary, scripted(say("never used"))).invoke("hi")
    assert len(primary.calls) == 1


def test_without_fallback_the_original_error_is_raised():
    with pytest.raises(openai.RateLimitError):
        resilient(failing(RATE_LIMIT)).invoke("hi")


def test_fallback_answers_a_whole_turn_including_tool_calls(caplog):
    """The primary is down for every agent call; the handoff, tool call and answers all come from Claude."""
    supervisor = resilient(failing(RATE_LIMIT), scripted(call("transfer_to_music_agent", reason="asks about AC/DC"),
                                                        say("We have AC/DC.")), "supervisor")
    music = resilient(failing(RATE_LIMIT), scripted(call("get_albums_by_artist", artist="AC/DC"),
                                                   say("Two albums.")), "music_agent")
    graph = build_graph(supervisor=build_supervisor(supervisor, music, scripted(), scripted()).compile(name="supervisor"),
                        identifier_extractor=regex_identifier_extractor, preference_extractor=love_extractor,
                        store=InMemoryStore())
    with caplog.at_level(logging.INFO, logger="trace"):
        turn = send_message(graph, "t-fallback", "customer id 5, do you have AC/DC?")

    assert turn.replies[-1] == "We have AC/DC." and turn.agents == ["music_agent"]
    assert turn.providers == ["anthropic"] and "openai.RateLimitError" in turn.fallback_reason

    llm = [r.fields for r in caplog.records if r.name == "trace" and r.fields["run_type"] == "llm"]
    first_call = llm[:4]
    assert [s["status"] for s in first_call] == ["retry", "retry", "error", "fallback_triggered"]
    assert [s["attempt"] for s in first_call] == [1, 2, 3, 1]
    assert first_call[3]["provider"] == "anthropic" and "simulated 429" in first_call[3]["fallback_reason"]
    tools = [r.fields for r in caplog.records if r.name == "trace" and r.fields["run_type"] == "tool"]
    assert [t["step_name"] for t in tools] == ["transfer_to_music_agent", "get_albums_by_artist"]
    assert "Let There Be Rock" in tools[1]["output"]


def test_structured_output_falls_back():
    """Both providers get the schema; a parsed object comes back from the second one."""
    class Structured(ScriptedModel):
        def with_structured_output(self, schema, **kwargs):
            assert kwargs["method"] == "json_schema"
            return self | (lambda message: schema.model_validate_json(message.text))

    primary = type("P", (Structured, FailingModel), {})(messages=iter(()), error=RATE_LIMIT, calls=[])
    fallback = Structured(messages=iter([say('{"identifier": "5", "kind": "id"}')]))
    found = resilient(primary, fallback).with_structured_output(IdentifierExtraction).invoke("id 5")
    assert found == IdentifierExtraction(identifier="5", kind="id") and len(primary.calls) == 3


# --- factory ---
def test_only_openai_key_gives_no_fallback(settings):
    assert [p.name for p in get_llm("x", settings).providers] == ["openai"]


def test_anthropic_key_adds_the_fallback_and_llm_primary_swaps_the_order(settings):
    both = replace(settings, anthropic_api_key="test")
    assert [p.name for p in get_llm("x", both).providers] == ["openai", "anthropic"]
    assert [p.name for p in get_llm("x", replace(both, llm_primary="anthropic")).providers] == ["anthropic", "openai"]


def test_missing_primary_key_and_bad_primary_are_reported(settings):
    with pytest.raises(MissingAPIKeyError, match="ANTHROPIC_API_KEY"):
        get_llm("x", replace(settings, llm_primary="anthropic"))
    with pytest.raises(ValueError, match="LLM_PRIMARY"):
        get_llm("x", replace(settings, llm_primary="gemini"))


# --- what Claude would receive ---
def test_claude_request_has_no_rejected_parameters(settings):
    """claude-sonnet-5-5 returns a 400 for a temperature or a forced tool_choice."""
    claude = get_llm("x", replace(settings, anthropic_api_key="test")).providers[1].model
    tools = get_llm("x", settings).bind_tools(MUSIC_TOOLS, parallel_tool_calls=False).kwargs
    history = end_with_user_turn(normalise([
        SystemMessage("rules"), HumanMessage("AC/DC?"), call("get_albums_by_artist", artist="AC/DC"),
    ]))
    tool_call_id = history[2].tool_calls[0]["id"]
    history = [*history[:3], ToolMessage("{}", tool_call_id=tool_call_id)]
    bound = claude.bind_tools(tools["tools"], parallel_tool_calls=tools["parallel_tool_calls"])
    payload = claude._get_request_payload(history, **bound.kwargs)

    assert "temperature" not in payload
    assert payload["tool_choice"]["type"] == "auto" and payload["tool_choice"]["disable_parallel_tool_use"] is True
    assert payload["system"] == "rules" and payload["messages"][-1]["role"] == "user"
    assert {t["name"] for t in payload["tools"]} == {t.name for t in MUSIC_TOOLS}

    structured = claude.with_structured_output(IdentifierExtraction, method="json_schema").steps[0].kwargs
    assert "tool_choice" not in structured and structured["output_config"]["format"]["type"] == "json_schema"


def test_history_is_made_acceptable_to_claude():
    messages = normalise([
        SystemMessage("a"), HumanMessage("5"), SystemMessage("b"),
        AIMessage([{"type": "thinking", "thinking": "", "signature": "s"}, {"type": "text", "text": "Verified."}]),
    ])
    assert [m.type for m in messages] == ["system", "human", "ai"]
    assert messages[0].text == "a\n\nb"
    assert json.dumps(messages[2].content).count("thinking") == 0 and messages[2].text == "Verified."
    assert end_with_user_turn(messages)[-1].text == CONTINUE
    assert end_with_user_turn(messages[:2]) == messages[:2]


def test_anthropic_errors_are_transient_too():
    from src.llm.errors import TRANSIENT
    for name in ("APITimeoutError", "RateLimitError", "InternalServerError", "OverloadedError", "ServiceUnavailableError"):
        if hasattr(anthropic, name):
            assert issubclass(getattr(anthropic, name), TRANSIENT), name
    assert not issubclass(anthropic.BadRequestError, TRANSIENT)
