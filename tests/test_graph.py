"""The full graph: verification with interrupt/resume, memory load and save. Scripted models, no LLM calls."""
import json
import uuid

from langchain_core.messages import HumanMessage, ToolMessage
from langgraph.store.memory import InMemoryStore

from src.graph.runner import send_message
from src.graph.verification import ASK_FOR_IDENTIFIER, TOO_MANY_ATTEMPTS, regex_identifier_extractor
from src.memory import load_profile
from tests.fakes import call, make_graph, say, scripted


def thread():
    return str(uuid.uuid4())


def test_request_without_identifier_pauses_and_asks():
    graph, tid = make_graph(), thread()
    turn = send_message(graph, tid, "Hi, I'd like to see my invoices.")
    assert turn.waiting_for_input
    assert turn.replies == [ASK_FOR_IDENTIFIER]
    assert turn.customer_id is None
    assert turn.agents == []


def test_resume_with_id_verifies_then_answers_original_request():
    graph, tid = make_graph(
        supervisor_replies=[call("transfer_to_invoice_agent", reason="invoices"), say("Here are your invoices.")],
        invoice_replies=[call("get_invoices_by_customer"), say("You have 7 invoices.")],
    ), thread()
    send_message(graph, tid, "Hi, I'd like to see my invoices.")
    turn = send_message(graph, tid, "My customer ID is 5")

    assert not turn.waiting_for_input
    assert turn.customer_id == 5
    assert turn.replies[0].startswith("Thank you, Franti")
    assert turn.replies[-1] == "Here are your invoices."
    assert turn.agents == ["invoice_agent"]


def test_invoice_tool_receives_the_verified_id():
    graph, tid = make_graph(
        supervisor_replies=[call("transfer_to_invoice_agent", reason="invoices"), say("Done.")],
        invoice_replies=[call("get_invoices_by_customer", customer_id=1), say("ok")],
    ), thread()
    config = {"configurable": {"thread_id": tid}}
    inner = [
        message
        for _ns, update in graph.stream({"messages": [HumanMessage("customer id 5, show my invoices")]}, config,
                                        subgraphs=True, stream_mode="updates")
        for output in update.values() if isinstance(output, dict)
        for message in output.get("messages", [])
    ]
    result = next(m for m in inner if isinstance(m, ToolMessage) and m.name == "get_invoices_by_customer")
    # Placed in state by verify_info; the value the model tried to pass is ignored.
    data = json.loads(result.content)
    assert (data["total_count"], data["results"][0]["invoice_id"]) == (7, 361)  # customer 5's invoices


def test_failed_verification_interrupts_and_retry_succeeds():
    graph, tid = make_graph(supervisor_replies=[say("How can I help?")]), thread()
    first = send_message(graph, tid, "My ID is 99999")
    assert first.waiting_for_input
    assert "couldn't find an account matching that customer ID" in first.replies[0]
    assert first.customer_id is None

    second = send_message(graph, tid, "frantisekw@jetbrains.com")
    assert second.customer_id == 5 and not second.waiting_for_input


def test_phone_with_formatting_verifies():
    graph, tid = make_graph(supervisor_replies=[say("Hello!")]), thread()
    assert send_message(graph, tid, "my phone is +420 2 4172 5555").customer_id == 5


def test_attempt_cap_ends_the_turn_without_waiting():
    graph, tid = make_graph(max_attempts=2), thread()
    send_message(graph, tid, "ID 99999")
    turn = send_message(graph, tid, "ID 88888")
    assert turn.replies == [TOO_MANY_ATTEMPTS]
    assert not turn.waiting_for_input and turn.customer_id is None
    state = graph.get_state({"configurable": {"thread_id": tid}}).values
    assert state["verification_attempts"] == 0


def test_verified_thread_is_not_asked_again():
    calls = []

    def counting(text):
        calls.append(text)
        return regex_identifier_extractor(text)

    graph, tid = make_graph(supervisor_replies=[say("Hi!"), say("Sure.")], identifier_extractor=counting), thread()
    send_message(graph, tid, "customer id 5")
    turn = send_message(graph, tid, "and another question")
    assert len(calls) == 1
    assert turn.customer_id == 5 and turn.replies == ["Sure."]


def test_threads_are_isolated():
    graph = make_graph(supervisor_replies=[say("Hi!")])
    a, b = thread(), thread()
    send_message(graph, a, "customer id 5")
    assert send_message(graph, b, "hello").customer_id is None


def test_preference_saved_and_loaded_in_a_new_conversation():
    store = InMemoryStore()
    graph = make_graph(
        supervisor_replies=[say("Great taste!"), say("Welcome back.")], store=store
    )
    send_message(graph, thread(), "customer id 5. I really love jazz and AC/DC.")
    assert load_profile(store, 5).music_preferences == ["jazz and AC/DC"]

    new_tid = thread()
    send_message(graph, new_tid, "customer id 5")
    state = graph.get_state({"configurable": {"thread_id": new_tid}}).values
    assert state["loaded_memory"] == "Known preferences: jazz and AC/DC"


def test_question_is_not_saved_as_preference():
    store = InMemoryStore()
    graph = make_graph(supervisor_replies=[say("Yes we do.")], store=store)
    send_message(graph, thread(), "customer id 5. Do you love jazz?")
    assert load_profile(store, 5).music_preferences == []


def test_preference_stated_before_verification_is_saved_after_it():
    store = InMemoryStore()
    graph, tid = make_graph(supervisor_replies=[say("Nice.")], store=store), thread()
    send_message(graph, tid, "I love blues")
    send_message(graph, tid, "5")
    assert load_profile(store, 5).music_preferences == ["blues"]


def test_new_preferences_merge_with_saved_ones():
    store = InMemoryStore()
    graph, tid = make_graph(supervisor_replies=[say("a"), say("b")], store=store), thread()
    send_message(graph, tid, "id 5, I love jazz")
    send_message(graph, tid, "I love rock")
    assert load_profile(store, 5).music_preferences == ["jazz", "rock"]


def test_memory_failure_does_not_break_the_reply():
    def broken(_texts):
        raise TimeoutError("model unavailable")

    graph = make_graph(supervisor_replies=[say("Hello!")], preference_extractor=broken)
    assert send_message(graph, thread(), "id 5, I love jazz").replies[-1] == "Hello!"


def test_conversation_recovers_after_a_failed_turn():
    import pytest
    from langgraph.store.memory import InMemoryStore as Store

    from src.agents.supervisor import build_supervisor
    from src.graph.builder import build_graph
    from tests.fakes import FailOnceModel

    supervisor = build_supervisor(FailOnceModel(messages=iter([say("Back again.")])), scripted(), scripted(), scripted())
    graph = build_graph(supervisor=supervisor.compile(name="supervisor"), identifier_extractor=regex_identifier_extractor,
                        preference_extractor=lambda texts: [], store=Store())
    tid = thread()
    with pytest.raises(ConnectionError):
        send_message(graph, tid, "customer id 5, hello")
    turn = send_message(graph, tid, "hello again")
    assert turn.replies == ["Back again."] and turn.customer_id == 5  # still verified, no re-ask
