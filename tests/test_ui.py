"""Gradio handlers: status feedback, interrupt/resume, reset, session isolation, errors. No browser, no LLM."""
import gradio as gr

from src.graph.verification import ASK_FOR_IDENTIFIER
from src.ui.gradio_app import ERROR, ERROR_REPLY, PROCESSING, READY, WAITING, build_ui, make_handlers, welcome_chat
from tests.fakes import make_graph, say


def frames(respond, text, chat, thread_id, status=READY):
    return list(respond(text, chat, thread_id, status))


def test_first_frame_shows_processing_and_locks_send():
    respond, reset = make_handlers(make_graph())
    chat, _, tid, _ = reset()
    first, last = frames(respond, "hello", chat, tid)[0], frames(respond, "hi", chat, reset()[2])[-1]
    assert first[2] == PROCESSING and first[3]["interactive"] is False
    assert first[0][-1] == {"role": "user", "content": "hello"}
    assert last[3]["interactive"] is True


def test_verification_wait_then_resume_updates_status():
    respond, reset = make_handlers(make_graph(supervisor_replies=[say("Here you go.")]))
    chat, _, tid, _ = reset()

    chat, box, status, _ = frames(respond, "Hi, I'd like to see my invoices.", chat, tid)[-1]
    assert status == WAITING and box == ""
    assert chat[-1] == {"role": "assistant", "content": ASK_FOR_IDENTIFIER}

    chat, _, status, _ = frames(respond, "My customer ID is 5", chat, tid, status)[-1]
    assert status == "✅ **Verified as customer 5**"
    assert [m["content"] for m in chat[-2:]] == ["Thank you, František. You're verified as customer 5.", "Here you go."]


def test_failed_verification_keeps_waiting():
    respond, reset = make_handlers(make_graph())
    chat, _, tid, _ = reset()
    chat, _, status, _ = frames(respond, "My ID is 99999", chat, tid)[-1]
    assert status == WAITING and "couldn't find" in chat[-1]["content"]


def test_empty_message_does_nothing():
    respond, reset = make_handlers(make_graph())
    chat, _, tid, _ = reset()
    (only,) = frames(respond, "   ", chat, tid)
    assert only[0] == chat and only[2] == READY


def test_reset_gives_a_new_thread_and_clears_chat():
    respond, reset = make_handlers(make_graph(supervisor_replies=[say("Hi!")]))
    chat, _, tid, _ = reset()
    frames(respond, "customer id 5", chat, tid)
    new_chat, box, new_tid, status = reset()
    assert new_tid != tid and new_chat == welcome_chat() and box == "" and status == READY
    # The new conversation must verify again.
    assert frames(respond, "show my invoices", new_chat, new_tid)[-1][2] == WAITING


def test_two_sessions_do_not_share_verification():
    respond, reset = make_handlers(make_graph(supervisor_replies=[say("Hi!")]))
    (chat_a, _, tid_a, _), (chat_b, _, tid_b, _) = reset(), reset()
    frames(respond, "customer id 5", chat_a, tid_a)
    assert frames(respond, "show my invoices", chat_b, tid_b)[-1][2] == WAITING


def test_graph_error_shows_friendly_message_and_error_status():
    class Broken:
        def get_state(self, config):
            raise RuntimeError("database exploded")

    respond, reset = make_handlers(Broken())
    chat, _, tid, _ = reset()
    chat, _, status, send = frames(respond, "hello", chat, tid)[-1]
    assert status == ERROR and chat[-1]["content"] == ERROR_REPLY and send["interactive"] is True


def test_ui_builds():
    assert isinstance(build_ui(make_graph()), gr.Blocks)
