"""Gradio chat interface. One browser tab = one session = one conversation thread.

Nothing mutable is shared between sessions: each tab keeps its own thread_id in gr.State.
The graph's checkpointer holds the conversation; send_message() decides whether a message
starts a new turn or resumes a paused verification step.
"""
from __future__ import annotations

import logging
import uuid
from collections.abc import Iterator

import gradio as gr

from src.graph.runner import TurnResult, send_message

log = logging.getLogger(__name__)

TITLE = "Music Store Support"
WELCOME = (
    "Hi! I can help you browse our music catalog and look up your invoices and purchases. "
    "To get started, tell me what you need, along with your Customer ID, email address or phone number."
)
ERROR_REPLY = "Sorry, something went wrong on our side. Please try again in a moment."

READY = "🟢 **Ready**"
PROCESSING = "⏳ **Processing...**"
WAITING = "🔐 **Waiting for verification**: reply with your Customer ID, email address or phone number."
NOT_VERIFIED = "⚪ **Not verified**"
ERROR = "🔴 **Error**: your message could not be processed. Please try again."

EXAMPLES = [
    "Hi, I'd like to see my invoices.",
    "My customer ID is 5",
    "What rock albums do you have?",
    "Show me my recent purchases.",
    "I really love jazz and AC/DC.",
    "What's the weather today?",
]

Chat = list[dict]


def new_thread_id() -> str:
    return str(uuid.uuid4())


def status_for(turn: TurnResult) -> str:
    if turn.waiting_for_input:
        return WAITING
    if turn.customer_id:
        return f"✅ **Verified as customer {turn.customer_id}**"
    return NOT_VERIFIED


def welcome_chat() -> Chat:
    return [{"role": "assistant", "content": WELCOME}]


def make_handlers(graph):
    """The UI's event handlers, bound to one compiled graph. Kept separate from layout for testing."""

    def respond(text: str, chat: Chat, thread_id: str, status: str) -> Iterator[tuple]:
        """Yields (chat, textbox, status, send_enabled): first a 'processing' frame, then the result."""
        text = (text or "").strip()
        if not text:
            yield chat, "", status, gr.update(interactive=True)
            return
        chat = [*chat, {"role": "user", "content": text}]
        yield chat, "", PROCESSING, gr.update(interactive=False)
        try:
            turn = send_message(graph, thread_id, text)
        except Exception:
            log.exception("turn failed", extra={"fields": {"thread_id": thread_id}})
            yield [*chat, {"role": "assistant", "content": ERROR_REPLY}], "", ERROR, gr.update(interactive=True)
            return
        replies = [{"role": "assistant", "content": reply} for reply in turn.replies]
        log.info("turn done", extra={"fields": {"thread_id": thread_id, "trace_id": turn.trace_id, "agents": turn.agents,
                                                "waiting": turn.waiting_for_input}})
        yield [*chat, *replies], "", status_for(turn), gr.update(interactive=True)

    def reset() -> tuple:
        """New conversation: fresh thread, empty chat. Saved preferences stay; verification starts again."""
        thread_id = new_thread_id()
        log.info("new conversation", extra={"fields": {"thread_id": thread_id}})
        return welcome_chat(), "", thread_id, READY

    return respond, reset


def build_ui(graph) -> gr.Blocks:
    respond, reset = make_handlers(graph)

    # analytics off: Gradio would otherwise send usage pings to a third party.
    with gr.Blocks(title=TITLE, analytics_enabled=False) as demo:
        gr.Markdown(f"# 🎵 {TITLE}\nAsk about songs, albums, artists and genres, or about your own invoices.")
        thread_id = gr.State()
        status = gr.Markdown(READY, elem_id="status")
        chatbot = gr.Chatbot(value=welcome_chat(), height=520, label="Conversation", buttons=["copy"])
        with gr.Row():
            textbox = gr.Textbox(placeholder="Type your message and press Enter", show_label=False,
                                 scale=8, autofocus=True, max_length=2000)
            send = gr.Button("Send", variant="primary", scale=1)
        new_chat = gr.Button("New conversation", variant="secondary")
        gr.Examples(EXAMPLES, inputs=textbox, label="Try these")

        outputs = [chatbot, textbox, status, send]
        inputs = [textbox, chatbot, thread_id, status]
        textbox.submit(respond, inputs, outputs)
        send.click(respond, inputs, outputs)
        new_chat.click(reset, None, [chatbot, textbox, thread_id, status])
        chatbot.clear(reset, None, [chatbot, textbox, thread_id, status])  # the chat's trash icon = new conversation
        demo.load(reset, None, [chatbot, textbox, thread_id, status])  # every tab gets its own thread

    return demo
