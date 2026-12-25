"""One masked trace per customer message. A local web server stands in for LangSmith; nothing leaves the machine."""
import gzip
import json
import logging
import threading
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from langchain_core.tracers.langchain import LangChainTracer
from langchain_core.tracers.run_collector import RunCollectorCallbackHandler

from src.config import get_settings
from src.graph import runner
from src.graph.runner import send_message
from src.observability import tracing
from src.observability.logging import JsonFormatter, setup_logging
from tests.fakes import call, make_graph, say

EMAIL, PHONE = "frantisekw@jetbrains.com", "+420 2 4172 5555"


def music_graph():
    return make_graph(
        supervisor_replies=[call("transfer_to_music_agent", reason="asks about AC/DC"), say("We have two albums.")],
        music_replies=[call("get_albums_by_artist", artist="AC/DC"), say("Two albums.")],
    )


@pytest.fixture
def fake_langsmith():
    received: list[str] = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self):
            body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            if self.command != "GET":
                if self.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                received.append(body.decode("utf-8", "replace"))
            self.send_response(200 if self.command == "GET" else 202)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(b"{}")

        do_GET = do_POST = do_PATCH = _reply

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", received
    server.shutdown()
    server.server_close()


def tracing_settings(endpoint, **changes):
    return replace(get_settings(), langsmith_tracing=True, langsmith_api_key="lsv2_test",
                   langsmith_endpoint=endpoint, **changes)


def descendants(run):
    for child in run.child_runs:
        yield child
        yield from descendants(child)


def test_one_root_trace_with_tags_metadata_and_ordered_steps():
    collector = RunCollectorCallbackHandler()
    turn = send_message(music_graph(), "t1", "customer id 5, do you have AC/DC?", callbacks=[collector])

    (root,) = collector.traced_runs
    assert root.name == "support_query" and str(root.id) == turn.trace_id
    assert {"agent:music", "env:" + get_settings().app_env} <= set(root.tags)
    metadata = root.extra["metadata"]
    assert metadata["session_id"] == metadata["thread_id"] == "t1" and metadata["customer_id"] == 5
    names = [r.name for r in sorted(descendants(root), key=lambda r: r.start_time)]
    expected = ["verify_info", "load_memory", "supervisor", "transfer_to_music_agent", "music_agent",
                "get_albums_by_artist", "create_memory"]
    assert [names.index(n) for n in expected] == sorted(names.index(n) for n in expected)
    handoff = next(r for r in descendants(root) if r.name == "transfer_to_music_agent")
    assert "asks about AC/DC" in str(handoff.inputs)


def test_everything_sent_to_langsmith_is_masked(fake_langsmith, monkeypatch):
    endpoint, received = fake_langsmith
    client = tracing.build_client(tracing_settings(endpoint))
    monkeypatch.setattr(runner, "new_tracer", lambda: LangChainTracer(client=client, project_name="test"))

    graph = make_graph(supervisor_replies=[say("Hello."), say("Noted.")])
    send_message(graph, "t2", f"my email is {EMAIL}")
    send_message(graph, "t2", f"call me on {PHONE}")
    client.flush()

    sent = "\n".join(received)
    assert "support_query" in sent and "[EMAIL]" in sent and "[PHONE]" in sent
    assert "db.run_query" in sent and "db.lookup_customer" in sent and "memory.get_profile" in sent
    assert "jetbrains" not in sent and "4172 5555" not in sent


def test_help_center_search_is_traced_as_retriever_runs(fake_langsmith, monkeypatch):
    endpoint, received = fake_langsmith
    client = tracing.build_client(tracing_settings(endpoint))
    monkeypatch.setattr(runner, "new_tracer", lambda: LangChainTracer(client=client, project_name="test"))

    graph = make_graph(
        supervisor_replies=[call("transfer_to_help_agent", reason="refund policy"), say("Within 14 days.")],
        help_replies=[call("search_help_center", query="Can I get a refund?"), say("Within 14 days.")],
    )
    send_message(graph, "t-rag", "customer id 5, can I get a refund?")
    client.flush()

    sent = "\n".join(received)
    for name in ("help_agent", "search_help_center", "rag.retrieve", "rag.vector_search", "rag.keyword_search",
                 "rag.fusion"):
        assert f'"name":"{name}"' in sent.replace(" ", ""), name
    assert '"run_type":"retriever"' in sent.replace(" ", "")
    # The retriever's output is the passages as documents, so LangSmith shows what the answer was based on.
    assert "page_content" in sent and "Refunds and returns" in sent and "matched_by" in sent


def test_errors_sent_to_langsmith_are_masked(fake_langsmith, monkeypatch):
    endpoint, received = fake_langsmith
    client = tracing.build_client(tracing_settings(endpoint))
    monkeypatch.setattr(runner, "new_tracer", lambda: LangChainTracer(client=client, project_name="test"))

    def broken(texts):
        raise RuntimeError(f"could not store {EMAIL}")

    graph = make_graph(supervisor_replies=[say("Hello.")])
    monkeypatch.setattr("src.graph.builder.load_profile", lambda store, cid: broken([]))
    with pytest.raises(RuntimeError):
        send_message(graph, "t3", "customer id 5")
    client.flush()
    sent = "\n".join(received)
    assert "could not store [EMAIL]" in sent and "jetbrains" not in sent


def test_hide_inputs_in_prod(fake_langsmith, monkeypatch):
    endpoint, received = fake_langsmith
    client = tracing.build_client(tracing_settings(endpoint, langsmith_hide_inputs_prod=True, app_env="prod"))
    monkeypatch.setattr(runner, "new_tracer", lambda: LangChainTracer(client=client, project_name="test"))
    traced = tracing.traced("probe")(lambda question: "an answer")
    from langchain_core.runnables import RunnableLambda
    RunnableLambda(lambda x: traced(x)).invoke(
        "a private question", {"callbacks": [LangChainTracer(client=client, project_name="test")]})
    client.flush()
    sent = "\n".join(received)
    assert "an answer" in sent and "a private question" not in sent


def test_unreachable_langsmith_only_warns(monkeypatch, caplog):
    monkeypatch.setattr(tracing, "_ready", False)
    monkeypatch.setattr(tracing, "_client", None)
    monkeypatch.setattr(tracing, "get_settings", lambda: tracing_settings("http://127.0.0.1:9"))
    graph = music_graph()
    with caplog.at_level(logging.WARNING, logger="src.observability.tracing"):
        turn = send_message(graph, "t4", "customer id 5, do you have AC/DC?")
        send_message(make_graph(), "t5", "hello")
    assert turn.replies[-1] == "We have two albums."
    assert [r.message for r in caplog.records].count("tracing is off: LangSmith could not be reached") == 1


def test_missing_langsmith_key_only_warns(caplog):
    settings = replace(get_settings(), langsmith_tracing=True, langsmith_api_key=None)
    assert tracing.build_client(settings) is None
    assert "LANGSMITH_API_KEY is not set" in caplog.text


def test_langchain_cannot_trace_unmasked_on_its_own():
    from langsmith.utils import tracing_is_enabled
    get_settings()
    assert not tracing_is_enabled()


# --- the local step log ---
def step_lines(caplog):
    return [json.loads(JsonFormatter().format(r)) for r in caplog.records if r.name == "trace"]


def test_step_log_has_every_field_and_shares_the_trace_id(caplog):
    with caplog.at_level(logging.INFO, logger="trace"):
        turn = send_message(music_graph(), "t6", f"customer id 5, {EMAIL}, do you have AC/DC?")
    lines = step_lines(caplog)
    fields = {"timestamp", "level", "trace_id", "run_id", "parent_run_id", "session_id", "step_number", "step_name",
              "run_type", "agent", "provider", "model", "attempt", "input", "output", "latency_ms", "tokens",
              "status", "error", "fallback_reason"}
    assert all(fields <= set(line) for line in lines)
    assert {line["trace_id"] for line in lines} == {turn.trace_id}
    numbers = [line["step_number"] for line in lines]
    assert sorted(numbers) == list(range(1, len(lines) + 1))
    tool = next(line for line in lines if line["step_name"] == "get_albums_by_artist")
    assert tool["agent"] == "music" and "AC/DC" in tool["input"]
    assert "jetbrains" not in json.dumps(lines)


def test_pausing_for_the_customer_is_not_logged_as_an_error(caplog):
    with caplog.at_level(logging.INFO, logger="trace"):
        send_message(make_graph(), "t7", "show my invoices")
        send_message(music_graph(), "t8", "customer id 5, AC/DC?")
    statuses = {line["step_name"]: line["status"] for line in step_lines(caplog)}
    assert statuses["human_input"] == "waiting_for_input" and "error" not in statuses.values()


def test_long_payloads_are_masked_before_they_are_shortened(caplog):
    text = "x" * 20 + " " + EMAIL
    logger = runner.StepLogger("s", max_chars=35)
    with caplog.at_level(logging.INFO, logger="trace"):
        assert "frantisek" not in logger._shorten(text)
        assert logger._shorten("y" * 50).endswith("[15 more characters]")


def test_log_file_is_written_and_masked(tmp_path, monkeypatch):
    root = logging.getLogger()
    before, level = list(root.handlers), root.level
    monkeypatch.setattr("src.observability.logging._CONFIGURED", False)
    try:
        setup_logging("INFO", tmp_path)
        logging.getLogger("trace").info("from %s", EMAIL)
        for handler in root.handlers:
            handler.flush()
        (line,) = (tmp_path / "agent_trace.jsonl").read_text(encoding="utf-8").splitlines()
        assert json.loads(line)["message"] == "from [EMAIL]"
    finally:
        for handler in [h for h in root.handlers if h not in before]:
            root.removeHandler(handler)
            handler.close()
        root.setLevel(level)


def test_run_ids_are_not_mistaken_for_phone_numbers():
    from src.observability.masking import mask
    run_id = "019b1234-4123-7123-8123-012345678901"
    assert mask(f"run {run_id} called +420 2 4172 5555") == f"run {run_id} called [PHONE]"
