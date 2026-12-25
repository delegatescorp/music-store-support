"""One JSON log line per step of a turn: graph nodes, model calls and tool calls.

It receives the same callback events as the LangSmith tracer, so trace_id and run_id are the same in
both. Masking happens in the log formatter, or here before a payload is shortened.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import BaseMessage
from langgraph.errors import GraphInterrupt, ParentCommand

from src.llm.errors import TRANSIENT
from src.observability.masking import mask_text

log = logging.getLogger("trace")

AGENT_TAGS = {"music_agent": "music", "invoice_agent": "invoice", "help_agent": "help"}
INNER_NODES = ("agent", "tools")  # wrappers inside each agent; their model and tool calls are logged instead
_RETRY_TAG = "retry:attempt:"


@dataclass
class _Step:
    run_type: str
    name: str
    parent: UUID | None
    metadata: dict
    tags: list[str]
    started: float
    number: int | None = None  # None = not logged
    input: Any = None
    extra: dict = field(default_factory=dict)


def _describe(value: Any) -> str:
    """A short, readable form of a step's input or output."""
    if isinstance(value, BaseMessage):
        calls = [f"{c['name']}({json.dumps(c['args'], ensure_ascii=False, default=str)})"
                 for c in getattr(value, "tool_calls", None) or []]
        return " ".join(filter(None, [f"{value.type}:", str(value.text).strip(), *(f"tool_call {c}" for c in calls)]))
    if isinstance(value, dict) and value.get("messages"):
        value = value["messages"]
    if isinstance(value, (list, tuple)) and value and isinstance(value[-1], BaseMessage):
        return f"[{len(value)} messages] {_describe(value[-1])}"
    return value if isinstance(value, str) else str(value)


class StepLogger(BaseCallbackHandler):
    """Create one per turn. ``annotate(tags, metadata)`` labels the turn's root trace."""

    run_inline = True

    def __init__(self, session_id: str, *, max_chars: int = 2000, max_retries: int = 2,
                 annotate: Callable[[list[str], dict], None] = lambda tags, metadata: None):
        self.session_id = session_id
        self.max_chars, self.max_retries, self.annotate = max_chars, max_retries, annotate
        self.providers: list[str] = []  # providers that answered, in order of first use
        self.fallback_reason: str | None = None
        self._steps: dict[UUID, _Step] = {}
        self._failures: dict[str, str] = {}  # role -> why its primary model last failed
        self._trace_id: UUID | None = None
        self._count = 0
        self._lock = threading.Lock()

    # --- start events ---
    def _start(self, run_type, name, run_id, parent_run_id, tags, metadata, value, logged) -> None:
        with self._lock:
            if parent_run_id is None:
                self._trace_id = run_id
            step = _Step(run_type, name, parent_run_id, metadata or {}, tags or [], time.perf_counter(), input=value)
            if logged:
                self._count += 1
                step.number = self._count
            self._steps[run_id] = step

    def on_chain_start(self, serialized, inputs, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "chain"
        parent = self._steps.get(parent_run_id)
        is_node = name == (metadata or {}).get("langgraph_node") and name not in INNER_NODES
        repeated = parent is not None and parent.name == name  # a subgraph runs inside a node of the same name
        self._start("chain", name, run_id, parent_run_id, tags, metadata, inputs,
                    logged=parent_run_id is None or (is_node and not repeated))

    def on_chat_model_start(self, serialized, messages, *, run_id, parent_run_id=None, tags=None, metadata=None, **kwargs):
        meta = metadata or {}
        name = f"{meta.get('role') or meta.get('langgraph_node') or 'model'}.llm"
        self._start("llm", name, run_id, parent_run_id, tags, meta, messages[0], logged=True)

    def on_tool_start(self, serialized, input_str, *, run_id, parent_run_id=None, tags=None, metadata=None,
                      inputs=None, **kwargs):
        name = kwargs.get("name") or (serialized or {}).get("name") or "tool"
        # `state` is the whole conversation, injected into handoff tools; it is not an argument the model chose.
        args = {k: v for k, v in inputs.items() if k != "state"} if isinstance(inputs, dict) else input_str
        self._start("tool", name, run_id, parent_run_id, tags, metadata, args, logged=True)
        agent = AGENT_TAGS.get(name.removeprefix("transfer_to_"))
        if agent:
            self.annotate([f"agent:{agent}"], {})

    # --- end events ---
    def on_chain_end(self, outputs, *, run_id, **kwargs):
        # The turn in which a customer verifies starts without an ID; add it to the trace once known.
        verified = getattr(outputs, "update", None)
        if isinstance(verified, dict) and verified.get("customer_id"):
            self.annotate([], {"customer_id": verified["customer_id"]})
        self._finish(run_id, "success", output=outputs)

    def on_tool_end(self, output, *, run_id, **kwargs):
        self._finish(run_id, "success", output=output)

    def on_llm_end(self, response, *, run_id, **kwargs):
        step = self._steps.get(run_id)
        if step is None:
            return
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None)
        if usage:
            step.extra["tokens"] = {"prompt": usage["input_tokens"], "completion": usage["output_tokens"],
                                    "total": usage["total_tokens"]}
        provider = step.metadata.get("provider")
        status = "success"
        if provider:
            if provider not in self.providers:
                self.providers.append(provider)
            if step.metadata.get("is_fallback"):
                status = "fallback_triggered"
                self.fallback_reason = self._failures.get(step.metadata.get("role", ""), "primary model failed")
                step.extra["fallback_reason"] = self.fallback_reason
                self.annotate([f"fallback:{provider}"], {"fallback_reason": self.fallback_reason})
            else:
                self.annotate([f"provider:{provider}"], {})
        self._finish(run_id, status, output=message)

    def on_llm_error(self, error, *, run_id, **kwargs):
        step = self._steps.get(run_id)
        if step is None:
            return
        attempt = self._attempt(step)
        if not step.metadata.get("is_fallback"):
            kind = f"{type(error).__module__.split('.')[0]}.{type(error).__name__}"
            self._failures[step.metadata.get("role", "")] = f"{kind}: {error} (after {attempt} attempt(s))"
        will_retry = (isinstance(error, TRANSIENT) and attempt <= self.max_retries
                      and not step.metadata.get("is_fallback"))
        self._finish(run_id, "retry" if will_retry else "error", error=error)

    def on_chain_error(self, error, *, run_id, **kwargs):
        # LangGraph uses exceptions to pause for the customer and to hand over to another agent.
        if isinstance(error, GraphInterrupt):
            self._finish(run_id, "waiting_for_input")
        elif isinstance(error, ParentCommand):
            self._finish(run_id, "success")
        else:
            self._finish(run_id, "error", error=error)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self._finish(run_id, "error", error=error)

    # --- helpers ---
    def _attempt(self, step: _Step) -> int:
        """The retry tag sits on the model run, or on the chain around it."""
        current: _Step | None = step
        for _ in range(3):
            if current is None:
                break
            for tag in current.tags:
                if tag.startswith(_RETRY_TAG):
                    return int(tag.removeprefix(_RETRY_TAG))
            current = self._steps.get(current.parent)
        return 1

    def _agent(self, step: _Step) -> str | None:
        """The innermost specialist this step ran in, from LangGraph's namespace ('supervisor:..|music_agent:..')."""
        names = [part.split(":")[0] for part in str(step.metadata.get("langgraph_checkpoint_ns", "")).split("|")]
        return next((AGENT_TAGS[n] for n in reversed(names) if n in AGENT_TAGS), None)

    def _shorten(self, value: Any) -> str | None:
        if value is None:
            return None
        text = mask_text(_describe(value))  # mask first: a cut-off email would no longer be recognised
        if log.isEnabledFor(logging.DEBUG) or len(text) <= self.max_chars:
            return text
        return f"{text[:self.max_chars]}... [{len(text) - self.max_chars} more characters]"

    def _finish(self, run_id: UUID, status: str, output: Any = None, error: BaseException | None = None) -> None:
        # Finished steps are kept until the turn ends: later steps look up their parents.
        step = self._steps.get(run_id)
        if step is None or step.number is None:
            return
        level = {"error": logging.ERROR, "retry": logging.WARNING, "fallback_triggered": logging.WARNING}.get(
            status, logging.INFO)
        log.log(level, "step", extra={"fields": {
            "trace_id": str(self._trace_id),
            "run_id": str(run_id),
            "parent_run_id": str(step.parent) if step.parent else None,
            "session_id": self.session_id,
            "step_number": step.number,
            "step_name": step.name,
            "run_type": step.run_type,
            "agent": self._agent(step),
            "provider": step.metadata.get("provider"),
            "model": step.metadata.get("ls_model_name"),
            "attempt": self._attempt(step) if step.run_type == "llm" else None,
            "status": status,
            "latency_ms": round((time.perf_counter() - step.started) * 1000),
            "tokens": step.extra.get("tokens"),
            "fallback_reason": step.extra.get("fallback_reason"),
            "input": self._shorten(step.input),
            "output": self._shorten(output),
            "error": {"type": type(error).__name__, "message": self._shorten(str(error))} if error else None,
        }})
