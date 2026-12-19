"""Phase 1 check 3: interrupt() pauses a graph, Command(resume=...) continues it (no LLM)."""
from typing import TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt


class State(TypedDict, total=False):
    identifier: str
    customer_id: int | None


def human_input(state: State) -> dict:
    answer = interrupt("Please provide your customer ID, email or phone number.")
    return {"identifier": answer}


def verify(state: State) -> dict:
    return {"customer_id": int(state["identifier"]) if state["identifier"].isdigit() else None}


builder = StateGraph(State)
builder.add_node("human_input", human_input)
builder.add_node("verify", verify)
builder.add_edge(START, "human_input")
builder.add_edge("human_input", "verify")
builder.add_edge("verify", END)
graph = builder.compile(checkpointer=MemorySaver())

config = {"configurable": {"thread_id": "check-3"}}
first = graph.invoke({}, config)
paused = "__interrupt__" in first
print(f"Paused with prompt: {first['__interrupt__'][0].value!r}" if paused else "Did not pause")
print(f"Next node while paused: {graph.get_state(config).next}")

final = graph.invoke(Command(resume="5"), config)
print(f"After resume: {final}")
ok = paused and final.get("customer_id") == 5
print("CHECK 3 PASSED" if ok else "CHECK 3 FAILED")
