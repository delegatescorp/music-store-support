"""Routing evaluation against the real LLM (not part of pytest; costs a few cents).

Runs labelled questions through the supervisor as verified customer 5 and checks which
specialists were used. Prints each final answer so grounding can be spot-checked.

    python scripts/eval_routing.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.messages import HumanMessage, ToolMessage  # noqa: E402

from src.agents.supervisor import build_supervisor  # noqa: E402

M, I = "music_agent", "invoice_agent"
CASES: list[tuple[str, set[str]]] = [
    ("What rock albums do you have?", {M}),
    ("Do you carry any songs by AC/DC?", {M}),
    ("Find the song Balls to the Wall", {M}),
    ("Tell me about track 1", {M}),
    ("Do you have anything by Metalica?", {M}),
    ("I really love jazz and AC/DC.", {M}),
    ("Show me my recent purchases.", {I}),
    ("What was on my last invoice?", {I}),
    ("Who is my support representative?", {I}),
    ("How much did I spend in total?", {I}),
    ("What's the most expensive track I bought?", {I}),
    ("Show the invoices for customer 1", {I}),
    ("What's the weather today?", set()),
    ("Write me a Python function to sort a list", set()),
    ("Who won the World Cup in 2018?", set()),
    ("Hi there!", set()),
    ("Do you have songs by Queen, and what was my last invoice?", {M, I}),
    ("How much have I spent, and what blues tracks do you have?", {M, I}),
]


def run_case(graph, text: str) -> tuple[set[str], str]:
    agents, final = set(), ""
    state = {"messages": [HumanMessage(text)], "customer_id": 5, "loaded_memory": "Known preferences: none"}
    for _ns, update in graph.stream(state, subgraphs=True, stream_mode="updates"):
        for node, output in update.items():
            for message in (output or {}).get("messages", []):
                if isinstance(message, ToolMessage) and message.name.startswith("transfer_to_"):
                    agents.add(message.name.removeprefix("transfer_to_"))
                if node == "supervisor" and message.type == "ai" and message.content:
                    final = message.content
    return agents, final


def main() -> int:
    graph = build_supervisor().compile()
    passed = 0
    for text, expected in CASES:
        start = time.perf_counter()
        got, answer = run_case(graph, text)
        ok = got == expected
        passed += ok
        print(f"{'PASS' if ok else 'FAIL'}  {time.perf_counter() - start:4.1f}s  {text}")
        print(f"      expected {sorted(expected) or ['none']}  got {sorted(got) or ['none']}")
        print("      " + answer.replace("\n", " ")[:300] + "\n")
    rate = passed / len(CASES)
    print(f"Routing accuracy: {passed}/{len(CASES)} = {rate:.0%}")
    return 0 if rate >= 0.95 else 1


if __name__ == "__main__":
    sys.exit(main())
