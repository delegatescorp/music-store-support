"""Run the guide's reviewer scenarios end to end against the real model (costs a few cents).

Usage:  python scripts/eval_flow.py
Uses a throwaway in-memory preference store, so your saved preferences are not touched.
"""
from __future__ import annotations

import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.store.memory import InMemoryStore  # noqa: E402

from src.graph.builder import build_graph  # noqa: E402
from src.graph.runner import send_message  # noqa: E402
from src.memory import load_profile  # noqa: E402

results: list[tuple[str, bool]] = []


def check(name: str, ok: bool) -> None:
    results.append((name, ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}")


def say(graph, tid: str, text: str):
    turn = send_message(graph, tid, text)
    print(f"\nUSER: {text}")
    for reply in turn.replies:
        print(f"BOT:  {reply}")
    print(f"      (agents={turn.agents}, waiting={turn.waiting_for_input}, customer_id={turn.customer_id})")
    return turn


def main() -> int:
    store = InMemoryStore()
    graph = build_graph(store=store)

    print("=== Scenario 1 + 3: verify, then invoices")
    tid = str(uuid.uuid4())
    t = say(graph, tid, "Hi, I'd like to see my invoices.")
    check("asks for identifier and waits", t.waiting_for_input and t.customer_id is None)
    t = say(graph, tid, "My customer ID is 5")
    check("verified as 5", t.customer_id == 5 and not t.waiting_for_input)
    check("original invoice request answered by invoice agent", "invoice_agent" in t.agents)
    check("newest invoice 361 / 2025-05-06 mentioned", any("2025-05-06" in r or "361" in r for r in t.replies))
    t = say(graph, tid, "Show me my recent purchases.")
    check("not asked to verify again", not t.waiting_for_input and "invoice_agent" in t.agents)

    print("\n=== Scenario 2: music browsing")
    t = say(graph, tid, "What rock albums do you have?")
    check("routed to music agent only", t.agents == ["music_agent"])

    print("\n=== Scenario 4: preference memory")
    t = say(graph, tid, "I really love jazz and AC/DC.")
    prefs = [p.casefold() for p in load_profile(store, 5).music_preferences]
    check("saved jazz and AC/DC", "jazz" in prefs and "ac/dc" in prefs)
    t = say(graph, tid, "Do you have any blues?")
    prefs = [p.casefold() for p in load_profile(store, 5).music_preferences]
    check("question not saved", "blues" not in prefs)
    new_tid = str(uuid.uuid4())
    say(graph, new_tid, "frantisekw@jetbrains.com")
    state = graph.get_state({"configurable": {"thread_id": new_tid}}).values
    check("new conversation loads preferences", "jazz" in state.get("loaded_memory", "").casefold())
    t = say(graph, new_tid, "Can you recommend something I'd like?")
    check("music agent references a saved preference",
          "music_agent" in t.agents and any(w in " ".join(t.replies).casefold() for w in ("jazz", "ac/dc")))

    print("\n=== Scenario 5: off-topic (verified thread)")
    t = say(graph, tid, "What's the weather today?")
    check("declined without any agent", t.agents == [])

    print("\n=== Scenario 6: failed verification then phone")
    tid6 = str(uuid.uuid4())
    t = say(graph, tid6, "My ID is 99999")
    check("not found, waiting for retry", t.waiting_for_input and t.customer_id is None
          and "couldn't find" in " ".join(t.replies))
    t = say(graph, tid6, "+420 2 4172 5555")
    check("phone verifies customer 5", t.customer_id == 5)

    passed = sum(ok for _, ok in results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
