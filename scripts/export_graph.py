"""Write the support graph as a Mermaid diagram to docs/graph.mmd (paste into mermaid.live to view)."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from langgraph.store.memory import InMemoryStore  # noqa: E402

from src.agents.supervisor import build_supervisor  # noqa: E402
from src.graph.builder import build_graph  # noqa: E402
from src.graph.verification import regex_identifier_extractor  # noqa: E402
from tests.fakes import scripted  # noqa: E402

# Scripted models: drawing the graph needs no API key.
supervisor = build_supervisor(scripted(), scripted(), scripted(), scripted()).compile(name="supervisor")
graph = build_graph(
    supervisor=supervisor,
    identifier_extractor=regex_identifier_extractor,
    preference_extractor=lambda texts: [],
    store=InMemoryStore(),
)
out = ROOT / "docs" / "graph.mmd"
out.write_text(graph.get_graph(xray=1).draw_mermaid(), encoding="utf-8")
print(f"wrote {out}")
