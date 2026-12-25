"""Help-center search: hybrid retrieval (ChromaDB vectors + BM25 keywords) over the store's policy articles.

In LangSmith each search shows as a "retriever" run (rag.retrieve) whose output is the retrieved passages
as documents, with child runs for the vector search, the keyword search and the fusion step.
"""
from __future__ import annotations

import logging

from src.config import get_settings
from src.observability.tracing import traced
from src.rag import get_knowledge_base
from src.tools.envelope import clamp_limit, envelope, tool_guard

log = logging.getLogger("src.tools")

METHOD = "hybrid: vector (ChromaDB) + keyword (BM25), merged by reciprocal rank fusion"


@traced("rag.retrieve", "retriever", lambda i: {"query": i.get("query"), "k": i.get("k")})
def retrieve(query: str, k: int) -> list[dict]:
    """The best passages as LangSmith documents: page_content plus metadata (article, scores, method)."""
    kb = get_knowledge_base()
    return [
        {
            "page_content": h.chunk.text,
            "metadata": {
                "article": h.chunk.article,
                "section": h.chunk.section,
                "source": h.chunk.source,
                "chunk_id": h.chunk.id,
                "matched_by": list(h.matched_by),
                "rrf_score": h.score,
                "vector_distance": h.vector_distance,
                "keyword_score": h.keyword_score,
                "embedding_model": kb.embedder.name,
            },
        }
        for h in kb.search(query, k=k)
    ]


@tool_guard
def search_help_center(query: str, limit: int | None = None) -> str:
    """Passages from the help articles that best answer the question, best first."""
    limit = clamp_limit(get_settings().rag_top_k if limit is None else limit)
    try:
        docs = retrieve(query, limit)
        embedder = get_knowledge_base().embedder.name
    except ValueError:
        raise
    except Exception:  # noqa: BLE001 - a broken index or model must not break the conversation
        log.exception("help center search failed")
        return envelope("error", message="The help articles could not be searched right now. Please try again.")
    summary = {"query": query.strip(), "method": METHOD, "embedding_model": embedder}
    if not docs:
        return envelope("not_found", message="No help article covers this question.", summary=summary)
    results = [
        {
            "article": d["metadata"]["article"],
            "section": d["metadata"]["section"],
            "source": d["metadata"]["source"],
            "text": d["page_content"],
            "matched_by": d["metadata"]["matched_by"],
            "score": d["metadata"]["rrf_score"],
        }
        for d in docs
    ]
    return envelope("ok", results, message=f"Found {len(results)} relevant passage(s).", summary=summary)
