"""The help-center knowledge base: chunks in a ChromaDB collection, searched by vector and keyword together.

Hybrid search: the query runs as a vector search (ChromaDB, cosine distance) and a BM25 keyword search.
The two rankings are merged with Reciprocal Rank Fusion, so a passage found by both ranks highest, a
passage found by only one still counts, and neither score scale has to be tuned against the other.
"""
from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from pathlib import Path

import chromadb

from src.config import get_settings
from src.observability.tracing import traced
from src.rag.chunking import DOCS_DIR, Chunk, corpus_hash, load_chunks
from src.rag.embeddings import Embedder, build_embedder
from src.rag.keyword import BM25

log = logging.getLogger(__name__)

COLLECTION = "help_center"
RRF_K = 60  # the usual constant: damps the gap between rank 1 and rank 2


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float                              # fused RRF score, higher is better
    matched_by: tuple[str, ...]               # ("keyword",), ("vector",) or both
    vector_distance: float | None = None      # cosine distance, 0 = same meaning
    keyword_score: float | None = None        # BM25 score


@dataclass
class KnowledgeBase:
    embedder: Embedder
    persist_dir: Path | None = None           # None = in memory (tests)
    docs_dir: Path = DOCS_DIR
    max_distance: float = 0.8                 # vector matches further than this are ignored
    keyword_weight: float = 1.0
    vector_weight: float = 1.0
    rebuilt: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.chunks = load_chunks(self.docs_dir)
        self.by_id = {c.id: c for c in self.chunks}
        self.bm25 = BM25([c.indexed_text for c in self.chunks])
        settings = chromadb.Settings(anonymized_telemetry=False)
        if self.persist_dir is None:
            client = chromadb.EphemeralClient(settings=settings)
        else:
            Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.persist_dir), settings=settings)
        self.collection = self._open(client)

    def _open(self, client):
        """Reuse the stored index if it was built from the same articles with the same model; else rebuild."""
        fingerprint = {"corpus_hash": corpus_hash(self.chunks), "embedder": self.embedder.name}
        try:
            existing = client.get_collection(COLLECTION)
            meta = existing.metadata or {}
            if all(meta.get(k) == v for k, v in fingerprint.items()) and existing.count() == len(self.chunks):
                return existing
            client.delete_collection(COLLECTION)
        except Exception:  # noqa: BLE001 - "not found" differs between ChromaDB versions
            pass
        collection = client.create_collection(
            COLLECTION, metadata=fingerprint, configuration={"hnsw": {"space": "cosine"}}
        )
        collection.add(
            ids=[c.id for c in self.chunks],
            documents=[c.indexed_text for c in self.chunks],
            embeddings=self.embedder.embed([c.indexed_text for c in self.chunks]),
            metadatas=[{"article": c.article, "section": c.section, "source": c.source} for c in self.chunks],
        )
        self.rebuilt = True
        log.info("knowledge base indexed", extra={"fields": {"chunks": len(self.chunks), **fingerprint}})
        return collection

    @traced("rag.vector_search", "retriever", lambda i: {"query": i.get("query"), "n": i.get("n")})
    def vector_search(self, query: str, n: int) -> list[tuple[str, float]]:
        result = self.collection.query(
            query_embeddings=self.embedder.embed([query]), n_results=min(n, len(self.chunks)), include=["distances"]
        )
        pairs = zip(result["ids"][0], result["distances"][0])
        return [(cid, float(d)) for cid, d in pairs if d <= self.max_distance]

    @traced("rag.keyword_search", "retriever", lambda i: {"query": i.get("query"), "n": i.get("n")})
    def keyword_search(self, query: str, n: int) -> list[tuple[str, float]]:
        return [(self.chunks[i].id, score) for i, score in self.bm25.top(query, n)]

    def search(self, query: str, k: int = 4) -> list[Hit]:
        query = (query or "").strip()
        if not query:
            raise ValueError("Please give a question or some words to search for.")
        candidates = max(k * 3, 10)
        vector = self.vector_search(query, candidates)
        keyword = self.keyword_search(query, candidates)
        return self._fuse(vector, keyword, k)

    @traced("rag.fusion", "chain", lambda i: {"vector": i.get("vector"), "keyword": i.get("keyword"), "k": i.get("k")})
    def _fuse(self, vector: list[tuple[str, float]], keyword: list[tuple[str, float]], k: int) -> list[Hit]:
        """Reciprocal Rank Fusion of the two rankings."""
        fused: dict[str, float] = {}
        for weight, ranking in ((self.vector_weight, vector), (self.keyword_weight, keyword)):
            for rank, (cid, _score) in enumerate(ranking, start=1):
                fused[cid] = fused.get(cid, 0.0) + weight / (RRF_K + rank)
        distances, bm25 = dict(vector), dict(keyword)
        hits = [
            Hit(
                chunk=self.by_id[cid],
                score=round(score, 5),
                matched_by=tuple(name for name, found in (("keyword", cid in bm25), ("vector", cid in distances)) if found),
                vector_distance=round(distances[cid], 4) if cid in distances else None,
                keyword_score=round(bm25[cid], 3) if cid in bm25 else None,
            )
            for cid, score in fused.items()
        ]
        hits.sort(key=lambda h: (-h.score, h.chunk.id))
        return hits[:k]


_lock = threading.Lock()
_kb: KnowledgeBase | None = None


def get_knowledge_base() -> KnowledgeBase:
    """The process-wide knowledge base, built (or loaded from CHROMA_DIR) on first use."""
    global _kb
    with _lock:
        if _kb is None:
            s = get_settings()
            _kb = KnowledgeBase(
                embedder=build_embedder(s),
                persist_dir=s.chroma_dir,
                max_distance=s.rag_max_distance,
                keyword_weight=s.rag_keyword_weight,
                vector_weight=s.rag_vector_weight,
            )
        return _kb


def set_knowledge_base(kb: KnowledgeBase | None) -> None:
    """Replace the shared knowledge base (tests use an in-memory one with a fake embedder)."""
    global _kb
    with _lock:
        _kb = kb
