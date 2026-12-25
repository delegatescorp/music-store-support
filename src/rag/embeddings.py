"""Embedding models. 'local' runs all-MiniLM-L6-v2 in-process (ChromaDB's ONNX build, no API key);
'openai' calls an OpenAI-compatible embeddings endpoint, Azure OpenAI included, with the chat key and URL."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from src.config import Settings

LOCAL_MODEL = "all-MiniLM-L6-v2"


@dataclass(frozen=True)
class Embedder:
    name: str                                   # stored with the index; a different name triggers a rebuild
    embed: Callable[[list[str]], list[list[float]]]


def _local() -> Embedder:
    from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

    model = DefaultEmbeddingFunction()  # downloads the ~80 MB model once, into ~/.cache/chroma
    return Embedder(f"local:{LOCAL_MODEL}", lambda texts: [[float(x) for x in v] for v in model(texts)])


def _openai(settings: Settings) -> Embedder:
    from langchain_openai import OpenAIEmbeddings

    model = OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=settings.openai_api_key,
        base_url=settings.openai_base_url,
        check_embedding_ctx_length=False,  # send plain strings: Azure deployments reject token arrays
        timeout=settings.llm_timeout_seconds,
    )
    return Embedder(f"openai:{settings.embedding_model}", model.embed_documents)


def build_embedder(settings: Settings) -> Embedder:
    provider = settings.embedding_provider
    if provider == "local":
        return _local()
    if provider == "openai":
        return _openai(settings)
    raise ValueError(f"EMBEDDING_PROVIDER must be 'local' or 'openai', not {provider!r}")
