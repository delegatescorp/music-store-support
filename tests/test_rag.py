"""Help-center RAG: chunking, BM25, hybrid fusion, the ChromaDB index, the search tool and the help agent.

A fake concept embedder stands in for the real model (see tests/fakes.py), so nothing is downloaded.
"""
import json

import pytest
from langchain_core.messages import ToolMessage

from src.agents.prompts import GROUNDING_RULES, help_agent_prompt, supervisor_prompt
from src.agents.tools import HELP_TOOLS, INVOICE_TOOLS, MUSIC_TOOLS
from src.config import get_settings
from src.rag import KnowledgeBase, set_knowledge_base
from src.rag.chunking import DOCS_DIR, MAX_CHUNK_CHARS, chunk_markdown, corpus_hash, load_chunks
from src.rag.keyword import BM25, tokenize
from src.rag.store import RRF_K
from src.tools.help_center import search_help_center
from tests.fakes import call, fake_embedder, say, scripted
from tests.test_agents import run, tool_results, transfers

ARTICLE = """# Refunds and returns

## Refund eligibility
You can ask for a refund within 14 days.

## How refunds are paid
Refunds go back to the original payment method.
"""


def write_docs(folder, **files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / f"{name}.md").write_text(text, encoding="utf-8")
    return folder


# --- chunking ---
def test_one_chunk_per_section_with_article_and_heading():
    chunks = chunk_markdown(ARTICLE, "refunds.md")
    assert [(c.id, c.article, c.section) for c in chunks] == [
        ("refunds#0", "Refunds and returns", "Refund eligibility"),
        ("refunds#1", "Refunds and returns", "How refunds are paid"),
    ]
    assert chunks[0].text == "You can ask for a refund within 14 days."
    assert chunks[0].indexed_text.startswith("Refunds and returns. Refund eligibility. ")


def test_long_sections_are_split_at_paragraphs():
    paragraph = "word " * 150
    chunks = chunk_markdown(f"# T\n\n## Long\n{paragraph}\n\n{paragraph}\n\n{paragraph}\n", "t.md")
    assert len(chunks) > 1 and all(len(c.text) <= MAX_CHUNK_CHARS for c in chunks)
    assert {c.section for c in chunks} == {"Long"}


def test_the_shipped_help_articles_all_load():
    chunks = load_chunks(DOCS_DIR)
    articles = {c.article for c in chunks}
    assert len(articles) == 7 and "Refunds and returns" in articles
    assert all(c.text and c.section for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_corpus_hash_changes_when_an_article_changes():
    before = corpus_hash(chunk_markdown(ARTICLE, "r.md"))
    assert before == corpus_hash(chunk_markdown(ARTICLE, "r.md"))
    assert before != corpus_hash(chunk_markdown(ARTICLE.replace("14", "30"), "r.md"))


# --- keyword search (BM25) ---
def test_tokenize_drops_stopwords_and_stems_plurals():
    assert tokenize("Can I get my refunds?") == ["refund"]
    assert tokenize("formats downloaded") == ["format", "download"]


def test_bm25_ranks_the_document_with_the_rare_term_first():
    bm25 = BM25(["refund policy for purchases", "file formats like AAC and MPEG", "contact support by phone"])
    assert bm25.top("AAC files", 3)[0][0] == 1
    assert bm25.top("refund", 3) == [(0, pytest.approx(bm25.scores("refund")[0]))]


def test_bm25_returns_nothing_for_stopwords_or_unknown_words():
    bm25 = BM25(["refund policy", "file formats"])
    assert bm25.top("what is the", 5) == [] and bm25.top("football", 5) == []


# --- hybrid search ---
def test_keyword_only_match_is_found(tmp_path):
    # "FLAC" means nothing to the embedder, but the keyword index has it.
    docs = write_docs(tmp_path, formats="# Formats\n\n## Lossless\nWe do not sell FLAC files.\n",
                      other="# Gifts\n\n## Cards\nGift card balances never expire.\n")
    kb = KnowledgeBase(embedder=fake_embedder(), docs_dir=docs)
    hits = kb.search("FLAC")
    assert hits[0].chunk.section == "Lossless" and hits[0].matched_by == ("keyword",)


def test_vector_only_match_is_found(tmp_path):
    # "money back" shares no word with the article, but means refund.
    docs = write_docs(tmp_path, refunds="# Refunds\n\n## Eligibility\nA refund is possible within 14 days.\n",
                      other="# Gifts\n\n## Cards\nGift card balances never expire.\n")
    kb = KnowledgeBase(embedder=fake_embedder(), docs_dir=docs)
    hits = kb.search("Can I have my money back?")
    assert hits[0].chunk.article == "Refunds" and hits[0].matched_by == ("vector",)
    assert hits[0].keyword_score is None and hits[0].vector_distance is not None


def test_a_passage_found_both_ways_ranks_first(tmp_path):
    docs = write_docs(tmp_path, refunds=ARTICLE, gifts="# Gifts\n\n## Cards\nGift card balances never expire.\n")
    kb = KnowledgeBase(embedder=fake_embedder(), docs_dir=docs)
    top = kb.search("refund within 14 days", k=3)[0]
    assert top.matched_by == ("keyword", "vector") and top.chunk.section == "Refund eligibility"
    assert top.score == pytest.approx(2 / (RRF_K + 1), abs=1e-4)


def test_unrelated_questions_find_nothing():
    kb = KnowledgeBase(embedder=fake_embedder())
    assert kb.search("Who won the football game?") == []


def test_weights_can_turn_one_search_off(tmp_path):
    docs = write_docs(tmp_path, refunds="# Refunds\n\n## Eligibility\nA refund is possible within 14 days.\n")
    keyword_only = KnowledgeBase(embedder=fake_embedder(), docs_dir=docs, vector_weight=0.0)
    assert keyword_only.search("money back")[0].score == 0.0  # found by vectors, but weighted out


def test_empty_query_is_rejected():
    with pytest.raises(ValueError):
        KnowledgeBase(embedder=fake_embedder()).search("   ")


@pytest.mark.parametrize("question, article", [
    ("Can I get a refund?", "Refunds and returns"),
    ("Do you sell AAC or MPEG files?", "File formats and audio quality"),
    ("How many times can I download a track?", "Downloads and devices"),
    ("Which payment methods do you accept?", "Payment and pricing"),
    ("How do I delete my data?", "Account and privacy"),
    ("What are your support hours?", "Contacting customer support"),
    ("Do gift cards expire?", "Gift cards and promotions"),
])
def test_each_article_answers_its_own_question(help_center_kb, question, article):
    assert help_center_kb.search(question)[0].chunk.article == article


# --- the ChromaDB index on disk ---
def test_index_is_reused_and_only_rebuilt_when_needed(tmp_path):
    docs = write_docs(tmp_path / "docs", refunds=ARTICLE)
    store, calls = tmp_path / "chroma", []

    first = KnowledgeBase(embedder=fake_embedder(calls), persist_dir=store, docs_dir=docs)
    assert first.rebuilt and len(calls) == 1
    second = KnowledgeBase(embedder=fake_embedder(calls), persist_dir=store, docs_dir=docs)
    assert not second.rebuilt and len(calls) == 1  # loaded from disk, nothing re-embedded
    assert second.search("refund")[0].chunk.id == "refunds#0"

    (docs / "refunds.md").write_text(ARTICLE.replace("14 days", "30 days"), encoding="utf-8")
    third = KnowledgeBase(embedder=fake_embedder(calls), persist_dir=store, docs_dir=docs)
    assert third.rebuilt and "30 days" in third.search("refund")[0].chunk.text


def test_changing_the_embedding_model_rebuilds_the_index(tmp_path):
    from src.rag.embeddings import Embedder

    docs = write_docs(tmp_path / "docs", refunds=ARTICLE)
    KnowledgeBase(embedder=fake_embedder(), persist_dir=tmp_path / "chroma", docs_dir=docs)
    other = Embedder("fake:other", fake_embedder().embed)
    assert KnowledgeBase(embedder=other, persist_dir=tmp_path / "chroma", docs_dir=docs).rebuilt


# --- the tool ---
def test_tool_returns_passages_in_the_standard_envelope(parse):
    body = parse(search_help_center("Can I get a refund?"))
    assert body["status"] == "ok" and 1 <= body["returned_count"] <= get_settings().rag_top_k
    first = body["results"][0]
    assert first["article"] == "Refunds and returns" and first["source"] == "refunds-and-returns.md"
    assert set(first["matched_by"]) <= {"keyword", "vector"} and first["text"]
    assert body["summary"]["method"].startswith("hybrid") and body["summary"]["embedding_model"] == "fake:concepts"


def test_tool_says_not_found_for_unrelated_questions(parse):
    body = parse(search_help_center("Who won the football game?"))
    assert body["status"] == "not_found" and body["results"] == []


def test_tool_rejects_an_empty_query(parse):
    assert parse(search_help_center("  "))["status"] == "invalid_input"


def test_tool_reports_an_error_when_the_index_is_broken(parse):
    class Broken:
        def search(self, *a, **k):
            raise RuntimeError("index corrupted")

    set_knowledge_base(Broken())
    body = parse(search_help_center("refund"))
    assert body["status"] == "error" and "try again" in body["message"]


# --- agent and routing ---
def test_help_prompt_is_grounded_and_cites_sources():
    prompt = help_agent_prompt()
    assert GROUNDING_RULES in prompt and "search_help_center" in prompt and "Source:" in prompt
    assert "help_agent" in supervisor_prompt() and "transfer_to_help_agent" in supervisor_prompt()


def test_tool_names_stay_unique():
    names = [t.name for t in MUSIC_TOOLS + INVOICE_TOOLS + HELP_TOOLS]
    assert len(names) == len(set(names)) == 11


def test_policy_question_routes_to_help_agent_which_searches_the_articles():
    messages = run(
        scripted(call("transfer_to_help_agent", reason="refund policy question"),
                 say("You can ask for a refund within 14 days. (Source: Refunds and returns)")),
        scripted(),
        scripted(),
        "Can I get a refund on a song I bought?",
        help=scripted(call("search_help_center", query="Can I get a refund on a song I bought?"),
                      say("Refunds are possible within 14 days. (Source: Refunds and returns)")),
    )
    assert transfers(messages) == ["transfer_to_help_agent"]
    result = tool_results(messages, "search_help_center")[0]
    assert result["status"] == "ok" and result["results"][0]["article"] == "Refunds and returns"
    assert any("14 days" in r["text"] for r in result["results"])
    assert "Source: Refunds and returns" in messages[-1].content


def test_help_tool_cannot_see_the_customer_id():
    schema = HELP_TOOLS[0].tool_call_schema.model_json_schema()
    assert set(schema["properties"]) == {"query"}
