"""Preference merge rules and the store. No LLM calls."""
import sqlite3

from langgraph.store.memory import InMemoryStore
from langgraph.store.sqlite import SqliteStore

from src.memory import add_preferences, format_preferences, load_profile, merge_preferences
from src.memory.extractor import PREFERENCE_PROMPT


def test_merge_adds_new_preferences():
    assert merge_preferences(["jazz"], ["AC/DC"]) == ["jazz", "AC/DC"]


def test_merge_never_removes_existing_preferences():
    assert merge_preferences(["jazz", "AC/DC"], []) == ["jazz", "AC/DC"]
    assert merge_preferences(["jazz", "AC/DC"], ["blues"])[:2] == ["jazz", "AC/DC"]


def test_merge_ignores_case_and_keeps_first_spelling():
    assert merge_preferences(["Jazz"], ["jazz", "JAZZ", " jazz. "]) == ["Jazz"]


def test_merge_drops_blank_and_trims():
    assert merge_preferences([], ["  ", "", '"Miles  Davis"!']) == ["Miles Davis"]


def test_store_is_scoped_by_customer():
    store = InMemoryStore()
    add_preferences(store, 5, ["jazz"])
    add_preferences(store, 6, ["metal"])
    assert load_profile(store, 5).music_preferences == ["jazz"]
    assert load_profile(store, 6).music_preferences == ["metal"]
    assert load_profile(store, 7).music_preferences == []


def test_store_merges_across_saves():
    store = InMemoryStore()
    add_preferences(store, 5, ["jazz", "AC/DC"])
    _, added = add_preferences(store, 5, ["blues", "Jazz"])
    assert added == ["blues"]
    assert load_profile(store, 5).music_preferences == ["jazz", "AC/DC", "blues"]


def test_empty_extraction_writes_nothing():
    store = InMemoryStore()
    _, added = add_preferences(store, 5, [])
    assert added == []
    assert store.get(("memory_profile", "5"), "user_memory") is None


def test_sqlite_store_survives_a_restart(tmp_path):
    path = tmp_path / "memory.sqlite"
    first = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
    first.setup()
    add_preferences(first, 5, ["jazz", "AC/DC"])
    first.conn.close()

    second = SqliteStore(sqlite3.connect(path, check_same_thread=False, isolation_level=None))
    second.setup()
    assert load_profile(second, 5).music_preferences == ["jazz", "AC/DC"]
    second.conn.close()


def test_format_preferences_for_prompt():
    assert format_preferences(["jazz", "AC/DC"]) == "Known preferences: jazz, AC/DC"
    assert format_preferences([]) == ""


def test_extraction_prompt_excludes_questions():
    assert "Do you have jazz?" in PREFERENCE_PROMPT
    assert "Questions" in PREFERENCE_PROMPT
