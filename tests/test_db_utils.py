import pytest
import requests

from src.db.loader import ensure_sql_file
from src.db.utils import health_check, normalize_phone, run_query, validate_positive_int


def test_run_query_returns_dicts():
    rows = run_query("SELECT CustomerId, FirstName FROM Customer WHERE CustomerId = :cid", {"cid": 5})
    assert rows == [{"CustomerId": 5, "FirstName": "František"}]


def test_run_query_expanding_in_clause():
    rows = run_query(
        "SELECT ArtistId FROM Artist WHERE ArtistId IN :ids ORDER BY ArtistId",
        {"ids": [1, 2, 3]},
        expanding=("ids",),
    )
    assert [r["ArtistId"] for r in rows] == [1, 2, 3]


def test_bound_parameter_is_not_executed_as_sql():
    rows = run_query("SELECT Name FROM Artist WHERE Name = :name", {"name": "x' OR '1'='1"})
    assert rows == []


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("+1 (780) 434-4554", "17804344554"),
        ("+420 2 4172 5555", "420241725555"),
        ("+55 (12) 3923-5555", "551239235555"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_phone(raw, expected):
    assert normalize_phone(raw) == expected


def test_health_check_reports_all_tables():
    result = health_check()
    assert result["status"] == "ok"
    assert result["tables"] == {
        "Artist": 275, "Album": 347, "Track": 3503, "Genre": 25, "MediaType": 5,
        "Customer": 59, "Employee": 8, "Invoice": 412, "InvoiceLine": 2240,
    }


@pytest.mark.parametrize("value, expected", [(5, 5), ("42", 42), (" 7 ", 7), (3.0, 3)])
def test_validate_positive_int_accepts(value, expected):
    assert validate_positive_int(value) == expected


@pytest.mark.parametrize("value", [0, -1, "abc", "1; DROP TABLE Track", 2.5, True, None, 2**40, ""])
def test_validate_positive_int_rejects(value):
    with pytest.raises(ValueError):
        validate_positive_int(value)


def test_sql_file_is_cached_not_downloaded_again(tmp_path, monkeypatch):
    cached = tmp_path / "Chinook_Sqlite.sql"
    cached.write_text("SELECT 1;")

    def fail(*args, **kwargs):
        raise AssertionError("should not download when the file is cached")

    monkeypatch.setattr(requests, "get", fail)
    assert ensure_sql_file("https://example.invalid/x.sql", cached) == cached


def test_sql_file_downloaded_when_missing(tmp_path, monkeypatch):
    class FakeResponse:
        content = b"CREATE TABLE t (x INT);"

        def raise_for_status(self):
            pass

    monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())
    target = tmp_path / "sub" / "Chinook_Sqlite.sql"
    assert ensure_sql_file("https://example.invalid/x.sql", target).read_bytes() == FakeResponse.content
