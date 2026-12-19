import pytest

from src.tools import MUSIC_FUNCTIONS
from src.tools.music import (
    get_albums_by_artist,
    get_songs_by_genre,
    get_track_details,
    get_tracks_by_artist,
    search_songs_by_title,
)

ENVELOPE_KEYS = {"status", "total_count", "returned_count", "truncated", "results", "message"}


# --- get_albums_by_artist ---
def test_albums_exact_artist(parse):
    out = parse(get_albums_by_artist("AC/DC"))
    assert out["status"] == "ok"
    assert {r["album_title"] for r in out["results"]} == {
        "For Those About To Rock We Salute You", "Let There Be Rock"}


@pytest.mark.parametrize("query", ["acdc", "ac-dc", "Metalica"])
def test_albums_fuzzy_artist(parse, query):
    out = parse(get_albums_by_artist(query))
    assert out["status"] == "ok" and out["total_count"] > 0


def test_albums_typo_picks_closest_artist_only(parse):
    out = parse(get_albums_by_artist("Led Zepelin"))
    assert out["summary"]["matched_artists"] == ["Led Zeppelin"]


def test_albums_unknown_artist(parse):
    assert parse(get_albums_by_artist("Zzyzx Qwerty"))["status"] == "not_found"


def test_albums_query_too_short(parse):
    assert parse(get_albums_by_artist("a"))["status"] == "invalid_input"


# --- get_tracks_by_artist ---
def test_tracks_by_artist_total_and_sample(parse):
    out = parse(get_tracks_by_artist("Iron Maiden", limit=5))
    assert out["status"] == "ok"
    assert out["returned_count"] == 5 and out["total_count"] > 5 and out["truncated"] is True


def test_tracks_by_artist_limit_is_capped(parse):
    assert parse(get_tracks_by_artist("Iron Maiden", limit=10_000))["returned_count"] == 50


def test_tracks_by_artist_invalid_limit(parse):
    assert parse(get_tracks_by_artist("AC/DC", limit="lots"))["status"] == "invalid_input"


def test_tracks_by_artist_not_found(parse):
    assert parse(get_tracks_by_artist("No Such Band Xyz"))["status"] == "not_found"


# --- get_songs_by_genre ---
def test_genre_sample_spans_many_artists(parse):
    out = parse(get_songs_by_genre("Rock", limit=20))
    artists = [r["artist_name"] for r in out["results"]]
    assert out["status"] == "ok" and out["total_count"] == 1297
    assert len(set(artists)) == 20  # 20 tracks from 20 different artists
    assert all(r["genre"] == "Rock" for r in out["results"])


def test_genre_never_more_than_two_tracks_per_artist(parse):
    out = parse(get_songs_by_genre("Jazz", limit=50))
    artists = [r["artist_name"] for r in out["results"]]
    assert max(artists.count(a) for a in set(artists)) <= 2


def test_genre_is_deterministic():
    assert get_songs_by_genre("Rock", limit=20) == get_songs_by_genre("Rock", limit=20)
    assert get_songs_by_genre("Latin", limit=10) == get_songs_by_genre("latin", limit=10)


def test_genre_exact_beats_partial(parse):
    assert parse(get_songs_by_genre("metal"))["summary"]["matched_genres"] == ["Metal"]


def test_genre_not_found(parse):
    assert parse(get_songs_by_genre("Polka Xyz"))["status"] == "not_found"


# --- search_songs_by_title ---
def test_title_partial_match(parse):
    out = parse(search_songs_by_title("For Those About To Rock"))
    assert out["status"] == "ok"
    assert out["results"][0]["track_name"] == "For Those About To Rock (We Salute You)"


def test_title_fuzzy_match(parse):
    out = parse(search_songs_by_title("Bals to the Wal"))
    assert out["summary"]["match_type"] == "fuzzy"
    assert out["results"][0]["track_name"] == "Balls to the Wall"


def test_title_not_found(parse):
    assert parse(search_songs_by_title("qwertyuiop asdfgh"))["status"] == "not_found"


# --- get_track_details ---
def test_track_details_found(parse):
    out = parse(get_track_details(1))
    track = out["results"][0]
    assert out["status"] == "ok"
    assert track["artist_name"] == "AC/DC" and track["unit_price"] == 0.99
    assert track["duration"] == "5:43" and track["media_type"] == "MPEG audio file"


def test_track_details_accepts_numeric_string(parse):
    assert parse(get_track_details("1"))["status"] == "ok"


@pytest.mark.parametrize("bad_id", ["abc", -1, 0, "1 OR 1=1", None])
def test_track_details_invalid_id(parse, bad_id):
    assert parse(get_track_details(bad_id))["status"] == "invalid_input"


def test_track_details_not_found(parse):
    assert parse(get_track_details(999999))["status"] == "not_found"


# --- JSON contract for every music tool ---
@pytest.mark.parametrize("func, args", [
    (get_albums_by_artist, ("AC/DC",)),
    (get_tracks_by_artist, ("Queen",)),
    (get_songs_by_genre, ("Blues",)),
    (search_songs_by_title, ("Love",)),
    (get_track_details, (10,)),
    (get_albums_by_artist, ("",)),
])
def test_music_outputs_are_valid_envelopes(parse, func, args):
    out = parse(func(*args))
    assert ENVELOPE_KEYS <= out.keys()
    assert out["returned_count"] == len(out["results"])
    assert out["truncated"] == (out["total_count"] > out["returned_count"])


def test_every_music_function_is_covered():
    assert len(MUSIC_FUNCTIONS) == 5
