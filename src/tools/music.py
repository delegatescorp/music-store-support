"""Music catalog tools. Each returns the JSON envelope from src.tools.envelope."""
from __future__ import annotations

from typing import Any

from src.db.utils import run_query, validate_positive_int
from src.tools.envelope import DEFAULT_LIMIT, clamp_limit, envelope, tool_guard
from src.tools.fuzzy import match_names

TRACKS_PER_ARTIST_IN_GENRE = 2

_ALL_ARTISTS = "SELECT ArtistId AS id, Name AS name FROM Artist"
_ALL_GENRES = "SELECT GenreId AS id, Name AS name FROM Genre"
_ALL_TRACK_TITLES = "SELECT TrackId AS id, Name AS name FROM Track"
_ARTIST_NAMES = "SELECT Name AS name FROM Artist WHERE ArtistId IN :ids ORDER BY Name"
_GENRE_NAMES = "SELECT Name AS name FROM Genre WHERE GenreId IN :ids ORDER BY Name"

_ALBUM_COUNT = "SELECT COUNT(*) AS n FROM Album WHERE ArtistId IN :ids"
_ALBUMS = """
    SELECT al.AlbumId AS album_id, al.Title AS album_title, ar.Name AS artist_name
    FROM Album al JOIN Artist ar ON ar.ArtistId = al.ArtistId
    WHERE al.ArtistId IN :ids
    ORDER BY ar.Name, al.Title, al.AlbumId
    LIMIT :limit
"""

_TRACK_COLUMNS = """
    t.TrackId AS track_id, t.Name AS track_name, al.Title AS album_title,
    ar.Name AS artist_name, g.Name AS genre, t.UnitPrice AS unit_price
"""
_ARTIST_TRACK_COUNT = """
    SELECT COUNT(*) AS n FROM Track t JOIN Album al ON al.AlbumId = t.AlbumId
    WHERE al.ArtistId IN :ids
"""
_ARTIST_TRACKS = """
    SELECT """ + _TRACK_COLUMNS + """
    FROM Track t
    JOIN Album al ON al.AlbumId = t.AlbumId
    JOIN Artist ar ON ar.ArtistId = al.ArtistId
    LEFT JOIN Genre g ON g.GenreId = t.GenreId
    WHERE al.ArtistId IN :ids
    ORDER BY ar.Name, al.Title, t.TrackId
    LIMIT :limit
"""

_GENRE_STATS = """
    SELECT COUNT(*) AS tracks, COUNT(DISTINCT al.ArtistId) AS artists, COUNT(DISTINCT al.AlbumId) AS albums
    FROM Track t JOIN Album al ON al.AlbumId = t.AlbumId
    WHERE t.GenreId IN :ids
"""
# Up to N tracks per artist, artists taken in turn: first track of every artist, then the second...
_GENRE_SAMPLE = """
    WITH ranked AS (
        SELECT t.TrackId, t.Name, al.Title AS AlbumTitle, ar.Name AS ArtistName, g.Name AS GenreName,
               t.UnitPrice,
               ROW_NUMBER() OVER (PARTITION BY ar.ArtistId ORDER BY t.TrackId) AS rn
        FROM Track t
        JOIN Album al ON al.AlbumId = t.AlbumId
        JOIN Artist ar ON ar.ArtistId = al.ArtistId
        JOIN Genre g ON g.GenreId = t.GenreId
        WHERE t.GenreId IN :ids
    )
    SELECT TrackId AS track_id, Name AS track_name, AlbumTitle AS album_title,
           ArtistName AS artist_name, GenreName AS genre, UnitPrice AS unit_price
    FROM ranked
    WHERE rn <= :per_artist
    ORDER BY rn, ArtistName, TrackId
    LIMIT :limit
"""

_TITLE_MATCHES = """
    SELECT """ + _TRACK_COLUMNS + """
    FROM Track t
    LEFT JOIN Album al ON al.AlbumId = t.AlbumId
    LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId
    LEFT JOIN Genre g ON g.GenreId = t.GenreId
    WHERE t.TrackId IN :ids
    ORDER BY t.Name, ar.Name, t.TrackId
    LIMIT :limit
"""

_TRACK_DETAILS = """
    SELECT t.TrackId AS track_id, t.Name AS track_name, al.Title AS album_title,
           ar.Name AS artist_name, g.Name AS genre, m.Name AS media_type,
           t.Composer AS composer, t.Milliseconds AS milliseconds, t.Bytes AS bytes,
           t.UnitPrice AS unit_price
    FROM Track t
    LEFT JOIN Album al ON al.AlbumId = t.AlbumId
    LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId
    LEFT JOIN Genre g ON g.GenreId = t.GenreId
    LEFT JOIN MediaType m ON m.MediaTypeId = t.MediaTypeId
    WHERE t.TrackId = :track_id
"""


def _candidates(sql: str) -> list[tuple[int, str]]:
    return [(row["id"], row["name"]) for row in run_query(sql)]


def _names(sql: str, ids: list[int]) -> list[str]:
    return [row["name"] for row in run_query(sql, {"ids": ids}, expanding=("ids",))]


def _match_artists(artist: str) -> tuple[list[int], str, list[str]]:
    ids, match_type = match_names(artist, _candidates(_ALL_ARTISTS))
    return ids, match_type, (_names(_ARTIST_NAMES, ids) if ids else [])


def _format_duration(milliseconds: int | None) -> str | None:
    if milliseconds is None:
        return None
    seconds = int(milliseconds) // 1000
    return f"{seconds // 60}:{seconds % 60:02d}"


@tool_guard
def get_albums_by_artist(artist: str, limit: int = DEFAULT_LIMIT) -> str:
    """Albums by an artist. Matching forgives case, punctuation and small typos."""
    limit = clamp_limit(limit)
    ids, match_type, matched = _match_artists(artist)
    if not ids:
        return envelope("not_found", message=f"No artist matching '{artist}' was found in the catalog.")
    total = run_query(_ALBUM_COUNT, {"ids": ids}, expanding=("ids",))[0]["n"]
    rows = run_query(_ALBUMS, {"ids": ids, "limit": limit}, expanding=("ids",))
    summary = {"match_type": match_type, "matched_artists": matched}
    if not rows:
        return envelope("not_found", message=f"The catalog has no albums by {', '.join(matched)}.", summary=summary)
    return envelope("ok", rows, total_count=total, summary=summary,
                    message=f"Found {total} album(s) by {', '.join(matched)}.")


@tool_guard
def get_tracks_by_artist(artist: str, limit: int = DEFAULT_LIMIT) -> str:
    """Tracks by an artist: the total number plus a sample of up to `limit` tracks."""
    limit = clamp_limit(limit)
    ids, match_type, matched = _match_artists(artist)
    if not ids:
        return envelope("not_found", message=f"No artist matching '{artist}' was found in the catalog.")
    total = run_query(_ARTIST_TRACK_COUNT, {"ids": ids}, expanding=("ids",))[0]["n"]
    rows = run_query(_ARTIST_TRACKS, {"ids": ids, "limit": limit}, expanding=("ids",))
    summary = {"match_type": match_type, "matched_artists": matched}
    if not rows:
        return envelope("not_found", message=f"The catalog has no tracks by {', '.join(matched)}.", summary=summary)
    return envelope("ok", rows, total_count=total, summary=summary,
                    message=f"Found {total} track(s) by {', '.join(matched)}; showing {len(rows)}.")


@tool_guard
def get_songs_by_genre(genre: str, limit: int = DEFAULT_LIMIT) -> str:
    """A sample of tracks in a genre, spread across artists (at most 2 per artist). Always the same order."""
    limit = clamp_limit(limit)
    ids, match_type = match_names(genre, _candidates(_ALL_GENRES))
    if not ids:
        return envelope("not_found", message=f"No genre matching '{genre}' was found.")
    matched = _names(_GENRE_NAMES, ids)
    stats = run_query(_GENRE_STATS, {"ids": ids}, expanding=("ids",))[0]
    rows = run_query(
        _GENRE_SAMPLE,
        {"ids": ids, "per_artist": TRACKS_PER_ARTIST_IN_GENRE, "limit": limit},
        expanding=("ids",),
    )
    summary = {
        "match_type": match_type,
        "matched_genres": matched,
        "artist_count": stats["artists"],
        "album_count": stats["albums"],
        "sample_artist_count": len({r["artist_name"] for r in rows}),
    }
    if not rows:
        return envelope("not_found", message=f"The catalog has no tracks in {', '.join(matched)}.", summary=summary)
    return envelope(
        "ok", rows, total_count=stats["tracks"], summary=summary,
        message=(f"{', '.join(matched)} has {stats['tracks']} track(s) from {stats['artists']} artist(s) "
                 f"on {stats['albums']} album(s); showing a sample of {len(rows)}."),
    )


@tool_guard
def search_songs_by_title(title: str, limit: int = DEFAULT_LIMIT) -> str:
    """Find songs by title. Matching forgives case, punctuation and small typos."""
    limit = clamp_limit(limit)
    ids, match_type = match_names(title, _candidates(_ALL_TRACK_TITLES))
    if not ids:
        return envelope("not_found", message=f"No song titled like '{title}' was found.")
    rows = run_query(_TITLE_MATCHES, {"ids": ids, "limit": limit}, expanding=("ids",))
    return envelope("ok", rows, total_count=len(ids), summary={"match_type": match_type},
                    message=f"Found {len(ids)} song(s) matching '{title}'.")


@tool_guard
def get_track_details(track_id: Any) -> str:
    """Full details of one track by its numeric ID."""
    tid = validate_positive_int(track_id, "track_id")
    rows = run_query(_TRACK_DETAILS, {"track_id": tid})
    if not rows:
        return envelope("not_found", message=f"No track with ID {tid} exists.")
    row: dict[str, Any] = rows[0]
    row["duration"] = _format_duration(row["milliseconds"])
    return envelope("ok", [row], message=f"Details for track {tid}.")
