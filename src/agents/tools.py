"""LangChain tool wrappers around the Phase 2 functions.

Music tools take their arguments from the model. Invoice tools take customer_id
from graph state (InjectedState), so the model can neither see nor change it.
"""
from __future__ import annotations

from typing import Annotated

from langchain_core.tools import tool
from langgraph.prebuilt import InjectedState

from src.tools import help_center, invoices, music
from src.tools.envelope import envelope

CustomerId = Annotated[int | None, InjectedState("customer_id")]

_NOT_VERIFIED = envelope(
    "invalid_input",
    message="The customer is not verified yet, so account information is not available.",
)


# --- Music catalog ---
@tool
def get_albums_by_artist(artist: str, limit: int = 20) -> str:
    """List albums by an artist. Tolerates typos and punctuation (e.g. 'acdc' finds AC/DC)."""
    return music.get_albums_by_artist(artist, limit)


@tool
def get_tracks_by_artist(artist: str, limit: int = 20) -> str:
    """Tracks by an artist: total_count of all their tracks plus a sample of up to `limit`."""
    return music.get_tracks_by_artist(artist, limit)


@tool
def get_songs_by_genre(genre: str, limit: int = 20) -> str:
    """A sample of tracks in a genre spread across many artists, with album names, plus the
    genre's total track, artist and album counts. Use it for 'what <genre> albums/songs do you have'."""
    return music.get_songs_by_genre(genre, limit)


@tool
def search_songs_by_title(title: str, limit: int = 20) -> str:
    """Find songs by (part of) their title. Tolerates typos."""
    return music.search_songs_by_title(title, limit)


@tool
def get_track_details(track_id: int) -> str:
    """Full details of one track by its numeric track ID: album, artist, genre, composer,
    duration, file size, media type and price."""
    return music.get_track_details(track_id)


# --- Invoices (customer_id injected from verified state) ---
@tool
def get_invoices_by_customer(customer_id: CustomerId) -> str:
    """All of the verified customer's invoices, most recent first, with date and total."""
    return _NOT_VERIFIED if customer_id is None else invoices.get_invoices_by_customer(customer_id)


@tool
def get_purchased_tracks_by_price(customer_id: CustomerId) -> str:
    """Every track the verified customer has purchased, across all invoices, highest price first."""
    return _NOT_VERIFIED if customer_id is None else invoices.get_purchased_tracks_by_price(customer_id)


@tool
def get_total_spent(customer_id: CustomerId) -> str:
    """The verified customer's total spend and invoice count, summed by the database."""
    return _NOT_VERIFIED if customer_id is None else invoices.get_total_spent(customer_id)


@tool
def get_support_rep_for_invoice(invoice_id: int, customer_id: CustomerId) -> str:
    """The support representative for one of the verified customer's invoices."""
    if customer_id is None:
        return _NOT_VERIFIED
    return invoices.get_support_rep_for_invoice(invoice_id, customer_id)


@tool
def get_invoice_line_items(invoice_id: int, customer_id: CustomerId) -> str:
    """The tracks purchased on one of the verified customer's invoices, with prices."""
    if customer_id is None:
        return _NOT_VERIFIED
    return invoices.get_invoice_line_items(invoice_id, customer_id)


# --- Help center (store policies, retrieved from the help articles) ---
@tool
def search_help_center(query: str) -> str:
    """Search the store's help articles: refunds and returns, file formats and quality, downloads and
    devices, payment and prices, account and privacy, contacting support, gift cards. Pass the customer's
    question in their own words. Returns the most relevant passages with their article and section."""
    return help_center.search_help_center(query)


MUSIC_TOOLS = [
    get_albums_by_artist,
    get_tracks_by_artist,
    get_songs_by_genre,
    search_songs_by_title,
    get_track_details,
]
INVOICE_TOOLS = [
    get_invoices_by_customer,
    get_purchased_tracks_by_price,
    get_total_spent,
    get_support_rep_for_invoice,
    get_invoice_line_items,
]
HELP_TOOLS = [search_help_center]
