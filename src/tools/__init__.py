"""Tool functions. Phase 3 wraps these as LangChain tools for the agents."""
from src.tools.invoices import (
    get_invoice_line_items,
    get_invoices_by_customer,
    get_purchased_tracks_by_price,
    get_support_rep_for_invoice,
    get_total_spent,
)
from src.tools.music import (
    get_albums_by_artist,
    get_songs_by_genre,
    get_track_details,
    get_tracks_by_artist,
    search_songs_by_title,
)

MUSIC_FUNCTIONS = [
    get_albums_by_artist,
    get_tracks_by_artist,
    get_songs_by_genre,
    search_songs_by_title,
    get_track_details,
]
INVOICE_FUNCTIONS = [
    get_invoices_by_customer,
    get_purchased_tracks_by_price,
    get_total_spent,
    get_support_rep_for_invoice,
    get_invoice_line_items,
]
