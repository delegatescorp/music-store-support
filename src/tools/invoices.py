"""Invoice tools. customer_id always comes from verified state, never from the user's text."""
from __future__ import annotations

from typing import Any

from src.db.utils import run_query, validate_positive_int
from src.tools.envelope import clamp_limit, envelope, tool_guard

INVOICE_LIMIT = 50

_CUSTOMER_EXISTS = "SELECT 1 AS ok FROM Customer WHERE CustomerId = :cid"
_INVOICE_COUNT = "SELECT COUNT(*) AS n FROM Invoice WHERE CustomerId = :cid"
_INVOICES = """
    SELECT InvoiceId AS invoice_id, InvoiceDate AS invoice_date, Total AS total,
           BillingCity AS billing_city, BillingCountry AS billing_country
    FROM Invoice
    WHERE CustomerId = :cid
    ORDER BY InvoiceDate DESC, InvoiceId DESC
    LIMIT :limit
"""
_PURCHASE_COUNT = """
    SELECT COUNT(*) AS n FROM InvoiceLine il JOIN Invoice i ON i.InvoiceId = il.InvoiceId
    WHERE i.CustomerId = :cid
"""
_PURCHASES = """
    SELECT t.TrackId AS track_id, t.Name AS track_name, ar.Name AS artist_name,
           al.Title AS album_title, il.UnitPrice AS unit_price, il.Quantity AS quantity,
           i.InvoiceId AS invoice_id, i.InvoiceDate AS invoice_date
    FROM InvoiceLine il
    JOIN Invoice i ON i.InvoiceId = il.InvoiceId
    JOIN Track t ON t.TrackId = il.TrackId
    LEFT JOIN Album al ON al.AlbumId = t.AlbumId
    LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId
    WHERE i.CustomerId = :cid
    ORDER BY il.UnitPrice DESC, t.Name ASC, t.TrackId ASC, il.InvoiceLineId ASC
    LIMIT :limit
"""
_TOTAL_SPENT = """
    SELECT COUNT(*) AS invoice_count, ROUND(COALESCE(SUM(Total), 0), 2) AS total_spent,
           MIN(InvoiceDate) AS first_invoice_date, MAX(InvoiceDate) AS last_invoice_date
    FROM Invoice WHERE CustomerId = :cid
"""
_OWNED_INVOICE = """
    SELECT InvoiceId AS invoice_id, InvoiceDate AS invoice_date, Total AS total
    FROM Invoice WHERE InvoiceId = :iid AND CustomerId = :cid
"""
_SUPPORT_REP = """
    SELECT i.InvoiceId AS invoice_id, e.EmployeeId AS employee_id,
           e.FirstName AS first_name, e.LastName AS last_name, e.Title AS title,
           e.Email AS email, e.Phone AS phone
    FROM Invoice i
    JOIN Customer c ON c.CustomerId = i.CustomerId
    JOIN Employee e ON e.EmployeeId = c.SupportRepId
    WHERE i.InvoiceId = :iid AND i.CustomerId = :cid
"""
_LINE_ITEMS = """
    SELECT il.InvoiceLineId AS invoice_line_id, t.TrackId AS track_id, t.Name AS track_name,
           ar.Name AS artist_name, al.Title AS album_title,
           il.UnitPrice AS unit_price, il.Quantity AS quantity,
           ROUND(il.UnitPrice * il.Quantity, 2) AS line_total
    FROM InvoiceLine il
    JOIN Invoice i ON i.InvoiceId = il.InvoiceId
    JOIN Track t ON t.TrackId = il.TrackId
    LEFT JOIN Album al ON al.AlbumId = t.AlbumId
    LEFT JOIN Artist ar ON ar.ArtistId = al.ArtistId
    WHERE il.InvoiceId = :iid AND i.CustomerId = :cid
    ORDER BY il.InvoiceLineId
"""


def _customer_exists(cid: int) -> bool:
    return bool(run_query(_CUSTOMER_EXISTS, {"cid": cid}))


def _not_owned(iid: int) -> str:
    # Same answer whether the invoice is missing or belongs to someone else: no information leaks.
    return envelope("not_found", message=f"Invoice {iid} was not found on your account.")


@tool_guard
def get_invoices_by_customer(customer_id: Any, limit: int = INVOICE_LIMIT) -> str:
    """All invoices for the verified customer, most recent first."""
    cid = validate_positive_int(customer_id, "customer_id")
    limit = clamp_limit(limit)
    if not _customer_exists(cid):
        return envelope("not_found", message=f"No customer with ID {cid} exists.")
    total = run_query(_INVOICE_COUNT, {"cid": cid})[0]["n"]
    rows = run_query(_INVOICES, {"cid": cid, "limit": limit})
    if not rows:
        return envelope("not_found", message="You have no invoices yet.")
    return envelope("ok", rows, total_count=total, message=f"Found {total} invoice(s), most recent first.")


@tool_guard
def get_purchased_tracks_by_price(customer_id: Any, limit: int = INVOICE_LIMIT) -> str:
    """Every track the verified customer bought, across all invoices, highest price first."""
    cid = validate_positive_int(customer_id, "customer_id")
    limit = clamp_limit(limit)
    if not _customer_exists(cid):
        return envelope("not_found", message=f"No customer with ID {cid} exists.")
    total = run_query(_PURCHASE_COUNT, {"cid": cid})[0]["n"]
    rows = run_query(_PURCHASES, {"cid": cid, "limit": limit})
    if not rows:
        return envelope("not_found", message="You have not purchased any tracks yet.")
    return envelope("ok", rows, total_count=total,
                    message=f"Found {total} purchased track(s), sorted by price, highest first.")


@tool_guard
def get_total_spent(customer_id: Any) -> str:
    """Total amount the verified customer has spent, summed by the database."""
    cid = validate_positive_int(customer_id, "customer_id")
    if not _customer_exists(cid):
        return envelope("not_found", message=f"No customer with ID {cid} exists.")
    row = run_query(_TOTAL_SPENT, {"cid": cid})[0]
    if row["invoice_count"] == 0:
        return envelope("not_found", message="You have no invoices yet, so nothing has been spent.")
    return envelope("ok", [row], message=(
        f"Total spent: {row['total_spent']:.2f} across {row['invoice_count']} invoice(s)."))


@tool_guard
def get_support_rep_for_invoice(invoice_id: Any, customer_id: Any) -> str:
    """The support representative for one of the verified customer's invoices."""
    iid = validate_positive_int(invoice_id, "invoice_id")
    cid = validate_positive_int(customer_id, "customer_id")
    rows = run_query(_SUPPORT_REP, {"iid": iid, "cid": cid})
    if not rows:
        return _not_owned(iid)
    rep = rows[0]
    return envelope("ok", rows, message=(
        f"The support representative for invoice {iid} is {rep['first_name']} {rep['last_name']} ({rep['title']})."))


@tool_guard
def get_invoice_line_items(invoice_id: Any, customer_id: Any) -> str:
    """The tracks bought on one of the verified customer's invoices."""
    iid = validate_positive_int(invoice_id, "invoice_id")
    cid = validate_positive_int(customer_id, "customer_id")
    invoice = run_query(_OWNED_INVOICE, {"iid": iid, "cid": cid})
    if not invoice:
        return _not_owned(iid)
    rows = run_query(_LINE_ITEMS, {"iid": iid, "cid": cid})
    head = invoice[0]
    summary = {"invoice_id": iid, "invoice_date": head["invoice_date"], "invoice_total": head["total"]}
    if not rows:
        return envelope("not_found", message=f"Invoice {iid} has no line items.", summary=summary)
    return envelope("ok", rows, summary=summary, message=(
        f"Invoice {iid} dated {head['invoice_date']} has {len(rows)} line item(s), total {head['total']:.2f}."))
