"""Customer lookups used by identity verification."""
from __future__ import annotations

import re
from typing import Any

from src.db.utils import normalize_phone, run_query, validate_positive_int
from src.observability.tracing import traced

_BY_ID = """
    SELECT CustomerId AS customer_id, FirstName AS first_name, LastName AS last_name
    FROM Customer WHERE CustomerId = :cid
"""
_BY_EMAIL = """
    SELECT CustomerId AS customer_id, FirstName AS first_name, LastName AS last_name
    FROM Customer WHERE LOWER(Email) = LOWER(:email)
"""
_WITH_PHONE = """
    SELECT CustomerId AS customer_id, FirstName AS first_name, LastName AS last_name, Phone AS phone
    FROM Customer WHERE Phone IS NOT NULL
"""


def find_customer_by_id(customer_id: Any) -> dict[str, Any] | None:
    try:
        cid = validate_positive_int(customer_id, "customer_id")
    except ValueError:
        return None
    rows = run_query(_BY_ID, {"cid": cid})
    return rows[0] if rows else None


def find_customer_by_email(email: str) -> dict[str, Any] | None:
    email = (email or "").strip()
    if not email:
        return None
    rows = run_query(_BY_EMAIL, {"email": email})
    return rows[0] if len(rows) == 1 else None


def find_customer_by_phone(phone: str) -> dict[str, Any] | None:
    """Exact match on digits only. More than one match counts as not found."""
    digits = normalize_phone(phone)
    if len(digits) < 7:
        return None
    rows = run_query(_WITH_PHONE)
    matches = [r for r in rows if normalize_phone(r.pop("phone")) == digits]
    return matches[0] if len(matches) == 1 else None


def guess_identifier_kind(identifier: str) -> str:
    """'email', 'id', 'phone' or 'unknown', judged from the text alone."""
    value = (identifier or "").strip()
    if "@" in value:
        return "email"
    if value.isdigit() and len(value) <= 6:
        return "id"
    if len(re.sub(r"\D", "", value)) >= 7:
        return "phone"
    return "unknown"


@traced("db.lookup_customer", "tool")
def lookup_customer(identifier: str, kind: str | None = None) -> dict[str, Any] | None:
    """Find a customer by ID, email or phone. Returns None when not found or ambiguous."""
    kind = kind or guess_identifier_kind(identifier)
    if kind == "id":
        return find_customer_by_id(identifier)
    if kind == "email":
        return find_customer_by_email(identifier)
    if kind == "phone":
        return find_customer_by_phone(identifier)
    return None
