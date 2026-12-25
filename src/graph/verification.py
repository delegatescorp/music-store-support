"""Identity verification: find an identifier in the customer's latest message and look it up.

This is the only code that reads a customer identifier from free text. The agents never do;
they receive customer_id from state after this check succeeds.
"""
from __future__ import annotations

import logging
import re
from collections.abc import Callable
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src.db.customers import guess_identifier_kind, lookup_customer
from src.db.utils import normalize_phone

log = logging.getLogger(__name__)

Kind = Literal["id", "email", "phone", "none"]


class IdentifierExtraction(BaseModel):
    identifier: str | None = Field(
        default=None, description="The customer ID, email address or phone number exactly as written, or null."
    )
    kind: Kind = Field(default="none", description="Which kind of identifier it is, or 'none'.")


IdentifierExtractor = Callable[[str], IdentifierExtraction]

IDENTIFIER_PROMPT = """\
You check whether a message from a music store customer contains an identifier for their account.
An identifier is one of:
- id: their customer ID number ("my customer ID is 5", "ID 12", "I'm customer 31", or just "5")
- email: an email address
- phone: a phone number

Return the identifier exactly as written, and its kind. Return kind "none" and a null identifier when
the message has no identifier. Numbers that are not an account ID are NOT identifiers: quantities
("show me 3 songs"), invoice numbers ("invoice 98"), track or album IDs, years and prices.
Never guess or invent an identifier.
"""

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"\+?\d[\d\s().-]{5,}\d")
_ID = re.compile(r"\b(?:customer\s*(?:id|number|#)?|id|account\s*(?:id|number)?)\s*(?:is|:|#|=)?\s*(\d{1,6})\b", re.I)
_BARE_NUMBER = re.compile(r"^\s*#?(\d{1,6})\s*\.?\s*$")


def llm_identifier_extractor(model: BaseChatModel) -> IdentifierExtractor:
    structured = model.with_structured_output(IdentifierExtraction)

    def extract(text: str) -> IdentifierExtraction:
        result = structured.invoke([SystemMessage(IDENTIFIER_PROMPT), HumanMessage(text)])
        return result or IdentifierExtraction()

    return extract


def regex_identifier_extractor(text: str) -> IdentifierExtraction:
    """Fallback used when the model call fails. Recognises only clearly labelled identifiers."""
    if m := _EMAIL.search(text):
        return IdentifierExtraction(identifier=m.group(0), kind="email")
    if m := _ID.search(text) or _BARE_NUMBER.match(text):
        return IdentifierExtraction(identifier=m.group(1), kind="id")
    if (m := _PHONE.search(text)) and len(normalize_phone(m.group(0))) >= 7:
        return IdentifierExtraction(identifier=m.group(0), kind="phone")
    return IdentifierExtraction()


def appears_in(identifier: str, text: str) -> bool:
    """True when the identifier really occurs in the customer's message (guards against an invented value)."""
    if identifier.casefold() in text.casefold():
        return True
    digits = normalize_phone(identifier)
    return bool(digits) and digits in normalize_phone(text)


def extract_identifier(text: str, extractor: IdentifierExtractor) -> IdentifierExtraction:
    """Run the extractor (falling back to regex if it fails) and reject values not present in the text."""
    try:
        found = extractor(text)
    except Exception:  # model outage: fall back rather than block verification
        log.warning("identifier extraction failed; using regex fallback", exc_info=True)
        found = regex_identifier_extractor(text)
    if not found.identifier or found.kind == "none":
        return IdentifierExtraction()
    identifier = found.identifier.strip()
    if not appears_in(identifier, text):
        log.warning("extracted identifier not present in message; ignored")
        return IdentifierExtraction()
    return IdentifierExtraction(identifier=identifier, kind=found.kind)


def find_customer(found: IdentifierExtraction) -> dict | None:
    """Look the identifier up. If the stated kind finds nothing, try the kind its format suggests."""
    if not found.identifier:
        return None
    customer = lookup_customer(found.identifier, found.kind)
    if customer is None:
        guessed = guess_identifier_kind(found.identifier)
        if guessed not in ("unknown", found.kind):
            customer = lookup_customer(found.identifier, guessed)
    return customer


# Messages shown to the customer.
ASK_FOR_IDENTIFIER = (
    "Hi! I can help with our music catalog, store policies, and your account, invoices and purchases. "
    "Before we start, I need to verify your identity: please share your Customer ID, "
    "the email address on your account, or your phone number."
)
NOT_FOUND = (
    "I couldn't find an account matching that {kind}. Please try again with a different "
    "identifier: your Customer ID, email address, or phone number."
)
TOO_MANY_ATTEMPTS = (
    "I'm sorry, I still couldn't verify your account. For help, please contact our support team. "
    "You can try again at any time by sending your Customer ID, email address, or phone number."
)
VERIFIED = "Thank you, {first_name}. You're verified as customer {customer_id}."

KIND_LABEL = {"id": "customer ID", "email": "email address", "phone": "phone number"}


def latest_human_text(messages: list) -> str:
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return str(message.text)
    return ""
