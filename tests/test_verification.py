"""Identity verification helpers. No LLM calls."""
import pytest

from src.graph.verification import (
    IdentifierExtraction,
    appears_in,
    extract_identifier,
    find_customer,
    regex_identifier_extractor,
)


def fixed(identifier, kind):
    return lambda _text: IdentifierExtraction(identifier=identifier, kind=kind)


@pytest.mark.parametrize(
    ("identifier", "kind"),
    [("5", "id"), ("frantisekw@jetbrains.com", "email"), ("FrantisekW@JetBrains.com", "email"),
     ("+420 2 4172 5555", "phone"), ("420241725555", "phone")],
)
def test_customer_5_found_by_id_email_or_phone(identifier, kind):
    assert find_customer(IdentifierExtraction(identifier=identifier, kind=kind))["customer_id"] == 5


def test_unknown_id_is_not_found():
    assert find_customer(IdentifierExtraction(identifier="99999", kind="id")) is None


def test_wrong_kind_from_model_is_corrected_by_format():
    assert find_customer(IdentifierExtraction(identifier="frantisekw@jetbrains.com", kind="id"))["customer_id"] == 5


def test_identifier_not_in_message_is_rejected():
    # A model that invents an ID must not verify anyone.
    assert extract_identifier("I'd like to see my invoices", fixed("5", "id")).identifier is None


def test_identifier_in_message_is_accepted():
    found = extract_identifier("My customer ID is 5", fixed("5", "id"))
    assert (found.identifier, found.kind) == ("5", "id")


def test_phone_written_differently_still_counts_as_present():
    assert appears_in("+420 2 4172 5555", "call me on 420-2-4172-5555")


def test_extractor_failure_falls_back_to_regex():
    def broken(_text):
        raise TimeoutError("model unavailable")

    found = extract_identifier("my customer id is 5", broken)
    assert (found.identifier, found.kind) == ("5", "id")


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("My customer ID is 5", ("5", "id")),
        ("5", ("5", "id")),
        ("email: FrantisekW@JetBrains.com", ("FrantisekW@JetBrains.com", "email")),
        ("my phone is +420 2 4172 5555", ("+420 2 4172 5555", "phone")),
        ("show me 3 rock songs", (None, "none")),
        ("Hi, I'd like to see my invoices", (None, "none")),
    ],
)
def test_regex_fallback(text, expected):
    found = regex_identifier_extractor(text)
    assert (found.identifier, found.kind) == expected
