import pytest

from src.db.customers import guess_identifier_kind, lookup_customer


@pytest.mark.parametrize(
    "identifier",
    ["5", "FRANTISEKW@JETBRAINS.COM", "frantisekw@jetbrains.com", "+420 2 4172 5555", "420-2-4172-5555"],
)
def test_lookup_finds_customer_5_by_id_email_or_phone(identifier):
    customer = lookup_customer(identifier)
    assert customer is not None and customer["customer_id"] == 5


@pytest.mark.parametrize(
    "identifier",
    ["99999", "nobody@example.com", "+1 (000) 000-0000", "hello", "", "frantisekw@jetbrains.com' OR 1=1 --"],
)
def test_lookup_returns_none_when_not_found(identifier):
    assert lookup_customer(identifier) is None


@pytest.mark.parametrize(
    "identifier, kind",
    [("5", "id"), ("a@b.com", "email"), ("+1 (780) 434-4554", "phone"), ("hi there", "unknown")],
)
def test_guess_identifier_kind(identifier, kind):
    assert guess_identifier_kind(identifier) == kind
