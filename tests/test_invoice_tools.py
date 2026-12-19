import pytest

from src.tools.invoices import (
    get_invoice_line_items,
    get_invoices_by_customer,
    get_purchased_tracks_by_price,
    get_support_rep_for_invoice,
    get_total_spent,
)

ENVELOPE_KEYS = {"status", "total_count", "returned_count", "truncated", "results", "message"}


# --- get_invoices_by_customer ---
def test_invoices_for_customer_5(parse):
    out = parse(get_invoices_by_customer(5))
    assert out["status"] == "ok" and out["total_count"] == 7
    assert out["results"][0]["invoice_id"] == 361


def test_invoices_are_most_recent_first(parse):
    for cid in (1, 5, 13, 59):
        dates = [r["invoice_date"] for r in parse(get_invoices_by_customer(cid))["results"]]
        assert dates == sorted(dates, reverse=True)


def test_invoices_unknown_customer(parse):
    assert parse(get_invoices_by_customer(99999))["status"] == "not_found"


@pytest.mark.parametrize("bad_id", ["abc", 0, -5, "5; DROP TABLE Invoice"])
def test_invoices_invalid_customer_id(parse, bad_id):
    assert parse(get_invoices_by_customer(bad_id))["status"] == "invalid_input"


# --- get_purchased_tracks_by_price ---
def test_purchases_sorted_by_price_highest_first(parse):
    out = parse(get_purchased_tracks_by_price(5))
    prices = [r["unit_price"] for r in out["results"]]
    assert out["status"] == "ok" and out["total_count"] == 38
    assert prices == sorted(prices, reverse=True)


def test_purchases_are_deterministic():
    assert get_purchased_tracks_by_price(5) == get_purchased_tracks_by_price(5)


def test_purchases_unknown_customer(parse):
    assert parse(get_purchased_tracks_by_price(99999))["status"] == "not_found"


# --- get_total_spent ---
def test_total_spent_matches_sum_of_invoices(parse):
    total = parse(get_total_spent(5))["results"][0]
    invoices = parse(get_invoices_by_customer(5))["results"]
    assert total["total_spent"] == 40.62
    assert total["total_spent"] == round(sum(i["total"] for i in invoices), 2)
    assert total["invoice_count"] == 7


def test_total_spent_unknown_customer(parse):
    assert parse(get_total_spent(99999))["status"] == "not_found"


# --- get_support_rep_for_invoice ---
def test_support_rep_for_own_invoice(parse):
    out = parse(get_support_rep_for_invoice(361, 5))
    rep = out["results"][0]
    assert out["status"] == "ok"
    assert (rep["first_name"], rep["last_name"]) == ("Margaret", "Park")


def test_support_rep_for_someone_elses_invoice_is_hidden(parse):
    out = parse(get_support_rep_for_invoice(1, 5))  # invoice 1 belongs to customer 2
    assert out["status"] == "not_found" and out["results"] == []


def test_support_rep_missing_invoice(parse):
    assert parse(get_support_rep_for_invoice(999999, 5))["status"] == "not_found"


def test_support_rep_invalid_invoice_id(parse):
    assert parse(get_support_rep_for_invoice("abc", 5))["status"] == "invalid_input"


# --- get_invoice_line_items ---
def test_line_items_add_up_to_invoice_total(parse):
    out = parse(get_invoice_line_items(361, 5))
    assert out["status"] == "ok" and out["total_count"] == 9
    assert round(sum(r["line_total"] for r in out["results"]), 2) == out["summary"]["invoice_total"] == 8.91


def test_line_items_for_someone_elses_invoice_are_hidden(parse):
    assert parse(get_invoice_line_items(1, 5))["status"] == "not_found"


def test_line_items_invalid_invoice_id(parse):
    assert parse(get_invoice_line_items(-3, 5))["status"] == "invalid_input"


# --- JSON contract for every invoice tool ---
@pytest.mark.parametrize("func, args", [
    (get_invoices_by_customer, (5,)),
    (get_purchased_tracks_by_price, (5,)),
    (get_total_spent, (5,)),
    (get_support_rep_for_invoice, (361, 5)),
    (get_invoice_line_items, (361, 5)),
    (get_invoices_by_customer, ("bad",)),
])
def test_invoice_outputs_are_valid_envelopes(parse, func, args):
    out = parse(func(*args))
    assert ENVELOPE_KEYS <= out.keys()
    assert out["returned_count"] == len(out["results"])
