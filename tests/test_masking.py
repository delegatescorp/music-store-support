import json
import logging

from src.observability.logging import JsonFormatter
from src.observability.masking import mask


def test_masks_email_phone_and_keys_in_text():
    text = "Mail frantisekw@jetbrains.com or call +420 2 4172 5555, key sk-proj-abcdefghijklmnop1234"
    masked = mask(text)
    assert "jetbrains" not in masked and "4172" not in masked and "sk-proj" not in masked
    assert "[EMAIL]" in masked and "[PHONE]" in masked and "[SECRET]" in masked


def test_masks_card_numbers_but_keeps_dates_prices_and_ids():
    masked = mask("Card 4111 1111 1111 1111 on 2025-05-06 00:00:00, total 8.91, invoice 361")
    assert "[CARD]" in masked
    assert "2025-05-06 00:00:00" in masked and "8.91" in masked and "361" in masked


def test_masks_sensitive_keys_in_nested_data():
    masked = mask({"customer": {"email": "a@b.com", "phone": "+1 555 0100", "customer_id": 5}})
    assert masked == {"customer": {"email": "[REDACTED]", "phone": "[REDACTED]", "customer_id": 5}}


def test_json_log_line_is_masked():
    record = logging.LogRecord("t", logging.INFO, __file__, 1, "lookup for a@b.com", None, None)
    record.fields = {"phone": "+1 (780) 434-4554", "status": "ok"}
    line = json.loads(JsonFormatter().format(record))
    assert line["message"] == "lookup for [EMAIL]"
    assert line["phone"] == "[REDACTED]" and line["status"] == "ok"


def test_keeps_ids_that_embed_a_uuid_after_a_prefix():
    """LangChain message IDs look like lc_<uuid> or lc_run--<uuid>. Seen in a Docker log as lc_74c16eb2-6cd5-[PHONE]-..."""
    ids = ["lc_74c16eb2-6cd5-4012-9345-065087a51cc5", "lc_run--01a2a10d-6457-71c1-83d3-d87747cc348a-0",
           "id='lc_411a11de-4e74-4d2d-b2e8-049370436fcb'"]
    for text in ids:
        assert mask(text) == text
    assert mask("lc_74c16eb2-6cd5-4012-9345-065087a51cc5 call +420 2 4172 5555").endswith("call [PHONE]")
