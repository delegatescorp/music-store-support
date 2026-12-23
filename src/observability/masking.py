"""Mask PII and secrets before anything is logged or traced."""
from __future__ import annotations

import re
from typing import Any

SENSITIVE_KEYS = {
    "email", "phone", "fax", "address", "billingaddress", "identifier",
    "api_key", "openai_api_key", "anthropic_api_key", "langsmith_api_key", "password",
}

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_API_KEY = re.compile(r"\b(?:sk-(?:ant-|proj-)?[A-Za-z0-9_-]{16,}|lsv2_[A-Za-z0-9_]{16,})")
_CARD = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")
_PHONE = re.compile(r"(?<![\w])\+?\(?\d[\d\s().-]{5,}\d(?![\w])")
# Not \b: LangChain IDs such as lc_<uuid> put a word character right before the UUID.
_UUID = re.compile(r"(?<![0-9a-f])[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}(?![0-9a-f])", re.I)
_DATETIME = re.compile(r"\d{4}-\d{2}-\d{2}(?:[ T]\d{2}:\d{2}(?::\d{2})?)?")


def _luhn_ok(digits: str) -> bool:
    total, parity = 0, len(digits) % 2
    for i, ch in enumerate(digits):
        d = int(ch)
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def mask_text(text: str) -> str:
    """Mask everything except UUIDs, whose digit groups can look like phone numbers (run and thread IDs)."""
    parts, last = [], 0
    for m in _UUID.finditer(text):
        parts += [_mask_segment(text[last:m.start()]), m.group()]
        last = m.end()
    return "".join([*parts, _mask_segment(text[last:])])


def _mask_segment(text: str) -> str:
    text = _API_KEY.sub("[SECRET]", text)
    text = _EMAIL.sub("[EMAIL]", text)

    def card(m: re.Match) -> str:
        digits = re.sub(r"\D", "", m.group())
        return "[CARD]" if 13 <= len(digits) <= 19 and _luhn_ok(digits) else m.group()

    text = _CARD.sub(card, text)
    dates = [m.span() for m in _DATETIME.finditer(text)]

    def phone(m: re.Match) -> str:
        start, end = m.span()
        if any(start < d_end and d_start < end for d_start, d_end in dates):
            return m.group()
        raw = m.group()
        digits = re.sub(r"\D", "", raw)
        has_separator = raw.startswith("+") or re.search(r"[\s().-]", raw) is not None
        return "[PHONE]" if 7 <= len(digits) <= 15 and has_separator else raw

    return _PHONE.sub(phone, text)


def mask(value: Any) -> Any:
    """Return a copy of value with emails, phones, card numbers and API keys masked."""
    if isinstance(value, str):
        return mask_text(value)
    if isinstance(value, dict):
        return {
            k: ("[REDACTED]" if str(k).lower() in SENSITIVE_KEYS and v not in (None, "") else mask(v))
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(mask(v) for v in value)
    return value
