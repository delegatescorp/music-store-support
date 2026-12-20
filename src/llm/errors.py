"""Which model errors are worth a retry or a switch to the other provider."""
from __future__ import annotations

import anthropic
import openai

# Timeouts, dropped connections, rate limits and 5xx. Everything else (400, 401, 403, 422, output
# validation) is a bug or a configuration mistake: it is raised, not hidden behind the fallback.
TRANSIENT: tuple[type[Exception], ...] = (
    openai.APIConnectionError,  # includes APITimeoutError
    openai.RateLimitError,
    openai.InternalServerError,
    anthropic.APIConnectionError,
    anthropic.RateLimitError,
    anthropic.InternalServerError,
)
