"""Shared fixtures. The Chinook SQL file is downloaded once into DATA_DIR and reused offline."""
import json
import os

# Set before anything reads .env, so a developer's own settings can't send test traces to LangSmith
# or change how many retries the fallback tests expect (an Azure setup may use LLM_MAX_RETRIES=8).
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LLM_MAX_RETRIES"] = "2"

import pytest

from src.db import get_engine


@pytest.fixture(scope="session", autouse=True)
def chinook_engine():
    return get_engine()


@pytest.fixture
def parse():
    """Parse a tool's JSON output (fails the test if it is not valid JSON)."""
    return json.loads
