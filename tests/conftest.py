"""Shared fixtures. The Chinook SQL file is downloaded once into DATA_DIR and reused offline."""
import json

import pytest

from src.db import get_engine


@pytest.fixture(scope="session", autouse=True)
def chinook_engine():
    return get_engine()


@pytest.fixture
def parse():
    """Parse a tool's JSON output (fails the test if it is not valid JSON)."""
    return json.loads
