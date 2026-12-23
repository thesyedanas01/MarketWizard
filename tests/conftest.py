"""The price data is licensed and not in the repository. Without it, only the tests that need none run."""
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def pytest_configure(config):
    config.addinivalue_line("markers", "no_data: runs without the price data")


def pytest_collection_modifyitems(items):
    if (ROOT / "data" / "processed" / "grid" / "close.npy").exists():
        return
    for item in items:
        if not item.get_closest_marker("no_data"):
            item.add_marker(pytest.mark.skip(reason="needs the licensed price data"))
