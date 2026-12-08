"""Ensure src/ is on sys.path for tests."""

import sys
from pathlib import Path

SRC = str(Path(__file__).resolve().parents[1] / "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)


def pytest_configure(config):
    config.addinivalue_line("markers", "slow: long-running smoke tests (deselect with -m 'not slow')")
