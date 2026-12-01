"""Put the stage folder on the path, and keep tests off the real tasks.json."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import agent


@pytest.fixture(autouse=True)
def tasks_go_to_temp(tmp_path, monkeypatch):
    """Point TASKS_PATH at a temp file and prove the real file is unchanged."""
    real = ROOT / "tasks.json"
    before = real.read_bytes() if real.exists() else None
    monkeypatch.setattr(agent, "TASKS_PATH", tmp_path / "tasks.json")
    yield
    after = real.read_bytes() if real.exists() else None
    assert after == before
