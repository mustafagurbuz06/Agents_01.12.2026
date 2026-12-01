"""Put this stage on the path, and keep tests off the real task and index files."""

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import kb
import sub_agents


@pytest.fixture(autouse=True)
def isolate_runtime_files(tmp_path, monkeypatch):
    """Point caches at a temp folder and prove the real files are unchanged."""
    snapshots = {}
    for name in ("tasks.json", "kb_index.json"):
        real = ROOT / name
        snapshots[name] = real.read_bytes() if real.exists() else None
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    monkeypatch.setattr(sub_agents, "TASKS_PATH", tmp_path / "tasks.json")
    monkeypatch.setattr(kb, "INDEX_PATH", tmp_path / "kb_index.json")
    monkeypatch.setattr(kb, "KNOWLEDGE_DIR", knowledge)
    yield
    for name, before in snapshots.items():
        real = ROOT / name
        after = real.read_bytes() if real.exists() else None
        assert after == before
