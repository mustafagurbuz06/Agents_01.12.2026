"""Tests for the assistant tools. Ollama does not need to be running."""

import json
from datetime import date

from agent import DAYS, add_task, get_classes, list_tasks, remove_task, today


def test_today_uses_a_frozen_date(monkeypatch):
    class Frozen(date):
        @classmethod
        def today(cls):
            return cls(2026, 12, 1)  # Tuesday

    monkeypatch.setattr("agent.date", Frozen)
    text = today()
    assert "Tuesday" in text
    assert "2026-12-01" in text
    assert "Wednesday" in text
    assert "2026-12-02" in text


def test_get_classes_normalizes_day_and_rejects_words():
    assert get_classes("  friday ") == get_classes("Friday")
    assert not get_classes("Friday").startswith("ERROR:")
    message = get_classes("tomorrow")
    assert message.startswith("ERROR:")
    for name in DAYS:
        assert name in message


def test_tasks_are_saved_listed_and_removed(tmp_path):
    saved = add_task("study in the library", "  wednesday ")
    assert saved == "Saved 'study in the library' on Wednesday."
    path = tmp_path / "tasks.json"
    raw = path.read_bytes()
    # Pretty JSON, not one long line.
    assert raw.startswith(b"[\n")
    data = json.loads(raw.decode("utf-8"))
    assert data == [{"task": "study in the library", "day": "Wednesday"}]

    add_task("lire Poincaré", "Thursday")
    text = path.read_text(encoding="utf-8")
    assert "Poincaré" in text
    assert "\\u" not in text
    assert "library" in list_tasks("")
    assert list_tasks("Thursday") == "Thursday: lire Poincaré"
    assert list_tasks("Monday") == "No tasks."

    assert remove_task("LIBRARY").startswith("Removed")
    assert "library" not in list_tasks("").casefold()
    missing = remove_task("library")
    assert missing.startswith("ERROR:")


def test_invalid_task_day_does_not_write_a_file(tmp_path):
    message = add_task("nap", "tomorrow")
    assert message.startswith("ERROR:")
    assert "Monday" in message
    assert not (tmp_path / "tasks.json").exists()
    assert remove_task("nap").startswith("ERROR:")
