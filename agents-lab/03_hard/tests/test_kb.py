"""Knowledge-base tests. Embeddings are fake, so Ollama can be off."""

from types import SimpleNamespace

import kb
from sub_agents import search_knowledge


def _fake_embed(model, input):
    """Three axes: deadline words, exam words, and a constant so nothing is zero."""
    vectors = []
    for text in input:
        lowered = text.lower()
        deadline = 1.0 if ("deadline" in lowered or "forty-eight" in lowered or "late" in lowered) else 0.0
        exam = 1.0 if "exam" in lowered else 0.0
        vectors.append([deadline, exam, 1.0])
    return SimpleNamespace(embeddings=vectors)


def test_paragraphs_keep_the_file_name(tmp_path):
    folder = kb.KNOWLEDGE_DIR
    (folder / "notes.md").write_text("First paragraph.\n\nSecond paragraph.\n", encoding="utf-8")
    assert kb.load_chunks() == [
        {"file": "notes.md", "text": "First paragraph."},
        {"file": "notes.md", "text": "Second paragraph."},
    ]


def test_a_heading_sticks_to_the_paragraph_under_it():
    (kb.KNOWLEDGE_DIR / "notes.md").write_text(
        "# Title\n\nThe body of the note.\n", encoding="utf-8",
    )
    assert kb.load_chunks() == [
        {"file": "notes.md", "text": "# Title\nThe body of the note."},
    ]


def test_cosine_is_one_for_the_same_direction_and_zero_for_a_right_angle():
    assert kb.cosine([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert kb.cosine([1.0, 0.0], [0.0, 1.0]) == 0.0
    assert kb.cosine([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_search_ranks_the_closer_chunk(tmp_path, monkeypatch):
    folder = kb.KNOWLEDGE_DIR
    (folder / "labs.md").write_text(
        "Handing work in after the deadline is allowed for forty-eight hours.\n",
        encoding="utf-8",
    )
    (folder / "exams.md").write_text(
        "The exam is in the last week of the term.\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(kb.ollama, "embed", _fake_embed)
    hits = kb.search("What if I hand the report in after the deadline?", k=2)
    assert hits[0]["file"] == "labs.md"
    assert hits[0]["score"] > hits[1]["score"]
    assert "file" in hits[0] and "score" in hits[0] and "text" in hits[0]


def test_cache_is_reused_until_a_file_changes(tmp_path, monkeypatch, capsys):
    folder = kb.KNOWLEDGE_DIR
    note = folder / "notes.md"
    note.write_text("The deadline is Friday.\n", encoding="utf-8")
    calls = []

    def counting_embed(model, input):
        calls.append(list(input))
        return _fake_embed(model, input)

    monkeypatch.setattr(kb.ollama, "embed", counting_embed)
    kb.search("deadline", k=1)
    first = capsys.readouterr().out
    assert "KB rebuilt" in first
    built = len(calls)

    kb.search("deadline", k=1)
    second = capsys.readouterr().out
    assert "KB loaded from cache" in second
    # The second search embeds the query only, not the whole file again.
    assert len(calls) == built + 1
    assert calls[-1] == ["deadline"]

    note.write_text("The deadline moved to Monday.\n", encoding="utf-8")
    kb.search("deadline", k=1)
    third = capsys.readouterr().out
    assert "KB rebuilt" in third
    assert len(calls) > built + 1


def test_low_scores_tell_the_model_the_notes_do_not_answer(tmp_path, monkeypatch):
    (kb.KNOWLEDGE_DIR / "exams.md").write_text("The exam is closed book.\n", encoding="utf-8")
    monkeypatch.setattr(kb.ollama, "embed", _fake_embed)
    monkeypatch.setattr("sub_agents.MIN_SCORE", 0.99)
    message = search_knowledge("What is the weather today?")
    assert "I could not find this in the knowledge base." in message
    assert not message.startswith("[")
