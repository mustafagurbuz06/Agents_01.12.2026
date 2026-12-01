"""Tests for the agent loop. ollama.chat is fake, so the server can be off."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import agent
from agent import run_agent


def _call(name, arguments):
    """A stand-in for one tool call from the real ollama message."""
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def _reply(content, calls):
    """A stand-in for the object ollama.chat returns."""
    message = SimpleNamespace(role="assistant", content=content, tool_calls=calls)
    return SimpleNamespace(message=message)


def test_loop_runs_the_tool_then_returns_the_answer(capsys):
    replies = [
        _reply("", [_call("multiply", {"a": "12", "b": "7"})]),
        _reply("The result is 84.", None),
    ]
    with patch("agent.ollama.chat", side_effect=replies) as chat:
        answer = run_agent("What is 12 times 7?")

    assert answer == "The result is 84."
    assert chat.call_count == 2

    first = chat.call_args_list[0].kwargs
    assert first["think"] is False
    assert first["model"] == agent.MODEL
    assert first["tools"] == [agent.add, agent.multiply, agent.divide]

    sent = chat.call_args_list[1].kwargs["messages"]
    tool_messages = [item for item in sent if isinstance(item, dict) and item.get("role") == "tool"]
    assert tool_messages == [
        {"role": "tool", "content": "84", "tool_name": "multiply"}
    ]
    assert "[step 1] multiply({'a': '12', 'b': '7'}) -> 84" in capsys.readouterr().out


def test_loop_stops_at_max_steps(capsys):
    # The fake model never stops asking for a tool, so the limit must fire.
    always = _reply("still working", [_call("add", {"a": 1, "b": 1})])
    with patch("agent.ollama.chat", return_value=always) as chat:
        answer = run_agent("please keep adding")

    assert chat.call_count == agent.MAX_STEPS
    assert answer.startswith("Reached MAX_STEPS")
    printed = capsys.readouterr().out
    assert "Reached MAX_STEPS" in printed
    assert printed.count("[step ") == agent.MAX_STEPS
    assert "still working" not in answer
