"""Loop test. ollama.chat is fake, so the server can be off."""

from types import SimpleNamespace
from unittest.mock import patch

import agent
from agent import run_agent


def _call(name, arguments):
    """A stand-in for one tool call from the real ollama message."""
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def _reply(content, calls):
    """A stand-in for the object ollama.chat returns."""
    message = SimpleNamespace(role="assistant", content=content, tool_calls=calls)
    return SimpleNamespace(message=message)


def test_loop_recovers_when_the_first_tool_call_is_an_error(capsys):
    # First the model says "tomorrow". The tool rejects it. Then it uses a real day.
    replies = [
        _reply("", [_call("get_classes", {"day": "tomorrow"})]),
        _reply("", [_call("get_classes", {"day": "Wednesday"})]),
        _reply("Wednesday morning is Academic English.", None),
    ]
    with patch("agent.ollama.chat", side_effect=replies) as chat:
        answer = run_agent("What classes do I have tomorrow?")

    assert answer == "Wednesday morning is Academic English."
    assert chat.call_count == 3
    assert chat.call_args_list[0].kwargs["think"] is False
    assert chat.call_args_list[0].kwargs["tools"] == [
        agent.today, agent.get_classes, agent.add_task, agent.list_tasks, agent.remove_task,
    ]

    first_followup = chat.call_args_list[1].kwargs["messages"]
    errors = [item for item in first_followup if isinstance(item, dict) and item.get("role") == "tool"]
    assert errors[0]["content"].startswith("ERROR:")
    assert "Wednesday" in errors[0]["content"]

    second_followup = chat.call_args_list[2].kwargs["messages"]
    tools = [item for item in second_followup if isinstance(item, dict) and item.get("role") == "tool"]
    assert tools[1]["content"].startswith("Wednesday:")
    assert not tools[1]["content"].startswith("ERROR:")

    printed = capsys.readouterr().out
    assert "[step 1] get_classes(" in printed
    assert "ERROR:" in printed
    assert "[step 2] get_classes(" in printed
