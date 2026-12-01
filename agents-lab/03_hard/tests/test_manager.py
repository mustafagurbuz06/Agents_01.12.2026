"""Manager tests. ollama.chat is fake, so the server can be off."""

from types import SimpleNamespace
from unittest.mock import patch

from agent_core import run_agent
from main import run_manager
from sub_agents import today


def _call(name, arguments):
    """A stand-in for one tool call from the real ollama message."""
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments))


def _reply(content, calls):
    """A stand-in for the object ollama.chat returns."""
    message = SimpleNamespace(role="assistant", content=content, tool_calls=calls)
    return SimpleNamespace(message=message)


def test_manager_delegates_to_both_specialists_and_combines(capsys):
    replies = [
        _reply("", [
            _call("ask_schedule_agent", {"task": "Do I have a lab tomorrow?"}),
            _call("ask_knowledge_agent", {"question": "What if a lab report is two days late?"}),
        ]),
        # The schedule specialist looks up the date, then answers.
        _reply("", [_call("today", {})]),
        _reply("No lab tomorrow.", None),
        # The knowledge specialist answers from its notes. No real embedding call.
        _reply("From lab_reports.md, a late report keeps 80 percent.", None),
        _reply("No lab tomorrow. From lab_reports.md, a late report keeps 80 percent.", None),
    ]
    with patch("agent_core.ollama.chat", side_effect=replies) as chat:
        answer = run_manager(
            "Do I have a lab tomorrow, and what happens if I hand in my lab report two days late?"
        )

    assert answer == "No lab tomorrow. From lab_reports.md, a late report keeps 80 percent."
    assert chat.call_count == 5
    assert all(call.kwargs["think"] is False for call in chat.call_args_list)
    assert chat.call_args_list[0].kwargs["tools"][0].__name__ == "ask_schedule_agent"
    assert chat.call_args_list[0].kwargs["tools"][1].__name__ == "ask_knowledge_agent"

    printed = capsys.readouterr().out
    assert "[manager][step 1] ask_schedule_agent(" in printed
    assert "    [schedule][step 1] today(" in printed
    assert "[manager][step 1] ask_knowledge_agent(" in printed
    assert "->" in printed


def test_sub_agent_stops_at_its_own_step_limit(capsys):
    always = _reply("", [_call("today", {})])
    with patch("agent_core.ollama.chat", return_value=always) as chat:
        answer = run_agent("schedule", "Be brief.", "What day is it?", [today], 2)

    assert chat.call_count == 2
    assert answer == "Reached max_steps (2). Stopping without a final answer."
    printed = capsys.readouterr().out
    assert "    [schedule][step 1] today(" in printed
    assert "    [schedule] Reached max_steps (2)" in printed
