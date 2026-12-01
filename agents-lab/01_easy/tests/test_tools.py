"""Tests for the calculator tools. Ollama does not need to be running."""

import sys
from pathlib import Path

# agent.py lives in the stage folder, one level above this tests folder.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from agent import add, divide, multiply, run_tool


def test_add_and_multiply_accept_numbers_and_strings():
    assert add(2, 3) == 5
    assert add("2", "3.5") == 5.5
    assert multiply(12, 7) == 84
    assert multiply("4", "5") == 20


def test_divide_accepts_numbers_and_strings():
    assert divide(10, 4) == 2.5
    assert divide("9", "2") == 4.5


def test_divide_by_zero_returns_error_string():
    assert divide(1, 0) == "ERROR: cannot divide by zero"
    assert divide("5", "0") == "ERROR: cannot divide by zero"
    assert divide(1, "0.0").startswith("ERROR:")


def test_run_tool_reports_unknown_name_and_bad_input():
    assert run_tool("subtract", {"a": 1, "b": 1}).startswith("ERROR:")
    bad = run_tool("add", {"a": "nope", "b": 1})
    assert bad.startswith("ERROR:")
