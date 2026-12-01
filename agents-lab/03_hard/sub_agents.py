"""Two specialists. The manager calls them. They never call the manager or each other."""

import json
import os
from datetime import date, timedelta
from pathlib import Path

from agent_core import run_agent
from kb import search

# Each specialist may take this many model calls, then it must stop.
MAX_STEPS = 6
FOLDER = Path(__file__).resolve().parent
TIMETABLE_PATH = FOLDER / "timetable.json"
# Tasks live in this file, so they are still there after the program exits.
TASKS_PATH = FOLDER / "tasks.json"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_ERROR = "ERROR: use a weekday name. Valid days: " + ", ".join(DAYS)
# Cosine similarity is about 0 for unrelated text and near 1 for a close match.
# 0.64 keeps the lab-report rule and hides unrelated notes such as a gym schedule.
MIN_SCORE = 0.64

SCHEDULE_SYSTEM = (
    "You are the schedule specialist for a university student. "
    "Never guess dates, classes, or tasks. Always use the tools. "
    "Call today before you answer about tomorrow or this week. "
    "A lab is any class whose name contains Lab. "
    "Reply briefly."
)
KNOWLEDGE_SYSTEM = (
    "You are the knowledge specialist. Answer ONLY from search results. "
    "Always call search_knowledge before you answer. "
    "Always cite the source file name, such as lab_reports.md. "
    "If nothing relevant is returned, say exactly: "
    "I could not find this in the knowledge base. "
    "Do not add facts from outside the search results."
)


def _clean_day(day: str) -> str | None:
    # "  wednesday " becomes "Wednesday". Anything else is not a weekday.
    text = " ".join(str(day).split()).casefold()
    for name in DAYS:
        if name.casefold() == text:
            return name
    return None


def _load_tasks() -> list:
    # A missing file means the student has no tasks yet.
    if not TASKS_PATH.exists():
        return []
    return json.loads(TASKS_PATH.read_text(encoding="utf-8"))


def _save_tasks(tasks: list) -> None:
    text = json.dumps(tasks, indent=2, ensure_ascii=False) + "\n"
    TASKS_PATH.write_text(text, encoding="utf-8")


def today() -> str:
    """Return today's date and tomorrow's date.

    Args:
        none: This tool takes no arguments.
    """
    # weekday() counts Monday as 0, so DAYS[0] is Monday.
    current = date.today()
    nxt = current + timedelta(days=1)
    return (
        f"Today is {DAYS[current.weekday()]} {current.isoformat()}. "
        f"Tomorrow is {DAYS[nxt.weekday()]} {nxt.isoformat()}."
    )


def get_classes(day: str) -> str:
    """List classes for one weekday. Call this before deciding if a day is free.

    Args:
        day: Weekday name, such as Monday. Do not pass today or tomorrow.
    """
    name = _clean_day(day)
    if name is None:
        return DAY_ERROR
    classes = json.loads(TIMETABLE_PATH.read_text(encoding="utf-8")).get(name, [])
    if not classes:
        return f"No classes on {name}."
    bits = [f"{item['time']} {item['course']}" for item in classes]
    return name + ": " + "; ".join(bits)


def add_task(task: str, day: str) -> str:
    """Save one task for one day. This does not look at the timetable.

    Args:
        task: What the student should do.
        day: Weekday name, such as Wednesday.
    """
    name = _clean_day(day)
    if name is None:
        return DAY_ERROR
    text = " ".join(str(task).split())
    if not text:
        return "ERROR: task text is empty."
    tasks = _load_tasks()
    tasks.append({"task": text, "day": name})
    _save_tasks(tasks)
    return f"Saved '{text}' on {name}."


def list_tasks(day: str = "") -> str:
    """List saved tasks for one day, or for every day.

    Args:
        day: Weekday name. Use an empty string to list the whole week.
    """
    tasks = _load_tasks()
    if str(day).strip():
        name = _clean_day(day)
        if name is None:
            return DAY_ERROR
        tasks = [item for item in tasks if item["day"] == name]
    if not tasks:
        return "No tasks."
    return "; ".join(f"{item['day']}: {item['task']}" for item in tasks)


def search_knowledge(query: str) -> str:
    """Search the course notes. You must use this before answering a policy question.

    Args:
        query: Words from the student's question, not the whole chat.
    """
    hits = search(query, k=3)
    useful = [hit for hit in hits if hit["score"] >= MIN_SCORE]
    if not useful:
        best = f"{hits[0]['score']:.2f}" if hits else "none"
        return (
            "No relevant passage. "
            f"Best score was {best}. The minimum is {MIN_SCORE}. "
            "Say: I could not find this in the knowledge base."
        )
    lines = []
    for hit in useful:
        lines.append(f"[{hit['file']} score {hit['score']:.2f}] {hit['text']}")
    return "\n".join(lines)


def ask_schedule_agent(task: str) -> str:
    """Delegate dates, classes, labs, and to-do items to the schedule specialist.

    Args:
        task: The schedule part of the user's request, in one short sentence.
    """
    # A new chat. The specialist only sees this task string, not the manager's history.
    return run_agent(name="schedule", system_prompt=SCHEDULE_SYSTEM, user_message=task,
                     tools=[today, get_classes, add_task, list_tasks], max_steps=MAX_STEPS)


def ask_knowledge_agent(question: str) -> str:
    """Delegate course rules, lab reports, grading, and exams to the knowledge specialist.

    Args:
        question: The policy part of the user's request, in one short sentence.
    """
    return run_agent(
        name="knowledge", system_prompt=KNOWLEDGE_SYSTEM, user_message=question,
        tools=[search_knowledge], max_steps=MAX_STEPS,
    )
