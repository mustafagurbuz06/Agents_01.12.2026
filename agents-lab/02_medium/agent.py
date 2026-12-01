"""Student assistant. The model picks a tool. Python reads the files."""

import json
import os
from datetime import date, timedelta
from pathlib import Path

import ollama

# Stop after this many model calls so a confused model cannot loop forever.
MAX_STEPS = 8
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b")
SYSTEM = (
    "You are a personal assistant for a university student. "
    "Never guess dates, classes, or tasks. Always use the tools. "
    "If the student asks about being free, call get_classes before add_task. "
    "Reply briefly and in a friendly tone."
)
# Tasks live in this file, so they are still there after the program exits.
FOLDER = Path(__file__).resolve().parent
TIMETABLE_PATH = FOLDER / "timetable.json"
TASKS_PATH = FOLDER / "tasks.json"
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
DAY_ERROR = "ERROR: use a weekday name. Valid days: " + ", ".join(DAYS)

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
    TASKS_PATH.write_text(json.dumps(tasks, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

def today() -> str:
    """Return today's date and tomorrow's date.
    Args:
        none: This tool takes no arguments.
    """
    # weekday() counts Monday as 0, so DAYS[0] is Monday.
    current = date.today()
    nxt = current + timedelta(days=1)
    return f"Today is {DAYS[current.weekday()]} {current.isoformat()}. Tomorrow is {DAYS[nxt.weekday()]} {nxt.isoformat()}."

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
    return name + ": " + "; ".join(f"{item['time']} {item['course']}" for item in classes)

def add_task(task: str, day: str) -> str:
    """Save one task. This does not check the timetable, so look up classes first.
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

def remove_task(task: str) -> str:
    """Remove one saved task. Matching ignores capital letters.
    Args:
        task: All or part of the task text.
    """
    needle = " ".join(str(task).split()).casefold()
    if not needle:
        return "ERROR: task text is empty."
    tasks = _load_tasks()
    for index, item in enumerate(tasks):
        if needle in item["task"].casefold():
            found = tasks.pop(index)
            _save_tasks(tasks)
            return f"Removed '{found['task']}' on {found['day']}."
    return f"ERROR: no task matches '{task}'."

# The model sends a tool name. This dict finds the matching function.
TOOLS = {
    "today": today, "get_classes": get_classes, "add_task": add_task,
    "list_tasks": list_tasks, "remove_task": remove_task,
}

def run_tool(name: str, args: dict) -> str:
    """Run one tool. Any problem comes back as text that starts with ERROR:."""
    func = TOOLS.get(name)
    if func is None:
        return f"ERROR: unknown tool '{name}'"
    try:
        return str(func(**args))
    except Exception as error:
        return f"ERROR: {error}"

def run_agent(question: str) -> str:
    """Answer one question. The chat starts empty; tasks stay in the file."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    # 1 step limit
    for step in range(1, MAX_STEPS + 1):
        response = ollama.chat(
            model=MODEL, messages=messages, think=False,
            tools=[today, get_classes, add_task, list_tasks, remove_task],
        )
        # 2 add model message to history
        messages.append(response.message)
        # 3 no tool call = done
        if not response.message.tool_calls:
            return response.message.content or ""
        # 4 we run the tools
        for call in response.message.tool_calls:
            name = call.function.name
            args = call.function.arguments or {}
            result = run_tool(name, args)
            print(f"[step {step}] {name}({args}) -> {result}")
            messages.append({"role": "tool", "content": result, "tool_name": name})
    stop = f"Reached MAX_STEPS ({MAX_STEPS}). Stopping without a final answer."
    print(stop)
    return stop

if __name__ == "__main__":
    print("Student assistant. Press Enter on an empty line to exit.")
    while True:
        question = input("You: ").strip()
        if not question:
            break
        # A new question does not keep the previous chat. The file keeps the tasks.
        print("Assistant:", run_agent(question))
