# Stage 2 — Student assistant

This agent helps with a weekly timetable and a to-do list. The model does not know the date, your classes, or your tasks. It must call a tool. Python reads `timetable.json` and `tasks.json`.

Each question starts a new chat. Tasks stay on disk, so they are still there after you quit and start the program again. The chat history is not kept. That lesson comes later.

The four comments in `run_agent` are the same four boxes as stage 1:

1. `# 1 step limit` — stop after `MAX_STEPS` (8) model calls.
2. `# 2 add model message to history` — keep what the model just said.
3. `# 3 no tool call = done` — words and no tool call means the answer is ready.
4. `# 4 we run the tools` — call the Python functions and store their results.

## Replace the sample timetable

`timetable.json` is fake. It is here so the demo runs on a new laptop. **Replace it with your own weekly timetable** before you rely on the answers. Keep Monday–Friday, with 1–3 classes each day. Each class looks like this:

```json
{"time": "09:00-11:00", "course": "Calculus I"}
```

In the sample, Wednesday has only a morning class (09:00–11:00). The afternoon is free. Demo question 2 uses that fact. If you change Wednesday, pick a question that matches your real afternoon.

`tasks.json` is created when you add the first task. You do not write it by hand.

## Install

Use Python 3.10 or newer. The Ollama app must be running at `http://localhost:11434`.

From this folder:

```bash
pip install -r requirements.txt
ollama pull qwen3:4b
```

No new libraries. The agent imports `ollama` and the Python standard library. `pytest` is only for the tests.

## Run

```bash
python agent.py
```

From the `agents-lab` folder:

```bash
python 02_medium/agent.py
```

Type a question after `You:`. Press Enter on an empty line to exit.

```text
You: What classes do I have tomorrow?
Assistant: ...
You:
```

## Demo questions

Ask these in order, in one session. The trace is printed above each answer.

1. `What classes do I have tomorrow?` The model must call `today` (it does not know the date), then `get_classes` with tomorrow's weekday. The word "tomorrow" is not a day name. The tool returns `ERROR:` and the valid names so the model can try again.
2. `If I'm free on Wednesday afternoon, add 'study in the library' for Wednesday.` The model must read Wednesday's classes and decide. The sample timetable has one morning class, so the afternoon is free and it should call `add_task`. You should see at least two tool calls before the answer.
3. `What do I have to do this week?` This reads `tasks.json`. The library task from question 2 should show up.
4. `I finished the library task, remove it.` This calls `remove_task`. Quit, start `python agent.py` again, and ask question 3. The removed task stays gone, because the file changed, not the chat.

## Tests

From the `agents-lab` folder:

```bash
pytest 02_medium
```

The tests pass while Ollama is stopped. They write `tasks.json` only inside a temporary folder. Your real `tasks.json` is not touched. `today()` is tested with a frozen date, not the clock.

## Exercises

1. Add a `free_slots(day)` tool. Read that day's classes and return the gaps (for example, Wednesday afternoon). Give it type hints and an `Args` docstring. Add it to `TOOLS` and to `tools=[...]`. Ask question 2 again and see if the model calls the new tool.
2. Add a priority field. Change `add_task` so it also takes `priority` (such as "high" or "low"), store it in `tasks.json`, and show it in `list_tasks`. Old tasks in the file have no priority. Decide what `list_tasks` should print for them.
3. Make `add_task` refuse Saturday and Sunday. Return an `ERROR:` string that tells the model to pick Monday–Friday. Ask it to add a task on Saturday and check that it does not write the task.
