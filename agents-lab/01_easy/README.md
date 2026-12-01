# Stage 1 — Calculator agent

This stage is a calculator that cannot do arithmetic by itself. A local model (Ollama) reads your question and asks Python to call `add`, `multiply`, or `divide`. Python runs the function, gives the result back, and the loop repeats until the model answers in words.

The four comments in `run_agent` match the four boxes on the lecture slide:

1. `# 1 step limit` — stop after `MAX_STEPS` model calls.
2. `# 2 add model message to history` — keep what the model just said.
3. `# 3 no tool call = done` — words and no tool call means the answer is ready.
4. `# 4 we run the tools` — call the Python functions and store their results.

## Install

Use Python 3.10 or newer. Install the [Ollama](https://ollama.com) app and leave it running. It listens on `http://localhost:11434`.

From this folder:

```bash
pip install -r requirements.txt
ollama pull qwen3:4b
```

`requirements.txt` installs the `ollama` package and `pytest`. The agent code only imports `ollama`.

## Run

```bash
python agent.py
```

From the `agents-lab` folder the same demo is:

```bash
python 01_easy/agent.py
```

The question in the file is: "Multiply 12 by 7, then add 100 to the result."

To use another local model:

```bash
OLLAMA_MODEL=qwen3:8b python agent.py
```

## Expected output

A tidy run looks like this:

```text
[step 1] multiply({'a': 12, 'b': 7}) -> 84
[step 2] add({'a': 84, 'b': 100}) -> 184
Final answer: The result is 184.
```

The argument values may be ints, floats, or strings. `float()` inside each tool accepts all three. The results on the right should be `84` and then `184`.

Small models wander. On a real `qwen3:4b` run the model called `multiply` twice in step 1, then `add` in step 2, and wrote a long final paragraph. That is still a success when you can see `-> 84` and `-> 184`.

## Tests

From the `agents-lab` folder:

```bash
pytest 01_easy
```

These tests pass while the Ollama app is stopped. Tool tests call the functions directly. Loop tests replace `ollama.chat` with a fake, so no model is loaded.

## Exercises

1. Add a `subtract` tool. Copy `add`, subtract instead of add, and give it type hints and an `Args` docstring. Put the function in `TOOLS` and in the `tools=[...]` list. Ask: "What is 20 minus 8?" Add a test in `tests/test_tools.py`.
2. Set `MAX_STEPS = 1` and run the demo question again. You should see one tool line, then `Reached MAX_STEPS (1)`. The question needs two steps, so the agent stops before a final number. Put `MAX_STEPS` back to `6`.
3. Pull a smaller model and compare:

```bash
ollama pull qwen3:1.7b
OLLAMA_MODEL=qwen3:1.7b python agent.py
```

Did it still call `multiply` and then `add`? Were the results still 84 and 184?
