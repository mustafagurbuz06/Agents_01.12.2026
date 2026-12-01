# Lab rules

These rules apply to every stage. Later stages must follow them.

## Language and libraries

- Python 3.10 or newer.
- The only dependency is the `ollama` Python package. Stage 3 may also use `numpy`.
- Do not use LangChain, LlamaIndex, smolagents, CrewAI, or any other agent framework.
- The point of the lab is that you see the raw loop.

## The model

- The LLM runs only through local Ollama at `http://localhost:11434`.
- No cloud APIs, no API keys, and no other network calls.
- Read the model name from the environment variable `OLLAMA_MODEL`.
- If that variable is unset, use `qwen3:4b`.
- Always call `chat(..., think=False)`.

## Tools

- A tool is a plain Python function with type hints and a Google-style docstring.
- The docstring has an `Args` section.
- Pass the functions directly: `tools=[func1, func2]`.
- The `ollama` library builds the JSON schema from the docstring.

## The agent loop

- Every agent loop has a hard step limit (`MAX_STEPS`).
- If that limit is reached, print a clear message.
- Wrap every tool call in `try/except`.
- Return errors to the model as a string that starts with `ERROR:` so it can correct itself.
- Unknown tool names are handled the same way.
- Print a readable trace for every step: `[step N] tool_name(args) -> result`.
- Never use `eval`, `exec`, or run code written by the model.

## Style

- Write comments in simple English for first-year students.
- Prefer clarity over cleverness.

## Stage folders

- Each stage folder stands alone. It has its own README, `requirements.txt`, code, and tests.
- Do not import code from another stage folder.

## Tests

- Tool functions must be unit-testable without Ollama running (`pytest`).
- Agent-loop tests mock `ollama.chat`. They must not need the Ollama server.
- `pytest` is only the test runner. The agent code does not import it.
