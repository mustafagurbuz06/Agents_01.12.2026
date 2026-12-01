# Stage 3 — Manager and two specialists

This stage is a small version of a modern agent system. One manager agent reads the question and delegates. It does not look up the timetable itself, and it does not read the course notes itself. Two specialist agents do that work. They never call each other.

```text
User
 |
 v
Manager agent  (ask_schedule_agent, ask_knowledge_agent)
 |                                  \
 | schedule, dates, classes          \ rules, reports, exams
 v                                    v
Schedule agent                       Knowledge agent
 | today                              | search_knowledge
 | get_classes                        v
 | add_task                         cosine search (numpy)
 | list_tasks                         |
 v                                    v
timetable.json                    knowledge/*.md
tasks.json                        kb_index.json  (cached vectors)
```

The trace shows who is speaking. The manager is at the left edge. A specialist is indented:

```text
[manager][step 1] ask_schedule_agent({'task': 'Do I have a lab tomorrow?'})
    [schedule][step 1] today({}) -> Today is Tuesday 2026-12-01. Tomorrow is Wednesday 2026-12-02.
    [schedule][step 2] get_classes({'day': 'Wednesday'}) -> Wednesday: 09:00-11:00 Academic English
[manager][step 1] -> No lab tomorrow.
[manager][step 1] ask_knowledge_agent({'question': '...'})
    [knowledge][step 1] search_knowledge({'query': '...'}) -> [lab_reports.md score 0.71] ...
[manager][step 1] -> From lab_reports.md, ...
```

Each agent has its own chat and its own step limit of 6. They only pass a task string in and a final answer string out.

## Install

Use Python 3.10 or newer. The Ollama app must be running at `http://localhost:11434`.

From this folder:

```bash
pip install -r requirements.txt
ollama pull qwen3:4b
ollama pull nomic-embed-text
```

`qwen3:4b` is the chat model. `nomic-embed-text` turns paragraphs into vectors. `numpy` is only used for cosine similarity. There is no vector database.

`timetable.json` is a sample week, copied from stage 2. Friday is Physics Lab. Replace it with your own week if you want real answers. The files in `knowledge/` are fictional course notes. The first lines say so. Replace them with your own notes when you want to search real material.

## Run

```bash
python main.py
```

From the `agents-lab` folder:

```bash
python 03_hard/main.py
```

Type a question after `You:`. Press Enter on an empty line to exit.

The first time anyone searches the notes, you will see `KB rebuilt`. That writes `kb_index.json`. The next search prints `KB loaded from cache`. Delete `kb_index.json` if you edit a note and the cache does not notice. It rebuilds on its own when a file's contents change.

## Demo questions

Ask these one at a time. Each question starts a new chat.

1. `What classes do I have tomorrow?` Only the schedule agent should run. It must call `today`, then `get_classes`.
2. `What happens if I hand in a lab report after the deadline?` Only the knowledge agent should run. The answer should name `lab_reports.md`, or say `I could not find this in the knowledge base`.
3. `Do I have a lab tomorrow, and what happens if I hand in my lab report two days late?` This needs both specialists. The notes never use the exact phrase "two days late". They say "handing in after the deadline" and "forty-eight hours". The embedding match is what connects those words.

## What maps to the real world

- The knowledge base is the pile of documents a company already has: handbooks, tickets, wikis.
- A vector database is a store built for these number-lists. This lab uses a JSON file and numpy instead, so you can see the search.
- The manager agent is the router. It decides who should work, then it writes one answer.
- In production, tools like search and the calendar are often exposed as MCP servers. Other programs can call them without importing this folder. This stage does not build an MCP server. That is a later exercise, only if your instructor asks for it.

## Tests

From the `agents-lab` folder:

```bash
pytest 03_hard
```

The tests pass while Ollama is stopped. Embeddings are fake vectors. `ollama.chat` is replaced with a scripted reply. The tests write `tasks.json` and `kb_index.json` only in a temporary folder.

## Exercises

1. Add a third specialist, for example a calculator agent with `add` and `multiply` copied from stage 1. Give the manager a new tool, `ask_calculator_agent(problem: str)`. Ask a question that needs the calculator and the schedule agent. Check the trace: the new agent is indented, and it never calls the other specialists.
2. Set `MIN_SCORE` in `sub_agents.py` to `0.1` and ask something that is not in the notes, such as "What is the campus gym schedule?" The search will now return weak chunks. See whether the knowledge agent cites a file that does not actually answer the question. Put `MIN_SCORE` back to `0.64`.
3. Run demo question 3 twice:

```bash
OLLAMA_MODEL=qwen3:1.7b python main.py
OLLAMA_MODEL=qwen3:4b python main.py
```

Did the smaller model call both specialists? Did it still cite a file name?
