"""One agent loop shared by the manager and both specialists."""

import os

import ollama

MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b")


def run_tool(tools: list, name: str, args: dict) -> str:
    """Run one tool by its function name. Problems come back as ERROR: text."""
    by_name = {func.__name__: func for func in tools}
    func = by_name.get(name)
    if func is None:
        return f"ERROR: unknown tool '{name}'"
    try:
        return str(func(**args))
    except Exception as error:
        return f"ERROR: {error}"


def run_agent(name: str, system_prompt: str, user_message: str, tools: list, max_steps: int) -> str:
    """Call the local model until it answers, or until max_steps runs out.

    The manager prints at the left edge. A specialist prints four spaces in,
    so you can see who called whom.

    Args:
        name: Short name shown in the trace, such as manager or schedule.
        system_prompt: Instructions for this agent only.
        user_message: The task string. This chat does not keep older chats.
        tools: Plain functions. Pass them directly, as in earlier stages.
        max_steps: Hard stop for this agent. Specialists have their own limit.
    """
    # Only the manager is at the left. Everyone else is a sub-agent.
    indent = "" if name == "manager" else "    "
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_message},
    ]

    # 1 step limit
    for step in range(1, max_steps + 1):
        response = ollama.chat(
            model=MODEL, messages=messages, tools=tools, think=False,
        )
        # 2 add model message to history
        messages.append(response.message)
        # 3 no tool call = done
        if not response.message.tool_calls:
            return response.message.content or ""
        # 4 we run the tools
        for call in response.message.tool_calls:
            tool_name = call.function.name
            args = call.function.arguments or {}
            # Print a delegation first, so the specialist's steps land underneath.
            delegates = tool_name.startswith("ask_")
            if delegates:
                print(f"{indent}[{name}][step {step}] {tool_name}({args})")
            result = run_tool(tools, tool_name, args)
            visible = " ".join(str(result).split())
            if delegates:
                print(f"{indent}[{name}][step {step}] -> {visible}")
            else:
                print(f"{indent}[{name}][step {step}] {tool_name}({args}) -> {visible}")
            messages.append({"role": "tool", "content": result, "tool_name": tool_name})

    stop = f"Reached max_steps ({max_steps}). Stopping without a final answer."
    print(f"{indent}[{name}] {stop}")
    return stop
