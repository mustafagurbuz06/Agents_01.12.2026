"""Calculator agent: the model chooses a tool, we run it, then we ask again."""

import os

import ollama

# How many model calls we allow. A confused model must not loop forever.
MAX_STEPS = 6
MODEL = os.environ.get("OLLAMA_MODEL", "qwen3:4b")
SYSTEM = "Always use the tools for arithmetic. Never calculate in your head."


def add(a: float, b: float) -> float:
    """Add two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return float(a) + float(b)

def multiply(a: float, b: float) -> float:
    """Multiply two numbers.

    Args:
        a: The first number.
        b: The second number.
    """
    return float(a) * float(b)

def divide(a: float, b: float) -> float | str:
    """Divide the first number by the second.

    Args:
        a: The numerator.
        b: The denominator.
    """
    a = float(a)
    b = float(b)
    # Dividing by zero is a bad request, not a crash. Tell the model.
    if b == 0:
        return "ERROR: cannot divide by zero"
    return a / b

# The model sends a tool name. This dict finds the matching function.
TOOLS = {"add": add, "multiply": multiply, "divide": divide}

def run_tool(name: str, args: dict) -> str:
    """Run one tool. Any problem comes back as text that starts with ERROR:."""
    func = TOOLS.get(name)
    if func is None:
        return f"ERROR: unknown tool '{name}'"
    try:
        result = func(**args)
    except Exception as error:
        return f"ERROR: {error}"
    # 84.0 is easier to read as 84.
    if isinstance(result, float) and result.is_integer():
        return str(int(result))
    return str(result)


def run_agent(question: str) -> str:
    """Call the local model until it answers, or until MAX_STEPS runs out."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]

    # 1 step limit
    for step in range(1, MAX_STEPS + 1):
        response = ollama.chat(
            model=MODEL, messages=messages, tools=[add, multiply, divide], think=False,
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
            print(f"[step {step}] {name}({args})")
            result = run_tool(name, args)
            print(f"[step {step}] {name}({args}) -> {result}")
            messages.append({"role": "tool", "content": result, "tool_name": name})

    stop = f"Reached MAX_STEPS ({MAX_STEPS}). Stopping without a final answer."
    print(stop)
    return stop


if __name__ == "__main__":
    answer = run_agent("Multiply 12 by 7, then add 100 to the result.")
    print("Final answer:", answer)
