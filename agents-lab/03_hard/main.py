"""The manager. It does no schedule or policy work itself. It delegates."""

from agent_core import run_agent
from sub_agents import ask_knowledge_agent, ask_schedule_agent

# The manager gets its own limit. Each specialist has a separate limit of 6.
MAX_STEPS = 6
SYSTEM = (
    "You are the manager of two specialists. "
    "Split the user's request into sub-tasks. "
    "Delegate dates, classes, labs, and tasks to ask_schedule_agent. "
    "Delegate course rules, lab reports, grading, and exams to ask_knowledge_agent. "
    "If the request has two parts, call both tools. "
    "Never answer a schedule question or a policy question yourself. "
    "When the specialists have replied, combine their results into one short answer."
)


def run_manager(question: str) -> str:
    """Start a fresh manager chat. Specialists do not see this message list."""
    return run_agent(
        name="manager",
        system_prompt=SYSTEM,
        user_message=question,
        tools=[ask_schedule_agent, ask_knowledge_agent],
        max_steps=MAX_STEPS,
    )


if __name__ == "__main__":
    print("Manager agent. Press Enter on an empty line to exit.")
    while True:
        question = input("You: ").strip()
        if not question:
            break
        # A new question does not keep the previous chat. Tasks stay in tasks.json.
        print("Assistant:", run_manager(question))
