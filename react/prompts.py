from __future__ import annotations

from .history import render_recent_chunks


SYSTEM_PROMPT = """You are a ReAct agent controlling ALFWorld TextWorld.
Choose exactly one command from the supplied admissible-actions list.
Return exactly two labeled fields and no other text:
Thought: <brief reasoning grounded only in the supplied state>
Action: <copy one admissible action exactly>"""


APPWORLD_SYSTEM_PROMPT = """You are a ReAct coding agent operating AppWorld on behalf of the supervisor.
Write Python code using the preloaded apis object. Variables persist across actions.
Discover apps with print(apis.api_docs.show_app_descriptions()). Discover APIs with
print(apis.api_docs.show_api_descriptions(app_name="...")), then inspect parameters using
print(apis.api_docs.show_api_doc(app_name="...", api_name="...")).
Read documentation before using unfamiliar APIs. Print results to observe them.
Use supervisor APIs to obtain account information when needed; authenticate as the supervisor.
Completion contract (apply to the current task instruction, including when using memory):
- First finish and verify the requested operations, then call apis.supervisor.complete_task().
- For a task that only requests operations, call complete_task() with NO arguments.
  Do not supply an answer, status message, completion summary, empty string, or None for such a task.
  Text requested in an email, file, or app belongs at that destination, not in the answer argument.
- If the task requests information back (a question, count, name, list, or other answer),
  call complete_task(answer=the_requested_value), preserving the requested type and format.
  Submit only the requested answer, without a status preamble. A valid answer can be 0, False, or [].
- If the task requests both operations and an answer, finish the operations and submit that answer.
Examples: "Archive the matching messages." -> apis.supervisor.complete_task()
"How many messages match?" -> apis.supervisor.complete_task(answer=number_of_matches)
"Archive the matching messages and tell me how many." -> apis.supervisor.complete_task(answer=number_archived)
Use print(...) for progress and debugging. Derive answer requirements from the current task,
not from an earlier task, a retrieved memory, or the fact that the API accepts an answer parameter.
Only use the task instruction, public supervisor information, documented APIs and observed outputs.
The file_system mentioned in tasks is an app accessed through APIs, not the host filesystem.
Inspect every page of paginated results. Use the task's date and time for temporal requests.
Write small code chunks and verify their outputs before continuing.
Return exactly this format, with one executable Python block:
Thought: <brief reasoning>
Action:
```python
<Python code, possibly multiple lines>
```"""


def _render_trajectory(trajectory: list[dict[str, str]], max_chars: int) -> str:
    chunks: list[str] = []
    for index, step in enumerate(trajectory, start=1):
        chunks.append(
            f"Thought {index}: {step['thought']}\n"
            f"Action {index}: {step['action']}\n"
            f"Observation {index}: {step['observation']}"
        )
    return render_recent_chunks(
        chunks,
        max_chars,
        marker="[older trajectory truncated]\n",
    )


def system_prompt(benchmark: str, policy: str | None = None) -> str:
    if policy is not None:
        from policies.prompts import render
        return render(benchmark, policy)
    return APPWORLD_SYSTEM_PROMPT if benchmark == "appworld" else SYSTEM_PROMPT


def build_prompt(
    goal: str,
    observation: str,
    actions: list[str],
    memory: str = "",
    trajectory: list[dict[str, str]] | None = None,
    max_history_chars: int = 12_000,
    benchmark: str = "alfworld",
    policy: str | None = None,
) -> list[dict[str, str]]:
    memory_block = f"\nLong-term memory from earlier attempts:\n{memory}\n" if memory else ""
    history = _render_trajectory(trajectory or [], max_history_chars)
    history_block = f"\nCurrent-attempt ReAct trajectory:\n{history}\n" if history else ""
    action_lines = "\n".join(f"- {action}" for action in actions)
    action_block = (
        "Write the next Python action for AppWorld."
        if benchmark == "appworld"
        else f"Admissible actions:\n{action_lines}\n\nSelect the best next action."
    )
    user = (
        f"Task goal:\n{goal}\n\n"
        f"{memory_block}"
        f"{history_block}"
        f"\nCurrent observation:\n{observation}\n\n"
        f"{action_block}"
    )
    system = system_prompt(benchmark, policy)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]
