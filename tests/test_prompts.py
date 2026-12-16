from types import SimpleNamespace

import pytest

from react.agent import ReActAgent
from react.prompts import build_prompt


def test_no_memory_prompt_has_only_current_state_inputs() -> None:
    messages = build_prompt("put apple away", "You see a fridge.", ["look", "go to fridge 1"], "")
    text = messages[1]["content"]
    assert "put apple away" in text
    assert "You see a fridge." in text
    assert "go to fridge 1" in text
    assert "Long-term memory from earlier attempts" not in text


def test_summary_prompt_marks_memory_explicitly() -> None:
    messages = build_prompt("goal", "now", ["look"], "Visited: fridge 1")
    assert "Long-term memory from earlier attempts" in messages[1]["content"]
    assert "Visited: fridge 1" in messages[1]["content"]


def test_react_trajectory_is_injected_as_short_term_memory() -> None:
    messages = build_prompt(
        "goal",
        "second observation",
        ["look"],
        trajectory=[{"thought": "inspect", "action": "look", "observation": "first observation"}],
    )
    text = messages[1]["content"]
    assert "Current-attempt ReAct trajectory" in text
    assert "Thought 1: inspect" in text
    assert "Observation 1: first observation" in text


def test_react_trajectory_truncation_keeps_only_complete_recent_steps() -> None:
    messages = build_prompt(
        "goal",
        "current observation",
        ["look"],
        trajectory=[
            {"thought": "old thought", "action": "old action", "observation": "old observation"},
            {"thought": "middle thought", "action": "middle action", "observation": "middle observation"},
            {"thought": "latest thought", "action": "latest action", "observation": "latest observation"},
        ],
        max_history_chars=130,
    )
    text = messages[1]["content"]
    history = text.split("Current-attempt ReAct trajectory:\n", 1)[1].split(
        "\n\nCurrent observation:", 1
    )[0]

    assert history.startswith("[older trajectory truncated]\nThought 3: latest thought")
    assert "Action 3: latest action" in history
    assert "Observation 3: latest observation" in history
    assert "Thought 1:" not in history
    assert "Thought 2:" not in history


def test_latest_step_is_kept_complete_when_it_exceeds_history_budget() -> None:
    messages = build_prompt(
        "goal",
        "current observation",
        ["look"],
        trajectory=[
            {"thought": "old", "action": "old", "observation": "old"},
            {"thought": "latest", "action": "look", "observation": "x" * 200},
        ],
        max_history_chars=40,
    )
    text = messages[1]["content"]
    assert "Thought 2: latest" in text
    assert f"Observation 2: {'x' * 200}" in text


@pytest.mark.parametrize("memory", ["", "Earlier task advice: always submit a completion summary in answer."])
@pytest.mark.parametrize("goal,action", [
    ("Archive the matching messages.", "apis.supervisor.complete_task()"),
    ("How many messages match?", "apis.supervisor.complete_task(answer=0)"),
    ("Archive the matching messages and tell me how many.", "apis.supervisor.complete_task(answer=0)"),
])
def test_appworld_completion_contract_reaches_actor_without_rewriting_answers(memory, goal, action):
    class CapturingLLM:
        def complete(self, messages):
            self.messages = messages
            return SimpleNamespace(text=f"Thought: The requested work is complete.\nAction:\n```python\n{action}\n```")

    llm = CapturingLLM()
    actor = ReActAgent(llm, benchmark="appworld")
    actor.begin_attempt(goal)
    decision = actor.decide("Public execution output.", [], memory)

    system, user = llm.messages
    assert system["role"] == "system"
    assert "Completion contract" in system["content"]
    assert "NO arguments" in system["content"]
    assert "complete_task(answer=the_requested_value)" in system["content"]
    assert goal in user["content"]
    if memory:
        assert memory in user["content"]
        assert "not from an earlier task" in system["content"]
    assert decision.selected_action == action


def test_appworld_completion_contract_does_not_change_alfworld_prompt():
    messages = build_prompt("put apple away", "You see a fridge.", ["look"])
    assert "ALFWorld TextWorld" in messages[0]["content"]
    assert "Completion contract" not in messages[0]["content"]
