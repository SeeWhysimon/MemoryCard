from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .parser import ParsedDecision, canonical_action, parse_decision, parse_code_decision
from .prompts import build_prompt


@dataclass(frozen=True)
class ReActDecision:
    """One model decision, independent of environment and persistence concerns."""

    parsed: ParsedDecision
    selected_action: str | None
    llm_result: Any


class ReActAgent:
    """ReAct actor with an explicit, bounded within-attempt trajectory."""

    def __init__(self, llm: Any, max_history_chars: int = 12_000, benchmark: str = "alfworld",
                 policy: str | None = None) -> None:
        self.llm = llm
        self.policy = policy
        self.max_history_chars = max_history_chars
        self.benchmark = benchmark
        self.goal = ""
        self._trajectory: list[dict[str, str]] = []

    def begin_attempt(self, goal: str) -> None:
        self.goal = goal
        self._trajectory = []

    def decide(
        self,
        observation: str,
        admissible_actions: list[str],
        memory: str = "",
    ) -> ReActDecision:
        messages = build_prompt(
            goal=self.goal,
            observation=observation,
            actions=admissible_actions,
            memory=memory,
            trajectory=self._trajectory,
            max_history_chars=self.max_history_chars,
            benchmark=self.benchmark,
            policy=self.policy,
        )
        result = self.llm.complete(messages)
        if self.benchmark == "appworld":
            parsed = parse_code_decision(result.text)
            selected = parsed.action if parsed.format_valid else None
        else:
            parsed = parse_decision(result.text)
            selected = canonical_action(parsed.action, admissible_actions) if parsed.format_valid else None
        return ReActDecision(parsed=parsed, selected_action=selected, llm_result=result)

    def observe(self, thought: str, action: str, observation: str) -> None:
        self._trajectory.append(
            {
                "thought": thought or "<unparsed>",
                "action": action or "<unparsed>",
                "observation": observation,
            }
        )

    def trajectory(self) -> list[dict[str, str]]:
        return [dict(item) for item in self._trajectory]
