from __future__ import annotations

import re
import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class ParsedDecision:
    thought: str
    action: str
    format_valid: bool
    error: str | None = None


_DECISION = re.compile(
    r"^\s*(?:```(?:text)?\s*)?Thought:\s*(?P<thought>.+?)\s*\nAction:\s*(?P<action>[^\r\n]+)\s*(?:```)?\s*$",
    re.IGNORECASE | re.DOTALL,
)


def parse_decision(text: str) -> ParsedDecision:
    match = _DECISION.match(text or "")
    if not match:
        return ParsedDecision("", "", False, "invalid_output_format")
    thought = match.group("thought").strip()
    action = " ".join(match.group("action").strip().split())
    if not thought or not action:
        return ParsedDecision(thought, action, False, "empty_thought_or_action")
    return ParsedDecision(thought, action, True)


def canonical_action(action: str, admissible: list[str]) -> str | None:
    normalized = " ".join(action.casefold().split())
    matches = {" ".join(item.casefold().split()): item for item in admissible}
    return matches.get(normalized)


def parse_code_decision(text: str) -> ParsedDecision:
    match = re.fullmatch(
        r"\s*Thought:\s*(?P<thought>.+?)\nAction:\s*```python[ \t]*\r?\n(?P<action>.*?)\r?\n```\s*",
        text or "", re.DOTALL | re.IGNORECASE,
    )
    if not match:
        return ParsedDecision("", "", False, "invalid_output_format")
    thought = match.group("thought").strip()
    action = match.group("action").strip("\r\n")
    if not thought or not action.strip():
        return ParsedDecision(thought, action, False, "empty_thought_or_action")
    try:
        ast.parse(action)
    except SyntaxError as exc:
        return ParsedDecision(thought, action, False, f"invalid_python_syntax: {exc.msg}")
    return ParsedDecision(thought, action, True)
