from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AttemptTrace:
    task_id: str
    goal: str
    attempt: int
    success: bool
    terminal_reason: str
    steps: list[dict[str, Any]]
    feedback_source: str = "legacy"


@dataclass(frozen=True)
class MemoryUpdate:
    content: str | None = None
    llm_result: Any | None = None
    llm_results: tuple[Any, ...] = ()
    state: dict[str, Any] | None = None
    error: str | None = None
    # One diagnostic record per result, aligned with results().
    call_metadata: tuple[dict[str, Any], ...] = ()
    retrieval: dict[str, Any] | None = None

    def results(self) -> tuple[Any, ...]:
        return self.llm_results or ((self.llm_result,) if self.llm_result is not None else ())


class AgentMemory(ABC):
    """Memory strategy interface, independent of ReAct and persistence."""

    strategy: str
    scope = "task"

    def begin_attempt(self) -> None:
        pass

    def prepare_attempt(self, task_id: str, goal: str, llm: Any | None = None) -> MemoryUpdate:
        """Retrieve guidance after the environment supplies the public task goal."""
        return MemoryUpdate()

    def validate_runtime(self) -> None:
        """Check optional dependencies before starting an experiment."""

    def initialize_runtime(self) -> None:
        """Load expensive runtime resources before an environment starts."""

    @abstractmethod
    def read(self) -> str:
        raise NotImplementedError

    def observe(self, action: str, observation: str, error: str | None = None) -> None:
        pass

    def end_attempt(self, trace: AttemptTrace, llm: Any | None = None) -> MemoryUpdate:
        return MemoryUpdate()

    def restore(self, memories: list[str]) -> None:
        """Restore persisted long-term entries when resuming a run."""

    def restore_state(self, state: dict[str, Any]) -> None:
        """Restore a structured memory checkpoint, when supported."""
