from __future__ import annotations

from .base import AgentMemory


class NoMemory(AgentMemory):
    strategy = "none"

    def read(self) -> str:
        return ""

    def update(self, action: str, observation: str, error: str | None = None) -> None:
        """Backward-compatible alias for the original memory interface."""
        self.observe(action, observation, error)
