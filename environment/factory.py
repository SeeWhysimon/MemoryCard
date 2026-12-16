from __future__ import annotations

from typing import Any


def benchmark_name(config: dict[str, Any]) -> str:
    return config.get("benchmark", {}).get("name", "alfworld")


def create_environment(config: dict[str, Any], tasks: list[dict[str, Any]], run_id: str, trial: int) -> Any:
    if benchmark_name(config) == "appworld":
        from .appworld import AppworldEnvironment

        return AppworldEnvironment(config, tasks, experiment_name=f"{run_id}/trial-{trial}")
    from .alfworld import AlfworldTextEnvironment

    return AlfworldTextEnvironment(config, tasks)
