"""MemoryCard uses one attempt per task in catalog order."""
from typing import Any


def protocol_settings(config: dict[str, Any]) -> dict[str, Any]:
    return {"mode": "pass@1", "policy": config["react"]["policy"],
            "feedback": "environment", "online_learning": False}


def task_group(task: dict[str, Any], benchmark: str) -> str:
    if benchmark == "appworld":
        return str(task.get("scenario_id") or str(task["task_id"]).rsplit("_", 1)[0])
    return str(task["task_type"])


def schedule(tasks, config):
    yield "online", 1, tasks
