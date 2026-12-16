from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterator
from pathlib import Path
from statistics import mean
from typing import Any


def iter_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return list(iter_jsonl(path))


def memory_usage_metrics(episodes: list[dict[str, Any]]) -> dict[str, Any]:
    available = bool(episodes) and all("memory_usage" in row for row in episodes)
    used = sum(bool(row.get("memory_usage", {}).get("used")) for row in episodes)
    first_tasks = {row["task_id"] for row in episodes if int(row.get("trial", 1)) == 1
                   and row.get("memory_usage", {}).get("used")}
    return {
        "available": available,
        "attempts_with_memory": used if available else None,
        "injection_rate": used / len(episodes) if available else None,
        "first_trial_tasks_with_memory": len(first_tasks) if available else None,
        "cross_task_attempts": sum(bool(row["memory_usage"].get("cross_task_used"))
                                   for row in episodes) if available else None,
    }


def aggregate(episodes: list[dict[str, Any]], expected_tasks: list[dict[str, Any]] | None = None,
              max_trials: int | None = None) -> dict[str, Any]:
    attempt_count = len(episodes)
    grouped: dict[str, list[dict[str, Any]]] = {str(task["task_id"]): [] for task in (expected_tasks or [])}
    for index, row in enumerate(episodes):
        grouped.setdefault(str(row.get("task_id", f"__row_{index}")), []).append(row)
    task_count = len(grouped)
    successes = sum(any(bool(row.get("success")) for row in rows) for rows in grouped.values())
    invalid = sum(int(row.get("invalid_actions", 0)) for row in episodes)
    action_attempts = sum(int(row.get("action_attempts", row.get("steps", 0))) for row in episodes)
    successful_steps = [int(row["steps"]) for row in episodes if row.get("success")]
    costs = [row.get("total_cost_usd") for row in episodes]
    cost_available = bool(costs) and all(value is not None for value in costs)
    first_successes = sum(bool(min(rows, key=lambda row: int(row.get("episode_attempt", row.get("trial", 1)))).get("success"))
                          for rows in grouped.values() if rows)
    error_events = 0
    repeated = 0
    repeated_group = 0
    prior: dict[str, set[str]] = {}
    prior_group: dict[str, set[str]] = {}
    error_available = bool(episodes) and all("error_signatures" in row for row in episodes)
    for row in episodes:
        task_id = str(row.get("task_id", ""))
        group_id = str(row.get("group_id") or task_id)
        signatures = row.get("error_signatures", [])
        error_events += len(signatures)
        repeated += sum(signature in prior.get(task_id, set()) for signature in signatures)
        repeated_group += sum(signature in prior_group.get(group_id, set()) for signature in signatures)
        prior.setdefault(task_id, set()).update(signatures)
        prior_group.setdefault(group_id, set()).update(signatures)
    judged = [row for row in episodes if row.get("memory_feedback", {}).get("source") == "llm"]
    false_positive = sum(not row.get("success") and row["memory_feedback"]["outcome"] == "success" for row in judged)
    false_negative = sum(bool(row.get("success")) and row["memory_feedback"]["outcome"] == "failure" for row in judged)
    return {
        "memory_usage": memory_usage_metrics(episodes),
        "episodes": attempt_count,
        "attempts": attempt_count,
        "tasks": task_count,
        "attempted_tasks": sum(bool(rows) for rows in grouped.values()),
        "coverage": sum(bool(rows) for rows in grouped.values()) / task_count if task_count else 0.0,
        "successes": successes,
        "success_rate": successes / task_count if task_count else 0.0,
        "success_at_1": first_successes / task_count if task_count else 0.0,
        "avg_attempts_per_task": attempt_count / task_count if task_count else 0.0,
        "avg_total_steps_per_task": sum(int(row.get("steps", 0)) for row in episodes) / task_count if task_count else 0.0,
        "observable_error_events": error_events if error_available else None,
        "repeated_error_events": repeated if error_available else None,
        "observable_repeated_error_rate": (repeated / error_events if error_events else 0.0) if error_available else None,
        "group_repeated_error_rate": (repeated_group / error_events if error_events else 0.0) if error_available else None,
        "public_judge": {"judgments": len(judged), "false_positives": false_positive,
                         "false_negatives": false_negative,
                         "agreement_rate": 1 - (false_positive + false_negative) / len(judged) if judged else None},
        "avg_steps": mean(int(row.get("steps", 0)) for row in episodes) if attempt_count else 0.0,
        "avg_steps_successful": mean(successful_steps) if successful_steps else None,
        "invalid_actions": invalid,
        "invalid_action_rate": invalid / action_attempts if action_attempts else 0.0,
        "total_prompt_tokens": sum(int(row.get("prompt_tokens", 0)) for row in episodes),
        "total_completion_tokens": sum(int(row.get("completion_tokens", 0)) for row in episodes),
        "total_tokens": sum(int(row.get("total_tokens", 0)) for row in episodes),
        "api_calls": sum(int(row.get("api_calls", 0)) for row in episodes),
        "cache_hits": sum(int(row.get("cache_hits", 0)) for row in episodes),
        "elapsed_ms": sum(int(row.get("elapsed_ms", 0)) for row in episodes),
        "total_cost_usd": sum(float(value) for value in costs) if cost_available else None,
        "avg_cost_per_task_usd": sum(float(value) for value in costs) / task_count if cost_available and task_count else None,
        "success_by_trial": _success_by_trial(grouped, max_trials),
        "first_success_trial_distribution": _first_success_trials(grouped),
        "terminal_reasons": dict(
            sorted(Counter(str(row.get("terminal_reason", "unknown")) for row in episodes).items())
        ),
    }


def _success_by_trial(grouped: dict[str, list[dict[str, Any]]], horizon: int | None = None) -> list[dict[str, Any]]:
    if not grouped:
        return []
    max_trial = max((
        int(row.get("trial", row.get("episode_attempt", 1)))
        for rows in grouped.values()
        for row in rows
    ), default=0)
    max_trial = max(max_trial, horizon or 0)
    curve = []
    for trial in range(1, max_trial + 1):
        solved = sum(
            any(
                bool(row.get("success"))
                and int(row.get("trial", row.get("episode_attempt", 1))) <= trial
                for row in rows
            )
            for rows in grouped.values()
        )
        attempts = [row for rows in grouped.values() for row in rows
                    if int(row.get("trial", row.get("episode_attempt", 1))) <= trial]
        costs = [row.get("total_cost_usd") for row in attempts]
        curve.append({"trial": trial, "successes": solved, "success_rate": solved / len(grouped),
                      "attempts": len(attempts),
                      "total_tokens": sum(int(row.get("total_tokens", 0)) for row in attempts),
                      "total_cost_usd": sum(costs) if costs and all(cost is not None for cost in costs) else None})
    return curve


def _first_success_trials(grouped: dict[str, list[dict[str, Any]]]) -> dict[str, int]:
    distribution: Counter[str] = Counter()
    for rows in grouped.values():
        successful = [
            int(row.get("trial", row.get("episode_attempt", 1)))
            for row in rows
            if bool(row.get("success"))
        ]
        distribution[str(min(successful)) if successful else "unsolved"] += 1
    return dict(
        sorted(
            distribution.items(),
            key=lambda item: (item[0] == "unsolved", int(item[0]) if item[0].isdigit() else 0),
        )
    )


def build_summary(run_id: str, episodes_path: Path) -> dict[str, Any]:
    episodes = read_jsonl(episodes_path)
    manifest_path = episodes_path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    tasks = manifest.get("tasks")
    config_path = episodes_path.parent / "config.resolved.json"
    config = json.loads(config_path.read_text(encoding="utf-8")) if config_path.exists() else {}
    horizon = config.get("evaluation", {}).get("max_trials")
    scored, expected = episodes, tasks
    metrics = aggregate(scored, expected, horizon)
    if scored and config.get("memory", {}).get("strategy") == "memorycard":
        passed = {row["task_id"] for row in scored if row["success"]}
        metrics["mean_online_tokens"] = metrics["total_tokens"] / len(scored)
        if config.get("benchmark", {}).get("name") == "appworld":
            scenarios = defaultdict(set)
            for task in expected:
                scenarios[task["group_id"]].add(task["task_id"])
            metrics["TGC"] = 100 * metrics["success_rate"]
            metrics["SGC"] = 100 * sum(ids <= passed for ids in scenarios.values()) / len(scenarios)
        else:
            metrics["SR"] = 100 * metrics["success_rate"]
    groups: dict[str, dict[str, Any]] = {}
    task_groups = {task["task_id"]: task.get("group_id") for task in (expected or [])}
    for row in scored:
        task_groups.setdefault(str(row.get("task_id")), row.get("group_id"))
    for group in sorted({str(value) for value in task_groups.values() if value is not None}):
        members = [{"task_id": task_id} for task_id, value in task_groups.items() if str(value) == group]
        ids = {task["task_id"] for task in members}
        groups[group] = aggregate([row for row in scored if row["task_id"] in ids], members, horizon)
    metrics["macro_group_success_rate"] = mean(row["success_rate"] for row in groups.values()) if groups else None
    result = {"run_id": run_id, "protocol": manifest.get("protocol"), "partition": manifest.get("partition"),
              "metrics": metrics, "by_group": groups}
    return result
