from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_config(path: str | Path) -> dict[str, Any]:
    source = Path(path).resolve()
    with source.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    parent = raw.pop("extends", None)
    if parent:
        base = _read_config(source.parent / parent)
        resolved = _deep_merge(base, raw)
    else:
        resolved = raw
    return resolved


def load_config(path: str | Path) -> tuple[dict[str, Any], Path]:
    source = Path(path).resolve()
    resolved = _read_config(source)
    if "experiment" not in resolved:
        raise ConfigError("Choose a complete configuration under configs/experiments/")
    benchmark = resolved["benchmark"]["name"]
    split = resolved["evaluation"]["split"]
    resolved["evaluation"].setdefault("task_file", f"data/tasks/{benchmark}_{split}.json")
    validate_config(resolved)
    return resolved, source


def override_config(config: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    result = _deep_merge(config, overrides)
    evaluation = overrides.get("evaluation", {})
    benchmark = result.get("benchmark", {}).get("name", "alfworld")
    if "split" in evaluation and "task_file" not in evaluation:
        result["evaluation"]["task_file"] = f"data/tasks/{benchmark}_{evaluation['split']}.json"
    validate_config(result)
    return result


def validate_config(config: dict[str, Any]) -> None:
    required = ["experiment", "evaluation", "model", "memory", "dataset", "react"]
    missing = [key for key in required if key not in config]
    if missing:
        raise ConfigError(f"Missing config sections: {', '.join(missing)}")
    strategy = config["memory"].get("strategy")
    from memory.registry import available_memory_strategies
    if strategy not in available_memory_strategies():
        raise ConfigError(f"Unsupported memory.strategy: {strategy!r}")
    memory = config["memory"]
    evaluation = config["evaluation"]
    benchmark = config["benchmark"]["name"]
    if benchmark not in {"alfworld", "appworld"}:
        raise ConfigError(f"Unsupported benchmark.name: {benchmark!r}")
    policy = config["react"].get("policy")
    if evaluation["max_trials"] != 1 or memory.get("online_learning") is not False:
        raise ConfigError("MemoryCard requires one attempt without online learning")
    if strategy == "memorycard":
        if (policy != "N" or evaluation["split"] == "train" or not memory.get("seed_file")
                or config["model"]["temperature"] != 0 or type(memory.get("top_k")) is not int
                or memory["top_k"] < 1):
            raise ConfigError("MemoryCard requires frozen N evaluation with a seed_file and positive top_k")
    elif (policy not in ("D", "P", "V") or evaluation["split"] != "train"
          or memory.get("seed_file") or config["model"]["temperature"] != 0.3):
        raise ConfigError("MemoryCard collection requires D/P/V on train without memory at T=0.3")
    split = config["evaluation"].get("split")
    splits = {"train", "dev", "test_normal", "test_challenge"} if benchmark == "appworld" else {"train", "eval_in_distribution", "eval_out_of_distribution"}
    if split not in splits:
        raise ConfigError(f"Unsupported evaluation.split: {split!r}")
    if int(config["evaluation"].get("max_steps", 0)) <= 0:
        raise ConfigError("evaluation.max_steps must be positive")
    workers = config["evaluation"].get("workers", 1)
    if type(workers) is not int or workers < 1:
        raise ConfigError("evaluation.workers must be a positive integer")
    for key in ("episode_timeout_sec", "environment_step_timeout_sec"):
        if float(config["evaluation"].get(key, 0)) <= 0:
            raise ConfigError(f"evaluation.{key} must be positive")
    if float(config["model"].get("timeout_sec", 0)) <= 0:
        raise ConfigError("model.timeout_sec must be positive")
    if int(config["model"].get("max_retries", -1)) < 0:
        raise ConfigError("model.max_retries cannot be negative")
    if config["model"].get("thinking", "disabled") not in {"enabled", "disabled"}:
        raise ConfigError("model.thinking must be enabled or disabled")
    if strategy == "memorycard" and int(config["memory"].get("max_chars", 0)) <= 0:
        raise ConfigError("memory.max_chars must be positive")
    if int(config.get("react", {}).get("max_history_chars", 0)) <= 0:
        raise ConfigError("react.max_history_chars must be positive")
    if benchmark == "appworld" and not config["dataset"].get("appworld_root"):
        raise ConfigError("dataset.appworld_root is required for AppWorld")


def project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def resolve_project_path(value: str | Path) -> Path:
    path = Path(value)
    return path.resolve() if path.is_absolute() else (project_root() / path).resolve()


def canonical_json(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
