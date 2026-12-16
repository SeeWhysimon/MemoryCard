from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from experiment.config import resolve_project_path
from experiment.utils import atomic_write_json, expand_env_path, read_json, sha256_text
from .factory import benchmark_name


TASK_TYPES = {
    1: "pick_and_place_simple",
    2: "look_at_obj_in_light",
    3: "pick_clean_then_place_in_recep",
    4: "pick_heat_then_place_in_recep",
    5: "pick_cool_then_place_in_recep",
    6: "pick_two_obj_and_place",
}


def split_root(config: dict[str, Any]) -> Path:
    split = config["evaluation"]["split"]
    key = {
        "train": "data_path",
        "eval_in_distribution": "eval_id_data_path",
        "eval_out_of_distribution": "eval_ood_data_path",
    }[split]
    return expand_env_path(config["dataset"][key])


def _human_objective(traj: dict[str, Any]) -> str:
    annotations = traj.get("turk_annotations", {}).get("anns", [])
    if annotations:
        return str(annotations[0].get("task_desc", "")).strip()
    return str(traj.get("task_desc", "")).strip()


def prepare_taskset(
    config: dict[str, Any], output: Path, limit: int | None, force: bool = False
) -> dict[str, Any]:
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if output.exists() and not force:
        existing = read_json(output)
        if existing.get("tasks"):
            raise FileExistsError(f"Task file already contains tasks: {output}; use --force to replace it")
    if benchmark_name(config) == "appworld":
        return prepare_appworld_taskset(config, output, limit)
    root = split_root(config)
    if not root.exists():
        raise FileNotFoundError(f"ALFWorld split directory not found: {root}")
    allowed = {TASK_TYPES[int(item)] for item in config["env"]["task_types"]}
    candidates: list[dict[str, Any]] = []
    for game_path in sorted(root.rglob("game.tw-pddl"), key=lambda p: p.as_posix()):
        if "movable" in game_path.as_posix() or "Sliced" in game_path.as_posix():
            continue
        traj_path = game_path.with_name("traj_data.json")
        if not traj_path.exists():
            continue
        with game_path.open("r", encoding="utf-8") as handle:
            game_data = json.load(handle)
        with traj_path.open("r", encoding="utf-8") as handle:
            traj = json.load(handle)
        if not game_data.get("solvable", False) or traj.get("task_type") not in allowed:
            continue
        relative = game_path.relative_to(root).as_posix()
        candidates.append(
            {
                "task_id": f"alfworld_{sha256_text(relative)[:12]}",
                "game_file": relative,
                "task_type": traj.get("task_type"),
                "human_objective": _human_objective(traj),
            }
        )
    seed = int(config["general"]["random_seed"])
    random.Random(seed).shuffle(candidates)
    if limit is not None:
        candidates = candidates[:limit]
    if not candidates:
        raise RuntimeError(f"No supported, solvable ALFWorld tasks found under: {root}")
    payload = {
        "schema_version": 1,
        "benchmark": "alfworld",
        "split": config["evaluation"]["split"],
        "seed": seed,
        "selection": "sorted_paths_then_seeded_shuffle",
        "source_root_name": root.name,
        "tasks": candidates,
    }
    atomic_write_json(output, payload)
    return payload


def load_taskset(
    config: dict[str, Any],
    smoke: bool = False,
    task_ids: list[str] | None = None,
) -> tuple[list[dict[str, Any]], Path]:
    path = resolve_project_path(config["evaluation"]["task_file"])
    payload = read_json(path)
    if payload.get("benchmark", "alfworld") != benchmark_name(config):
        raise ValueError("Task file benchmark does not match configuration")
    if payload.get("split") != config["evaluation"]["split"]:
        raise ValueError("Task file split does not match evaluation.split")
    if int(payload.get("seed", -1)) != int(config["general"]["random_seed"]):
        raise ValueError("Task file seed does not match general.random_seed")
    tasks = payload.get("tasks", [])
    if not tasks:
        raise RuntimeError(f"Task list is empty. Run prepare_tasks.py first: {path}")
    if len({task["task_id"] for task in tasks}) != len(tasks):
        raise ValueError("Task file contains duplicate task IDs")
    if smoke and task_ids:
        raise ValueError("smoke selection and explicit task_ids are mutually exclusive")
    if task_ids:
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("task_ids must not contain duplicates")
        by_id = {str(task["task_id"]): task for task in tasks}
        missing = [task_id for task_id in task_ids if task_id not in by_id]
        if missing:
            raise ValueError(f"Unknown task IDs: {', '.join(missing)}")
        selected = [by_id[task_id] for task_id in task_ids]
        return selected, path
    limit = 2 if smoke else config["evaluation"].get("task_limit")
    if limit is not None:
        if int(limit) <= 0:
            raise ValueError("task_limit must be positive")
        tasks = tasks[: int(limit)]
    return tasks, path


def prepare_appworld_taskset(config: dict[str, Any], output: Path, limit: int | None) -> dict[str, Any]:
    from .appworld import appworld_paths

    _, data = appworld_paths(config)
    split = config["evaluation"]["split"]
    split_file = data / "datasets" / f"{split}.txt"
    ids = [line.strip() for line in split_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"AppWorld split must contain unique, nonempty task IDs: {split_file}")
    candidates = []
    for task_id in sorted(ids):
        if Path(task_id).name != task_id or task_id in {".", ".."} or "\\" in task_id:
            raise ValueError(f"Invalid AppWorld task ID: {task_id!r}")
        specs = data / "tasks" / task_id / "specs.json"
        if not specs.is_file():
            raise FileNotFoundError(f"AppWorld task specs not found: {specs}")
        candidates.append({"task_id": task_id, "scenario_id": task_id.rsplit("_", 1)[0]})
    seed = int(config["general"]["random_seed"])
    random.Random(seed).shuffle(candidates)
    if limit is not None:
        if limit <= 0:
            raise ValueError("limit must be positive")
        candidates = candidates[:limit]
    payload = {
        "schema_version": 1, "benchmark": "appworld", "split": split, "seed": seed,
        "selection": "sorted_ids_then_seeded_shuffle", "tasks": candidates,
    }
    atomic_write_json(output, payload)
    return payload
