from __future__ import annotations

import csv
import importlib.metadata
import json
import logging
import platform
import re
import shutil
import subprocess
import sys
from datetime import datetime
from functools import cached_property
from pathlib import Path
from typing import Any

from environment.factory import benchmark_name
from experiment.config import canonical_json, resolve_project_path
from experiment.clock import wall_time
from experiment.utils import atomic_write_json, read_json, sha256_file, sha256_text
from experiment.protocol import protocol_settings, task_group

from .metrics import build_summary, iter_jsonl, read_jsonl


def _safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-")


def _git_commit(cwd: Path) -> str | None:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=cwd, check=True, capture_output=True, text=True
        )
        return result.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _versions() -> dict[str, str | None]:
    result: dict[str, str | None] = {"python": platform.python_version()}
    for package in ("alfworld", "textworld", "appworld", "openai", "PyYAML", "numpy"):
        try:
            result[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            result[package] = None
    return result


class HostTimeFilter(logging.Filter):
    """Keep experiment logs on host time while the task world freezes time."""

    def filter(self, record: logging.LogRecord) -> bool:
        record.created = wall_time()
        record.msecs = (record.created % 1) * 1000
        return True


class RunStore:
    """Append-only experiment record; contains no agent or memory policy."""

    def __init__(self, run_dir: Path, config: dict[str, Any]) -> None:
        self.run_dir = run_dir
        self.config = config
        self.run_id = run_dir.name
        self.steps_path = run_dir / "steps.jsonl"
        self.episodes_path = run_dir / "episodes.jsonl"
        self.reflections_path = run_dir / "reflections.jsonl"
        self.summary_path = run_dir / "summary.json"

    @classmethod
    def create(
        cls,
        config: dict[str, Any],
        source_config: Path,
        task_file: Path,
        tasks: list[dict[str, Any]],
        selection_mode: str = "full",
    ) -> "RunStore":
        now = datetime.now().astimezone()
        config_hash = sha256_text(canonical_json(config))[:6]
        run_id = (
            f"{now:%Y%m%d-%H%M%S}__{_safe_name(config['experiment']['name'])}"
            f"__mem-{_safe_name(config['memory']['strategy'])}"
            f"__{_safe_name(config['model']['name'])}"
            f"__seed{int(config['general']['random_seed'])}__{config_hash}"
        )
        run_root = config.get("record", {}).get("run_root", "data/runs")
        run_dir = resolve_project_path(run_root) / f"{now:%Y-%m-%d}" / run_id
        run_dir.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(source_config, run_dir / "config.yaml")
        atomic_write_json(run_dir / "config.resolved.json", config)
        atomic_write_json(run_dir / "config.json", config)
        manifest = {
            "schema_version": 3,
            "run_id": run_id,
            "created_at": now.isoformat(),
            "command": [sys.executable, *sys.argv],
            "platform": platform.platform(),
            "versions": _versions(),
            "git_commit": _git_commit(resolve_project_path(".")),
            "config_hash": config_hash,
            "selection_mode": selection_mode,
            "task_file": str(task_file),
            "task_file_sha256": sha256_file(task_file),
            "task_ids": [task["task_id"] for task in tasks],
            "tasks": [
                {"task_id": task["task_id"], "phase": task.get("phase", "online"),
                 "group_id": task_group(task, "appworld") if config.get("benchmark", {}).get("name") == "appworld"
                 else task.get("task_type")}
                for task in tasks
            ],
            "protocol": protocol_settings(config),
            "partition": read_json(task_file).get("partition"),
            "requested_model": config["model"]["name"],
        }
        shutil.copyfile(task_file, run_dir / "tasks.snapshot.json")
        manifest["config_sha256"] = sha256_text(canonical_json(config))
        manifest["source_config_sha256"] = sha256_file(run_dir / "config.yaml")
        if config["memory"].get("seed_file"):
            seed_path = resolve_project_path(config["memory"]["seed_file"])
            seed_source = seed_path
            if config["evaluation"].get("workers", 1) > 1 or config["memory"]["strategy"] == "memorycard":
                seed_source = run_dir / "memory.seed.json"
                shutil.copyfile(seed_path, seed_source)
            manifest["memory_seed"] = {"file": str(seed_path), "sha256": sha256_file(seed_source),
                                       "experiment": config["experiment"]["name"]}
        from react.prompts import system_prompt

        benchmark = benchmark_name(config)
        actor_prompt = system_prompt(benchmark, config.get("react", {}).get("policy"))
        (run_dir / "actor_prompt.txt").write_text(actor_prompt, encoding="utf-8", newline="\n")
        manifest["actor_prompt_sha256"] = sha256_text(actor_prompt)
        manifest["collection_code_sha256"] = {
            path: sha256_file(Path(__file__).resolve().parent.parent / path) for path in (
                "experiment/runner.py", "experiment/parallel.py", "experiment/protocol.py", "react/agent.py",
                "react/prompts.py", "react/parser.py", f"environment/{benchmark}.py", "memory/none.py",
                "memory/memorycard/traces.py", "policies/prompts.py")}
        atomic_write_json(run_dir / "manifest.json", manifest)
        return cls(run_dir, config)

    @classmethod
    def resume(cls, run_dir: Path) -> "RunStore":
        run_dir = run_dir.resolve()
        config = read_json(run_dir / "config.resolved.json")
        manifest = read_json(run_dir / "manifest.json")
        if manifest.get("actor_prompt_sha256"):
            from react.prompts import system_prompt

            actor_prompt = system_prompt(benchmark_name(config), config.get("react", {}).get("policy"))
            if sha256_text(actor_prompt) != manifest["actor_prompt_sha256"]:
                raise ValueError("Actor prompt changed; start a new run instead of mixing collection prompts")
        return cls(run_dir, config)

    def mark_completed(self) -> None:
        atomic_write_json(self.run_dir / "completed.json", {
            "status": "complete", "run_id": self.run_id,
            "files": {path.name: sha256_file(path) for path in (
                self.episodes_path, self.steps_path, self.summary_path,
                self.run_dir / "manifest.json", self.run_dir / "config.resolved.json") if path.exists()},
        })

    @cached_property
    def logger(self) -> logging.Logger:
        logger = logging.getLogger(f"memorycard.{self.run_id}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        if not logger.handlers:
            logger.addFilter(HostTimeFilter())
            formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
            file_handler = logging.FileHandler(self.run_dir / "run.log", encoding="utf-8")
            file_handler.setFormatter(formatter)
            stream_handler = logging.StreamHandler()
            stream_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
            logger.addHandler(stream_handler)
        return logger

    @staticmethod
    def _append_jsonl(path: Path, row: dict[str, Any]) -> None:
        with path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            handle.flush()

    def append_step(self, row: dict[str, Any]) -> None:
        self._append_jsonl(self.steps_path, row)

    def append_episode(self, row: dict[str, Any]) -> None:
        self._append_jsonl(self.episodes_path, row)

    def append_reflection(self, row: dict[str, Any]) -> None:
        self._append_jsonl(self.reflections_path, row)

    def successful_task_ids(self) -> set[str]:
        return {
            str(row["task_id"])
            for row in read_jsonl(self.episodes_path)
            if bool(row.get("success"))
        }

    def attempted_pairs(self) -> set[tuple[str, int]]:
        return {
            (str(row["task_id"]), int(row.get("trial", row.get("episode_attempt", 1))))
            for row in read_jsonl(self.episodes_path)
        }

    def next_attempt(self, task_id: str) -> int:
        attempts = [
            int(row.get("episode_attempt", 1))
            for row in read_jsonl(self.episodes_path)
            if row.get("task_id") == task_id
        ]
        return max(attempts, default=0) + 1

    def reflections_by_task(self) -> dict[str, list[str]]:
        result: dict[str, list[str]] = {}
        for row in iter_jsonl(self.reflections_path):
            if row.get("content"):
                result.setdefault(str(row["task_id"]), []).append(str(row["content"]))
        return result

    def latest_memory_state(self, strategy: str, task_id: str | None = None) -> dict[str, Any] | None:
        states = self.latest_memory_states(strategy, {task_id} if task_id is not None else None)
        return states.get(task_id)

    def latest_memory_states(self, strategy: str, task_ids: set[str] | None) -> dict:
        """Scan once per worker. A run-wide checkpoint uses the key None."""
        states = {}
        for row in iter_jsonl(self.reflections_path):
            task_id = row.get("task_id") if task_ids is not None else None
            if task_ids is not None and task_id not in task_ids:
                continue
            if row.get("memory_strategy") == strategy and isinstance(row.get("memory_state"), dict):
                states[task_id] = row["memory_state"]
        return states

    def write_summary(self) -> dict[str, Any]:
        summary = build_summary(self.run_id, self.episodes_path)
        atomic_write_json(self.summary_path, summary)
        return summary

    def append_global_index(self, summary: dict[str, Any]) -> None:
        index_path = resolve_project_path(self.config.get("record", {}).get("run_root", "data/runs")) / "index.csv"
        index_path.parent.mkdir(parents=True, exist_ok=True)
        if index_path.exists():
            with index_path.open("r", encoding="utf-8", newline="") as existing:
                if any(row.get("run_id") == self.run_id for row in csv.DictReader(existing)):
                    return
        manifest = read_json(self.run_dir / "manifest.json")
        metrics = summary["metrics"]
        totals = summary.get("all_phases_metrics", metrics)
        fields = [
            "run_id", "datetime", "date", "experiment_name", "memory_strategy", "model",
            "seed", "task_set", "max_steps", "max_trials", "success_rate", "avg_steps",
            "invalid_action_rate", "total_tokens", "api_calls", "elapsed_ms",
            "total_cost_usd", "run_dir",
        ]
        created = datetime.fromisoformat(manifest["created_at"])
        row = {
            "run_id": self.run_id,
            "datetime": created.isoformat(),
            "date": created.date().isoformat(),
            "experiment_name": self.config["experiment"]["name"],
            "memory_strategy": self.config["memory"]["strategy"],
            "model": self.config["model"]["name"],
            "seed": self.config["general"]["random_seed"],
            "task_set": self.config["evaluation"]["task_file"],
            "max_steps": self.config["evaluation"]["max_steps"],
            "max_trials": self.config["evaluation"].get("max_trials", 1),
            "success_rate": metrics["success_rate"],
            "avg_steps": metrics["avg_steps"],
            "invalid_action_rate": metrics["invalid_action_rate"],
            "total_tokens": totals["total_tokens"],
            "api_calls": totals["api_calls"],
            "elapsed_ms": totals["elapsed_ms"],
            "total_cost_usd": totals["total_cost_usd"],
            "run_dir": str(self.run_dir),
        }
        write_header = not index_path.exists()
        with index_path.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if write_header:
                writer.writeheader()
            writer.writerow(row)
