from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from experiment.config import resolve_project_path
from experiment.utils import expand_env_path, sha256_text

from .alfworld import EnvState


def configure_appworld_time_freezing() -> None:
    """Keep Freezegun from introspecting lazy embedding-library modules."""
    from freezegun import configure

    # Transformers __dir__ can import unrelated optional models. Freezegun scans
    # loaded modules when a task freezes time, which can trigger those imports.
    # Extend the defaults so AppWorld itself still observes the task's date.
    configure(extend_ignore_list=[
        "transformers", "sentence_transformers", "torch",
        "tokenizers", "huggingface_hub", "safetensors",
    ])


def appworld_paths(config: dict[str, Any]) -> tuple[Path, Path]:
    """Accept either the official root or the downloaded data directory itself."""
    location = expand_env_path(os.environ.get("APPWORLD_ROOT") or config["dataset"]["appworld_root"])
    if (location / "data" / "datasets").is_dir() and (location / "data" / "tasks").is_dir():
        return location, location / "data"
    if (location / "datasets").is_dir() and (location / "tasks").is_dir():
        if location.name == "data":
            return location.parent, location
        # Official AppWorld always resolves ROOT/data. Mount a nonstandard
        # downloaded directory without moving or changing its input files.
        runtime_root = resolve_project_path("data/appworld_roots") / sha256_text(str(location))[:12]
        return runtime_root, location
    raise FileNotFoundError(
        f"AppWorld data not found at {location}; expected data/datasets and data/tasks "
        "under the root, or datasets and tasks directly in the configured directory."
    )


class AppworldEnvironment:
    """Official AppWorld engine behind the existing episode lifecycle."""

    def __init__(self, config: dict[str, Any], tasks: list[dict[str, Any]], experiment_name: str) -> None:
        root, data = appworld_paths(config)
        try:
            configure_appworld_time_freezing()
            from appworld import AppWorld, update_root
        except ImportError as exc:
            raise RuntimeError("Install AppWorld using requirements/appworld.txt, then run appworld install.") from exc
        mount = root / "data"
        if mount.resolve() != data.resolve():
            root.mkdir(parents=True, exist_ok=True)
            try:
                mount.symlink_to(data, target_is_directory=True)
            except FileExistsError:
                # Another worker may have mounted the same read-only input.
                if mount.resolve() != data.resolve():
                    raise RuntimeError(f"AppWorld runtime data link points to an unexpected directory: {mount}")
        update_root(str(root))
        self.world_class = AppWorld
        self.config = config
        self.experiment_name = experiment_name
        self.world: Any = None
        self.context = ""

    def start(self, task: dict[str, Any]) -> EnvState:
        self.close()
        configure_appworld_time_freezing()
        self.world = self.world_class(
            task_id=task["task_id"],
            experiment_name=self.experiment_name,
            random_seed=int(self.config["general"]["random_seed"]),
            timeout_seconds=max(1, int(self.config["evaluation"]["environment_step_timeout_sec"])),
            max_interactions=int(self.config["evaluation"]["max_steps"]),
        )
        goal = self.world.task.instruction
        supervisor = self.world.task.supervisor
        public_info = {key: getattr(supervisor, key, None) for key in ("first_name", "last_name", "email", "phone_number")}
        self.context = (
            f"Task instruction:\n{goal}\n\n"
            f"Supervisor: {json.dumps(public_info)}\n"
            f"Task date and time: {self.world.task.datetime}\n"
            "Use apis.api_docs to discover apps and API documentation. Python variables persist between actions."
        )
        return EnvState(self.context, [], 0.0, False, False, goal=goal)

    def step(self, action: str) -> EnvState:
        if self.world is None:
            raise RuntimeError("Environment episode has not been started")
        observation = self.world.execute(action)
        done = bool(self.world.task_completed())
        # Declaring completion is not an evaluator success signal.
        return EnvState(
            f"{self.context}\n\nExecution output:\n{observation}", [], 0.0, done, False,
            goal=self.world.task.instruction,
        )

    def finalize(self) -> dict[str, Any]:
        if self.world is None:
            raise RuntimeError("Environment episode has not been started")
        tracker = self.world.evaluate()
        # Evaluation details are recorded after the attempt, never supplied to the actor.
        return {
            "success": bool(tracker.success),
            "num_tests": tracker.num_tests,
            "pass_count": tracker.pass_count,
            "fail_count": tracker.fail_count,
            "report": tracker.to_dict(),
        }

    def skip(self) -> None:
        # AppWorld loads task IDs directly, rather than advancing a shuffled iterator.
        pass

    def close(self) -> None:
        if self.world is not None:
            world, self.world = self.world, None
            world.close()
