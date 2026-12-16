from __future__ import annotations

import copy
import re
import signal
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from experiment.utils import first_item

from .taskset import split_root


@dataclass
class EnvState:
    observation: str
    admissible_actions: list[str]
    reward: float
    done: bool
    won: bool
    goal: str | None = None


def extract_goal(observation: str) -> str:
    match = re.search(r"Your task is to:\s*(.+?)(?:\n|$)", observation, re.IGNORECASE)
    if not match:
        raise ValueError(
            f"Could not extract ALFWorld goal from initial observation: {observation!r}"
        )
    return match.group(1).strip()


class AlfworldTextEnvironment:
    """Runs the fixed catalog through one official ALFWorld TextWorld registration."""

    def __init__(self, config: dict[str, Any], tasks: list[dict[str, Any]]) -> None:
        try:
            from alfworld.agents.environment import get_environment
        except ImportError as exc:
            raise RuntimeError("ALFWorld is not installed. See README.md setup instructions.") from exc
        self.config = copy.deepcopy(config)
        self.root = split_root(config)
        # ALFWorld's dagger/train branch attaches an expert; ReAct learns only from its own actions.
        self.config["general"]["training_method"] = "dqn"
        self.config.setdefault("rl", {}).setdefault("training", {})["max_nb_steps_per_episode"] = int(
            config["evaluation"]["max_steps"]
        )
        env_class = get_environment(self.config["env"]["type"])
        self.backend = env_class(self.config, train_eval=self.config["evaluation"]["split"])
        desired_paths = [self._task_path(task) for task in tasks]
        self.backend.game_files = self._invert_textworld_shuffle(desired_paths)
        self.backend.num_games = len(desired_paths)
        self.active = self.backend.init_env(batch_size=1)
        self.active.seed(int(self.config["general"]["random_seed"]))

    def _task_path(self, task: dict[str, Any]) -> Path:
        game_path = (self.root / Path(task["game_file"])).resolve()
        if self.root not in game_path.parents or not game_path.exists():
            raise FileNotFoundError(f"Fixed task game file not found under split root: {game_path}")
        return game_path

    def _invert_textworld_shuffle(self, desired_paths: list[Path]) -> list[str]:
        """Arrange registration input so TextWorld's seeded first cycle matches the catalog."""
        import numpy as np

        permutation = list(range(len(desired_paths)))
        rng = np.random.RandomState(int(self.config["general"]["random_seed"]))
        rng.shuffle(permutation)
        registration: list[Path | None] = [None] * len(desired_paths)
        for output_index, input_index in enumerate(permutation):
            registration[input_index] = desired_paths[output_index]
        return [str(path) for path in registration if path is not None]

    def start(self, task: dict[str, Any]) -> EnvState:
        observations, infos = self.active.reset()
        actual_path = Path(str(first_item(infos.get("extra.gamefile"), ""))).resolve()
        expected_path = self._task_path(task)
        if actual_path != expected_path:
            raise RuntimeError(
                f"TextWorld task order mismatch: expected {expected_path}, got {actual_path}"
            )
        return self._state(observations, [0.0], [False], infos)

    def skip(self) -> None:
        """Advance over one completed task during resume without loading the game."""
        self.active.skip(1)

    def step(self, action: str) -> EnvState:
        if self.active is None:
            raise RuntimeError("Environment episode has not been started")
        timeout = float(self.config["evaluation"]["environment_step_timeout_sec"])
        previous_handler = signal.getsignal(signal.SIGALRM)

        def raise_timeout(signum: int, frame: Any) -> None:
            raise TimeoutError(f"ALFWorld step exceeded {timeout} seconds")

        signal.signal(signal.SIGALRM, raise_timeout)
        signal.setitimer(signal.ITIMER_REAL, timeout)
        try:
            observations, rewards, dones, infos = self.active.step([action])
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            signal.signal(signal.SIGALRM, previous_handler)
        return self._state(observations, rewards, dones, infos)

    @staticmethod
    def _state(observations: Any, rewards: Any, dones: Any, infos: dict[str, Any]) -> EnvState:
        actions = first_item(infos.get("admissible_commands"), []) or []
        won = bool(first_item(infos.get("won"), False))
        return EnvState(
            observation=str(first_item(observations, "")),
            admissible_actions=[str(item) for item in actions],
            reward=float(first_item(rewards, 0.0) or 0.0),
            done=bool(first_item(dones, False)),
            won=won,
        )

    def close(self) -> None:
        close = getattr(self.active, "close", None)
        if callable(close):
            close()
