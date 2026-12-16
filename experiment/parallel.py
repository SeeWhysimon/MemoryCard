"""Run independent tasks in isolated environments, committing each trial in catalog order."""
from __future__ import annotations

import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

from environment.factory import create_environment
from memory.registry import create_task_memories
from record.store import RunStore

from .llm import DeepSeekClient
from .runner import _run_attempt
from .utils import atomic_write_json, read_json, seed_everything


class _AttemptBuffer:
    """The portion of RunStore used by an episode, private to a single attempt."""

    def __init__(self, store: RunStore, attempt: int) -> None:
        self.config = store.config
        self.run_id = store.run_id
        self.attempt = attempt
        self.steps: list[dict] = []
        self.reflections: list[dict] = []

    def next_attempt(self, task_id: str) -> int:
        return self.attempt

    def append_step(self, row: dict) -> None:
        self.steps.append(row)

    def append_reflection(self, row: dict) -> None:
        self.reflections.append(row)


def _run_shard(config: dict, run_dir: Path, phase: str, trial: int, shard: int,
               jobs: list[tuple[int, dict, Path]]) -> None:
    # The CLI reserves stdout for the final run path, including under spawn.
    with redirect_stdout(sys.stderr):
        store = RunStore(run_dir, config)
        seed_everything(int(config["general"]["random_seed"]))
        tasks = [task for _, task, _ in jobs]
        memories = create_task_memories(config, tasks, store)
        runtime = next(iter(memories.values()))
        runtime.validate_runtime()
        runtime.initialize_runtime()
        llm = DeepSeekClient(config)
        environment = create_environment(config, tasks, f"{store.run_id}/worker-{shard}", trial)
        try:
            for episode_id, task, path in jobs:
                # The schedule visits an unsolved task once in each preceding trial.
                buffer = _AttemptBuffer(store, trial)
                episode = _run_attempt(config, buffer, environment, llm, memories[task["task_id"]],
                                       task, episode_id, trial)
                atomic_write_json(path, {"episode": episode, "steps": buffer.steps,
                                         "reflections": buffer.reflections})
                print(f"trial={trial} task={task['task_id']} reason={episode['terminal_reason']}", flush=True)
        finally:
            environment.close()


def _record_files(store: RunStore) -> tuple[Path, ...]:
    return (store.steps_path, store.reflections_path, store.episodes_path)


def recover_merge(store: RunStore) -> None:
    """Roll back an interrupted multi-file append before reading any run records."""
    journal = store.run_dir / "parallel-merge.json"
    if journal.exists():
        sizes = read_json(journal)
        for path in _record_files(store):
            if path.exists():
                with path.open("r+b") as handle:
                    handle.truncate(sizes[path.name])
        journal.unlink()


def run_parallel_trial(config: dict, store: RunStore, tasks: list[dict], phase: str, trial: int,
                       first_id: int, workers: int) -> list[dict[str, Any]]:
    stage = store.run_dir / "pending-attempts"
    jobs = [(index, task, stage / f"{index}.json")
            for index, task in enumerate(tasks, first_id)]
    missing = [job for job in jobs if not job[2].exists()]
    count = min(workers, len(missing))
    store.logger.info("phase=%s trial=%d tasks=%d workers=%d staged=%d",
                      phase, trial, len(jobs), count, len(jobs) - len(missing))
    if count:
        with ProcessPoolExecutor(count, mp_context=multiprocessing.get_context("spawn")) as pool:
            futures = [pool.submit(_run_shard, config, store.run_dir, phase, trial, i,
                                   missing[i::count]) for i in range(count)]
            for future in futures:
                future.result()

    # Workers have stopped reading the preceding trial. Only the coordinator writes
    # the canonical files. Staged attempts survive interruption until commit.
    journal = store.run_dir / "parallel-merge.json"
    atomic_write_json(journal, {p.name: p.stat().st_size if p.exists() else 0
                                for p in _record_files(store)})
    episodes = []
    for index, task, path in jobs:
        record = read_json(path)
        episode = record["episode"]
        if (episode["run_id"], episode["episode_id"], episode["task_id"], episode["trial"]) != (
                store.run_id, index, task["task_id"], trial):
            raise ValueError(f"Staged attempt differs from the restored schedule: {path}")
        for step in record["steps"]:
            store.append_step(step)
        for reflection in record["reflections"]:
            store.append_reflection(reflection)
        store.append_episode(episode)
        episodes.append(episode)
    journal.unlink()
    for _, _, path in jobs:
        path.unlink()
    return episodes
