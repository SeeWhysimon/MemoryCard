from __future__ import annotations

import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys

from experiment.runner import run_experiment


DEFAULT_CONFIG = Path("configs/experiments/alfworld_memorycard_eval.yaml")


def _task_ids(values: list[str] | None) -> list[str]:
    result: list[str] = []
    for value in values or []:
        result.extend(item.strip() for item in value.split(",") if item.strip())
    return result


def parse_args(argv: list[str] | None = None, default_config: Path = DEFAULT_CONFIG) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ReAct experiments in smoke, selected-task, or full mode"
    )
    parser.add_argument("mode", nargs="?", choices=("smoke", "tasks", "full"))
    parser.add_argument("--config", type=Path, default=default_config, help="Experiment YAML")
    parser.add_argument(
        "--task-id",
        action="append",
        help="Task ID for tasks mode; repeat the flag or use a comma-separated list",
    )
    parser.add_argument("--resume", type=Path, help="Resume a run; mode/config/task selection are restored")
    parser.add_argument("--split", help="Benchmark split; selects data/tasks/<benchmark>_<split>.json")
    parser.add_argument("--task-file", help="Use a specific task catalog")
    parser.add_argument("--max-steps", type=int, help="Actor and environment step budget per attempt")
    parser.add_argument("--workers", type=int, help="Override evaluation.workers (1 when absent from YAML)")
    parser.add_argument("--seed-file", help="Load an exported memory checkpoint")
    args = parser.parse_args(argv)
    ids = _task_ids(args.task_id)
    if args.resume:
        if args.mode or args.task_id or args.config != default_config or any(
            value is not None for value in (args.split, args.task_file, args.max_steps,
                                            args.workers, args.seed_file)
        ):
            parser.error("--resume cannot be combined with mode or configuration overrides")
        args.task_ids = []
        return args
    if args.mode is None:
        parser.error("mode is required for a new run: smoke, tasks, or full")
    if args.mode == "tasks" and not ids:
        parser.error("tasks mode requires at least one --task-id")
    if args.mode != "tasks" and ids:
        parser.error("--task-id is only valid in tasks mode")
    args.task_ids = ids
    return args


def main(default_config: Path = DEFAULT_CONFIG) -> None:
    args = parse_args(default_config=default_config)
    if args.resume:
        with redirect_stdout(sys.stderr):
            run_dir = run_experiment(None, resume_dir=args.resume)
    else:
        evaluation = {key: value for key, value in {
            "split": args.split, "task_file": args.task_file,
            "workers": args.workers, "max_steps": args.max_steps,
        }.items() if value is not None}
        memory = {}
        if args.seed_file is not None:
            memory["seed_file"] = args.seed_file
        with redirect_stdout(sys.stderr):
            run_dir = run_experiment(
                config_path=args.config,
                smoke=args.mode == "smoke",
                task_ids=args.task_ids or None,
                selection_mode=args.mode,
                config_overrides={"evaluation": evaluation, "memory": memory},
            )
    print(run_dir)


if __name__ == "__main__":
    main()
