from __future__ import annotations

import argparse
from pathlib import Path

from environment.taskset import prepare_taskset
from experiment.config import load_config, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create an immutable benchmark task catalog")
    parser.add_argument("--config", type=Path, default=Path("configs/experiments/alfworld_memorycard_collect.yaml"))
    parser.add_argument("--split", help="Benchmark split; defaults to evaluation.split")
    parser.add_argument("--output", type=Path, help="Defaults to evaluation.task_file in the config")
    parser.add_argument("--limit", type=int, help="Optional fixed task count; omit for the full split")
    parser.add_argument("--force", action="store_true", help="Replace a populated task catalog")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config, _ = load_config(args.config)
    if args.split is not None:
        config["evaluation"].update(split=args.split, task_file=f"data/tasks/{config['benchmark']['name']}_{args.split}.json")
    output = resolve_project_path(args.output or config["evaluation"]["task_file"])
    payload = prepare_taskset(config, output, args.limit, args.force)
    print(f"wrote {len(payload['tasks'])} fixed tasks to {output}")


if __name__ == "__main__":
    main()
