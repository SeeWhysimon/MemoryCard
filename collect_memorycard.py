"""Run independent train passes with the existing experiment runner."""
import argparse
from pathlib import Path
from experiment.runner import run_experiment
from experiment.utils import atomic_write_json, read_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["alfworld", "appworld"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true", help="Reuse completed policies from the index")
    args = parser.parse_args()
    output = args.output or Path("data/memorycard") / args.benchmark / "runs.json"
    if output.exists() and not args.resume:
        parser.error(f"{output} exists, use a new --output")
    paths = read_json(output) if args.resume else {}
    for policy in "DPV":
        if policy in paths:
            directory = Path(paths[policy])
            config = read_json(directory / "config.resolved.json")
            if (not (directory / "completed.json").exists() or config["react"]["policy"] != policy
                    or config["evaluation"]["task_limit"] != args.limit
                    or config["evaluation"].get("workers", 1) != args.workers
                    or config.get("benchmark", {}).get("name", "alfworld") != args.benchmark):
                parser.error(f"Existing {policy} run has incompatible settings or is incomplete")
            continue
        path = run_experiment(
            Path(f"configs/experiments/{args.benchmark}_memorycard_collect.yaml"),
            config_overrides={"react": {"policy": policy},
                              "experiment": {"name": f"{args.benchmark}_memorycard_{policy}"},
                              "evaluation": {"task_limit": args.limit, "workers": args.workers}})
        paths[policy] = str(path.resolve())
        atomic_write_json(output, paths)
        print(policy, path, flush=True)


if __name__ == "__main__":
    main()
