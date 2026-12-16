"""Distil completed D/P/V runs into a benchmark-specific frozen seed."""
import argparse
from pathlib import Path

from experiment.config import canonical_json
from experiment.llm import DeepSeekClient
from experiment.utils import atomic_write_json, read_json, sha256_file, sha256_text
from memory.memorycard.builder import build_task
from memory.memorycard.schema import Bank
from memory.memorycard.traces import paired_tasks


def build(paths, benchmark, output, client):
    if output.exists():
        raise FileExistsError(f"Use a new output path: {output}")
    work = output.parent / (output.stem + ".work")
    checkpoint = work / "checkpoint.json"
    fingerprint = sha256_text(canonical_json({
        "benchmark": benchmark, "sources": {p: sha256_file(d / "completed.json") for p, d in paths.items()},
        "code": {p.name: sha256_file(p) for p in (Path(__file__).parent / "memory/memorycard").glob("*.py")}}))
    bank = Bank(benchmark=benchmark, split="train", cards=[])
    offset = 0
    skipped = 0
    if checkpoint.exists():
        state = read_json(checkpoint)
        if state["fingerprint"] != fingerprint:
            raise ValueError("Inputs or builder changed. Choose a new output path")
        offset = state["completed"]
        skipped = state["skipped"]
        bank = Bank.model_validate(state["bank"])
    for index, (task, labels, payload) in enumerate(paired_tasks(paths, benchmark), 1):
        if index <= offset:
            continue
        audit = build_task(client, task, labels, payload, bank.cards)
        skipped += int("skip" in audit)
        atomic_write_json(work / f"{index:06}.json", audit)
        atomic_write_json(checkpoint, {"fingerprint": fingerprint, "completed": index,
                                       "skipped": skipped, "bank": bank.model_dump()})
        print(f"{index} {task}: {len(bank.cards)} cards, {skipped} skipped", flush=True)
    if not bank.cards:
        raise ValueError(f"No supported cards. Inspect {work}")
    atomic_write_json(output, bank.model_dump())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=["alfworld", "appworld"])
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = Path("data/memorycard") / args.benchmark
    paths = {p: Path(d) for p, d in read_json(args.runs or root / "runs.json").items()}
    if set(paths) != set("DPV"):
        parser.error("Supply three completed D/P/V run directories")
    client = DeepSeekClient(read_json(paths["D"] / "config.resolved.json")).for_memory(
        {"llm_max_tokens": 4096, "llm_temperature": 0})
    build(paths, args.benchmark, args.output or root / "bank.json", client)


if __name__ == "__main__":
    main()
