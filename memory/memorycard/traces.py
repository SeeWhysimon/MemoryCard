"""Check run provenance and expose only anonymized, paired public transitions."""
from itertools import groupby
import random
import re

from environment.factory import benchmark_name
from experiment.config import canonical_json, validate_config
from experiment.utils import read_json, sha256_file, sha256_text
from policies.prompts import render
from record.metrics import iter_jsonl

SECRET = re.compile(
    r"""(?i)(\b(?:password|passcode|api[_-]?key|(?:access_|refresh_)?token|authorization|secret)\b["']?\s*[:=]\s*)"""
    r"""(?:"[^"]*"|'[^']*'|(?:Bearer\s+)?[^\s,;)}]+)""")
IDENTITY = re.compile(
    r"(?i)\b[\w.+-]+@[\w.-]+\.\w+\b|(?<!\w)\+?\d[\d ()-]{7,}\d(?!\w)"
    r"|\b[0-9a-f]{8}-[0-9a-f-]{27,}\b")
FIELD = re.compile(r"""(?i)(\b(?:first_name|last_name|[a-z_]+_id|id)\b["']?\s*[:=]\s*)["']?([\w.-]+)["']?""")


def sanitize(text, task):
    def alias(value):
        return "<ref_" + sha256_text(task + "|" + value)[:12] + ">"

    text = SECRET.sub(r"\1<removed>", text)
    text = re.sub(r"(?i)\bBearer\s+[\w./+=-]+|\beyJ[\w-]+\.[\w-]+\.[\w-]+", "<removed>", text)
    text = IDENTITY.sub(lambda m: alias(m[0]), text)
    return FIELD.sub(lambda m: m[1] + alias(m[2]), text)


def logged_step(row):
    clean = {k: v for k, v in row.items() if k not in ("thought", "raw_response")}
    for key in ("goal", "action", "observation", "observation_before", "error"):
        if clean.get(key):
            clean[key] = sanitize(clean[key], row["task_id"])
    return clean


def check_runs(paths, benchmark):
    reference = None
    for policy, path in paths.items():
        done = read_json(path / "completed.json")
        for name in ("manifest.json", "config.resolved.json", "steps.jsonl", "episodes.jsonl"):
            if done["files"][name] != sha256_file(path / name):
                raise ValueError(f"Changed collection file {path / name}")
        config = read_json(path / "config.resolved.json")
        validate_config(config)
        manifest = read_json(path / "manifest.json")
        if (done["status"] != "complete" or benchmark_name(config) != benchmark
                or config["react"]["policy"] != policy or config["evaluation"]["split"] != "train"
                or manifest["actor_prompt_sha256"] != sha256_text(render(benchmark, policy))
                or manifest["task_file_sha256"] != sha256_file(path / "tasks.snapshot.json")):
            raise ValueError(f"Wrong source or prompt for {policy}")
        signature = (manifest["task_file_sha256"], manifest["task_ids"], config["model"],
                     config["evaluation"], config["general"], config["dataset"], config.get("env"),
                     config["react"]["max_history_chars"],
                     manifest["collection_code_sha256"])
        if reference is not None and signature != reference:
            raise ValueError("D/P/V need identical tasks, environment, model and budgets")
        reference = signature
    return reference[1]


INFRASTRUCTURE = {"api_error", "environment_error", "evaluation_error", "episode_timeout", "runner_exception"}


def episodes(path):
    groups = groupby(iter_jsonl(path / "steps.jsonl"), key=lambda row: row["episode_id"])
    eid, steps = next(groups, (None, []))
    for row in iter_jsonl(path / "episodes.jsonl"):
        if row["terminal_reason"] in INFRASTRUCTURE:
            if eid == row["episode_id"]:
                eid, steps = next(groups, (None, []))
            yield row, []
            continue
        # Discard orphaned partial attempts after a resumed run.
        steps = [s for s in steps if s["episode_attempt"] == row["episode_attempt"]]
        if len(steps) > row["steps"] > 0 and steps[-row["steps"]]["step"] == 1:
            steps = steps[-row["steps"]:]
        if (eid != row["episode_id"] or not steps or len(steps) != row["steps"]
                or type(row["success"]) is not bool or (row.get("evaluation") or {}).get("success") != row["success"]
                or any(s["step"] != i or s["task_id"] != row["task_id"] or s["memory_used"]
                       or s["cache_hit"] for i, s in enumerate(steps, 1))):
            raise ValueError(f"Invalid trajectory for {row['task_id']}")
        yield row, steps
        eid, steps = next(groups, (None, []))
    if eid is not None:
        raise ValueError("Extra step records")


def paired_tasks(paths, benchmark):
    if set(paths) != set("DPV"):
        raise ValueError("Need exactly D/P/V")
    task_ids = check_runs(paths, benchmark)
    streams = {p: episodes(paths[p]) for p in "DPV"}
    for task in task_ids:
        order = list("DPV")
        random.Random(sha256_text(task)).shuffle(order)
        labels = dict(zip("ABC", order))
        runs, initial, models, errors = {}, set(), set(), {}
        for label, policy in labels.items():
            pair = next(streams[policy], None)
            if not pair or pair[0]["task_id"] != task:
                raise ValueError(f"Missing or misordered {policy} task {task}")
            episode, steps = pair
            if episode["terminal_reason"] in INFRASTRUCTURE:
                errors[label] = episode["terminal_reason"]
                continue
            goal = steps[0]["goal"]
            start = steps[0]["observation_before"]
            initial.add(canonical_json([goal, start, sorted(steps[0]["admissible_actions"])]))
            models.update(s["response_model"] for s in steps if s.get("response_model"))
            public = []
            for step in steps:
                effect = step["observation"].removeprefix(start + "\n\nExecution output:\n")
                # Bound verbose API documentation without deleting source step numbers.
                if len(effect) > 1800:
                    effect = effect[:900] + "\n[output truncated]\n" + effect[-900:]
                public.append({"step": step["step"], "action": step["action"], "valid": step["action_valid"],
                               "effect": effect, "error": step["error"], "tokens": step["tokens"],
                               "choices": len(step["admissible_actions"]) if benchmark == "alfworld" else None})
            runs[label] = {"success": episode["success"], "steps": public}
        if errors:
            yield task, labels, {"skip": errors}
            continue
        if len(initial) != 1 or len(models) > 1:
            raise ValueError(f"Different initial state or response model for {task}")
        yield task, labels, {"benchmark": benchmark, "goal": goal, "initial": start, "runs": runs}
    if any(next(stream, None) is not None for stream in streams.values()):
        raise ValueError("Unexpected extra episodes")
