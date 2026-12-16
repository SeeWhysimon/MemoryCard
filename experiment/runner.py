from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any

from environment.alfworld import extract_goal
from environment.factory import benchmark_name, create_environment
from environment.taskset import load_taskset
from memory import AgentMemory, MemoryUpdate
from memory.registry import create_task_memories
from memory.memorycard.traces import logged_step
from react import ReActAgent
from record.metrics import read_jsonl
from record.store import RunStore

from .llm import DeepSeekClient, LLMResult
from .clock import elapsed_time
from .utils import read_json, seed_everything, sha256_file
from .protocol import schedule, task_group


def _usage(results: list[LLMResult]) -> dict[str, Any]:
    costs = [result.cost_usd for result in results]
    return {
        "prompt_tokens": sum(result.prompt_tokens for result in results),
        "completion_tokens": sum(result.completion_tokens for result in results),
        "total_tokens": sum(result.prompt_tokens + result.completion_tokens for result in results),
        "api_calls": sum(result.api_calls for result in results),
        "cache_hits": sum(bool(result.cache_hit) for result in results),
        "total_cost_usd": sum(float(value) for value in costs) if all(v is not None for v in costs) else None,
    }


def _episode_row(
    store: RunStore,
    episode_id: int,
    trial: int,
    task: dict[str, Any],
    success: bool,
    terminal_reason: str,
    steps: list[dict[str, Any]],
    model_results: list[LLMResult],
    elapsed_ms: int,
    episode_attempt: int,
    reflection: str | None = None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "run_id": store.run_id,
        "episode_id": episode_id,
        "trial": trial,
        "episode_attempt": episode_attempt,
        "task_id": task["task_id"],
        "phase": task.get("phase", "online"),
        "group_id": (task_group(task, "appworld")
                     if getattr(store, "config", {}).get("benchmark", {}).get("name") == "appworld"
                     else task.get("group_id") or task.get("scenario_id") or task.get("task_type")),
        "success": success,
        "terminal_reason": terminal_reason,
        "steps": len(steps),
        "invalid_actions": sum(bool(row["invalid_action"]) for row in steps),
        "action_attempts": sum(not row["api_error"] for row in steps),
        **_usage(model_results),
        "elapsed_ms": elapsed_ms,
        "reflection": reflection,
        "error": error,
    }


def _record_memory_update(store: RunStore, memory: AgentMemory, update: MemoryUpdate,
                          model_results: list[LLMResult], task_id: str, episode_id: int,
                          trial: int, episode_attempt: int, operation: str) -> None:
    results = update.results()
    model_results.extend(results)
    snapshot = getattr(memory, "snapshot", None)
    state = update.state
    if state is None and update.content and callable(snapshot):
        state = snapshot()
    if not results and update.state is None and update.error is None and update.retrieval is None:
        return
    for index, result in enumerate(results or (None,)):
        last = index == max(0, len(results) - 1)
        diagnostic = update.call_metadata[index] if index < len(update.call_metadata) else None
        store.append_reflection({
            "run_id": store.run_id, "episode_id": episode_id, "trial": trial,
            "episode_attempt": episode_attempt, "task_id": task_id,
            "memory_strategy": memory.strategy, "operation": operation,
            "content": update.content if last else None,
            "memory_state": state if last else None,
            "memory_scope": memory.scope,
            "error": (update.error if last else None) or getattr(result, "error", None)
                     or (diagnostic or {}).get("validation_error"),
            "distillation": diagnostic,
            "retrieval": update.retrieval if last else None,
            "raw_response": getattr(result, "text", None),
            "finish_reason": getattr(result, "finish_reason", None),
            "prompt_tokens": getattr(result, "prompt_tokens", 0),
            "completion_tokens": getattr(result, "completion_tokens", 0),
            "api_calls": getattr(result, "api_calls", 0),
            "cost_usd": getattr(result, "cost_usd", 0.0),
            "response_model": getattr(result, "response_model", None),
            "system_fingerprint": getattr(result, "system_fingerprint", None),
        })


def run_episode(
    config: dict[str, Any],
    store: RunStore,
    environment: Any,
    llm: Any,
    memory: AgentMemory,
    task: dict[str, Any],
    episode_id: int,
    trial: int = 1,
) -> dict[str, Any]:
    """Run one attempt while keeping Actor, Memory, Record, and environment separate."""

    started = elapsed_time()
    state = environment.start(task)
    goal = getattr(state, "goal", None) or extract_goal(state.observation)
    memory.begin_attempt()
    actor = ReActAgent(
        llm,
        max_history_chars=int(config.get("react", {}).get("max_history_chars", 12_000)),
        benchmark=benchmark_name(config),
        policy=config.get("react", {}).get("policy"),
    )
    actor.begin_attempt(goal)
    episode_attempt = store.next_attempt(task["task_id"])
    step_rows: list[dict[str, Any]] = []
    model_results: list[LLMResult] = []
    preparation = memory.prepare_attempt(task["task_id"], goal, llm)
    _record_memory_update(store, memory, preparation, model_results, task["task_id"],
                          episode_id, trial, episode_attempt, "retrieval")
    terminal_reason = "max_steps"
    success = False
    previous_score = 0.0
    error_signatures: list[str] = []

    for step_number in range(1, int(config["evaluation"]["max_steps"]) + 1):
        if elapsed_time() - started > float(config["evaluation"]["episode_timeout_sec"]):
            terminal_reason = "episode_timeout"
            break
        memory_before = memory.read()
        observation_before = state.observation
        actions_before = list(state.admissible_actions)
        decision = actor.decide(observation_before, actions_before, memory_before)
        result = decision.llm_result
        model_results.append(result)
        parsed = decision.parsed
        selected = decision.selected_action
        action_valid = selected is not None and result.error is None
        error = result.error or parsed.error
        invalid_action = result.error is None and not action_valid
        environment_error: str | None = None
        if action_valid:
            try:
                state = environment.step(selected)
                step_reward = state.reward - previous_score
                previous_score = state.reward
            except Exception as exc:
                environment_error = f"{type(exc).__name__}: {exc}"
                error = environment_error
                step_reward = 0.0
        else:
            selected = parsed.action
            error = error or "invalid_action_not_admissible"
            step_reward = 0.0

        action_for_history = selected or "<unparsed>"
        memory.observe(action_for_history, state.observation, error)
        if action_valid:
            history_observation = state.observation
        else:
            history_observation = (
                f"Action was not executed: {error}. "
                f"Current observation remains:\n{state.observation}"
            )
        actor.observe(parsed.thought, action_for_history, history_observation)
        memory_after = memory.read()
        row = {
            "run_id": store.run_id,
            "episode_id": episode_id,
            "trial": trial,
            "episode_attempt": episode_attempt,
            "task_id": task["task_id"],
            "step": step_number,
            "goal": goal,
            "action": selected,
            "action_valid": action_valid,
            "invalid_action": invalid_action,
            "admissible_actions": actions_before,
            "observation_before": observation_before,
            "observation": state.observation,
            "reward": step_reward,
            "score": state.reward,
            "done": state.done if action_valid else False,
            "memory_strategy": memory.strategy,
            "memory": memory_after,
            "memory_before": memory_before,
            "memory_after": memory_after,
            "memory_used": memory_before,
            "prompt_tokens": result.prompt_tokens,
            "completion_tokens": result.completion_tokens,
            "tokens": result.prompt_tokens + result.completion_tokens,
            "prompt_cache_hit_tokens": result.prompt_cache_hit_tokens,
            "prompt_cache_miss_tokens": result.prompt_cache_miss_tokens,
            "api_calls": result.api_calls,
            "cache_hit": result.cache_hit,
            "latency_ms": result.latency_ms,
            "cost_usd": result.cost_usd,
            "response_model": result.response_model,
            "system_fingerprint": result.system_fingerprint,
            "api_error": result.error is not None,
            "environment_error": environment_error is not None,
            "error": error,
        }
        store.append_step(logged_step(row))
        step_rows.append(row)
        if invalid_action:
            error_signatures.append(hashlib.sha256(
                f"invalid|{action_for_history}|{error}".encode("utf-8")
            ).hexdigest())

        if result.error:
            terminal_reason = "api_error"
            break
        if environment_error:
            terminal_reason = "environment_error"
            break
        if action_valid and state.done:
            success = state.won
            terminal_reason = "success" if success else "environment_done_without_win"
            break
    evaluation = None
    evaluation_error = None
    finalize = getattr(environment, "finalize", None)
    if callable(finalize) and terminal_reason not in {"api_error", "environment_error", "episode_timeout"}:
        try:
            evaluation = finalize()
            success = bool(evaluation["success"])
            if success:
                terminal_reason = "success"
        except Exception as exc:
            success = False
            terminal_reason = "evaluation_error"
            evaluation_error = f"{type(exc).__name__}: {exc}"

    episode = _episode_row(
        store=store,
        episode_id=episode_id,
        trial=trial,
        task=task,
        success=success,
        terminal_reason=terminal_reason,
        steps=step_rows,
        model_results=model_results,
        elapsed_ms=round((elapsed_time() - started) * 1000),
        episode_attempt=episode_attempt,
        reflection=None,
        error=evaluation_error,
    )
    if callable(finalize):
        episode["evaluation"] = {"success": success} if evaluation is not None else None
    elif benchmark_name(config) == "alfworld":
        # ALFWorld reports its official binary outcome through done/won, without a separate evaluator.
        episode["evaluation"] = {"success": success}
    injected = sum(bool(row["memory_used"]) for row in step_rows)
    episode.update(memory_scope=memory.scope, learning_enabled=False, error_signatures=error_signatures)
    episode["memory_usage"] = {"used": bool(injected), "steps_with_memory": injected,
                               "cross_task_used": bool(injected)}
    return episode


def _run_attempt(config, store, environment, llm, memory, task, episode_id, trial):
    try:
        return run_episode(config, store, environment, llm, memory, task, episode_id, trial)
    except Exception as exc:
        logger = getattr(store, "logger", logging.getLogger(__name__))
        logger.exception("attempt failed task_id=%s trial=%d", task["task_id"], trial)
        return _episode_row(store, episode_id, trial, task, False, "runner_exception",
                            [], [], 0, store.next_attempt(task["task_id"]),
                            error=f"{type(exc).__name__}: {exc}")


def run_experiment(
    config_path: Path | None,
    smoke: bool = False,
    resume_dir: Path | None = None,
    task_ids: list[str] | None = None,
    selection_mode: str | None = None,
    config_overrides: dict[str, Any] | None = None,
) -> Path:
    from .config import load_config, override_config

    if resume_dir:
        if config_overrides:
            raise ValueError("Cannot change configuration while resuming a run")
        store = RunStore.resume(resume_dir)
        config = store.config
        manifest = read_json(store.run_dir / "manifest.json")
        tasks, task_file = load_taskset(config, task_ids=list(manifest["task_ids"]))
        if manifest["task_file_sha256"] != hashlib.sha256(task_file.read_bytes()).hexdigest():
            raise RuntimeError("Task file changed since this run started; refusing an unsafe resume")
    else:
        if config_path is None:
            raise ValueError("config_path is required for a new run")
        config, source_config = load_config(config_path)
        overrides = dict(config_overrides or {})
        if overrides:
            config = override_config(config, overrides)
        tasks, task_file = load_taskset(config, smoke=smoke, task_ids=task_ids)
        mode = selection_mode or ("smoke" if smoke else "tasks" if task_ids else "full")
        store = RunStore.create(config, source_config, task_file, tasks, selection_mode=mode)

    from .parallel import recover_merge, run_parallel_trial

    workers = config["evaluation"].get("workers", 1)
    if (workers > 1 or config["memory"]["strategy"] == "memorycard") and config["memory"].get("seed_file"):
        seed = store.run_dir / "memory.seed.json"
        if resume_dir and sha256_file(seed) != manifest["memory_seed"]["sha256"]:
            raise ValueError("Run memory seed snapshot changed")
        config = {**config, "memory": {**config["memory"], "seed_file": str(seed)}}
    if resume_dir and workers > 1:
        recover_merge(store)
    memories = None
    llm = None

    solved = store.successful_task_ids()
    attempted = store.attempted_pairs()
    episode_id = len(read_jsonl(store.episodes_path))
    max_trials = int(config["evaluation"].get("max_trials", 1))
    store.logger.info(
        "run=%s tasks=%d solved=%d max_trials=%d memory=%s",
        store.run_id,
        len(tasks),
        len(solved),
        max_trials,
        config["memory"]["strategy"],
    )

    plan = list(schedule(tasks, config))
    seed_everything(int(config["general"]["random_seed"]))

    for phase, trial, phase_tasks in plan:
        pending = [task for task in phase_tasks if task["task_id"] not in solved
                   and (task["task_id"], trial) not in attempted]
        if not pending:
            continue
        if workers > 1 and len(tasks) > 1:
            for episode in run_parallel_trial(config, store, pending, phase, trial, episode_id, workers):
                if episode["success"]:
                    solved.add(episode["task_id"])
                attempted.add((episode["task_id"], trial))
                episode_id += 1
            store.write_summary()
            continue
        if memories is None:
            memories = create_task_memories(config, tasks, store)
            runtime = next(iter(memories.values()))
            runtime.validate_runtime()
            runtime.initialize_runtime()
            llm = DeepSeekClient(config)
        environment = create_environment(config, phase_tasks, store.run_id, trial)
        store.logger.info("phase=%s trial=%d", phase, trial)
        try:
            for task in phase_tasks:
                task_id = task["task_id"]
                if task_id in solved or (task_id, trial) in attempted:
                    environment.skip()
                    continue
                episode = _run_attempt(config, store, environment, llm, memories[task_id],
                                       task, episode_id, trial)
                store.append_episode(episode)
                attempted.add((task_id, trial))
                episode_id += 1
                if episode["success"]:
                    solved.add(task_id)
                store.logger.info(
                    "trial=%d task=%s success=%s steps=%d reason=%s",
                    trial,
                    task_id,
                    episode["success"],
                    episode["steps"],
                    episode["terminal_reason"],
                )
                store.write_summary()
        finally:
            environment.close()

    summary = store.write_summary()
    store.append_global_index(summary)
    store.mark_completed()
    store.logger.info("completed metrics=%s", summary["metrics"])
    for handler in list(store.logger.handlers):
        store.logger.removeHandler(handler)
        handler.close()
    return store.run_dir
