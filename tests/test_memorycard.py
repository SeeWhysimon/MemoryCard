"""Offline integration tests. Only model responses and game engines are simulated."""
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import pytest

from build_memorycard import build
from environment.alfworld import EnvState
from experiment import runner
from experiment.config import load_config, override_config, ConfigError
from experiment.llm import LLMResult
from experiment.utils import read_json
from memory.memorycard.builder import apply_edit, verify
from memory.memorycard.runtime import MemoryCard
from memory.memorycard.schema import Candidate, Edit, Source
from memory.memorycard.traces import paired_tasks, sanitize
from record.metrics import read_jsonl


def proposal(kind="function"):
    rule = dict(type=kind, title="Place two bottles", trigger="Two bottles requested",
                completion="Both IDs confirmed", exceptions=["Skip delivered items"])
    if kind == "function":
        rule.update(action="Place the held bottle", parameters=["destination"],
                    preconditions=["Holding a bottle"])
    else:
        rule.update(procedure=["Check inventory", "Place the held bottle"])
    return Candidate(rule=rule, subgoal="Place the second bottle", comparable_state="Holding bottle 2",
                     finding="contrast", observed_effect="Only placement succeeded", alternatives=[],
                     evidence=[{"run": label, "step": 1} for label in "ABC"])


class FakeBuilder:
    def complete(self, messages):
        data = json.loads(messages[1]["content"])
        if "runs" in data:
            assert set(data["runs"]) == set("ABC")
            for secret in ("password123", "alice@", "private thought", "policy", "raw_response", "task_id"):
                assert secret not in messages[1]["content"]
            kind = "function" if "Extract only function" in messages[0]["content"] else "skill"
            output = {"candidates": [proposal(kind).model_dump()]}
        else:
            output = {"operation": "ADD", "reason": "New"}
        return LLMResult(json.dumps(output))


class FakeActor:
    def __init__(self, config):
        self.policy = config["react"]["policy"]
        self.app = "appworld" == config.get("benchmark", {}).get("name")

    def complete(self, messages):
        system, user = [m["content"] for m in messages]
        if self.policy == "N":
            assert "Policy " not in system and "Both IDs confirmed" in user
        else:
            assert f"Policy {self.policy}" in system and "Both IDs confirmed" not in user
        action = "take" if self.policy == "D" else "place"
        if self.app:
            action = f"\n```python\n{action}()\n```"
        return LLMResult("Thought: private thought\nAction: " + action, prompt_tokens=12,
                         completion_tokens=8, response_model="mock-model")


class Game:
    def start(self, task):
        return EnvState("alice@example.com password=password123", ["take", "place"], 0, False, False,
                        goal="Place two bottles")

    def step(self, action):
        self.success = action.startswith("place")
        return EnvState("Placed" if self.success else "Failed", [], 0, True, self.success)

    def close(self):
        pass


class App(Game):
    def finalize(self):
        return {"success": self.success}


@pytest.fixture
def run_root():
    # Keep Windows run paths below MAX_PATH, even under long sandbox temp directories.
    with TemporaryDirectory(dir="data", prefix="test-tmp-") as directory:
        yield Path(directory).resolve()


@pytest.mark.parametrize("env", ["alfworld", "appworld"])
def test_pipeline(env, run_root, monkeypatch):
    tmp_path = run_root
    monkeypatch.setattr(runner, "DeepSeekClient", FakeActor)
    monkeypatch.setattr(runner, "create_environment", lambda *args: App() if env == "appworld" else Game())
    options = {"evaluation": {"task_limit": 1}, "record": {"run_root": str(tmp_path)}}
    base = f"configs/experiments/{env}_memorycard_"
    paths = {p: runner.run_experiment(Path(base + "collect.yaml"),
                                     config_overrides={**options, "react": {"policy": p}})
             for p in "DPV"}
    output = tmp_path / "bank.json"
    build(paths, env, output, FakeBuilder())
    assert len(read_json(output)["cards"]) == 2
    evaluation = runner.run_experiment(Path(base + "eval.yaml"), config_overrides={
        **options, "memory": {"seed_file": str(output)}})
    metrics = read_json(evaluation / "summary.json")["metrics"]
    assert metrics["mean_online_tokens"] == 20
    assert metrics["SR" if env == "alfworld" else "TGC"] == 100
    if env == "appworld":
        assert metrics["SGC"] == 100
    assert (evaluation / "memory.seed.json").read_bytes() == output.read_bytes()
    retrieval, = read_jsonl(evaluation / "reflections.jsonl")
    assert len(retrieval["retrieval"]["injected"]) == 2
    runtime = MemoryCard(env)
    runtime.load_seed(output)
    runtime.prepare_attempt("1", "bottles")
    assert "Both IDs" in runtime.read() and "sources" not in runtime.read()
    runtime.prepare_attempt("2", "unrelated")
    assert runtime.read() == ""
    with pytest.raises(ValueError):
        MemoryCard("appworld" if env == "alfworld" else "alfworld").load_seed(output)
    (paths["D"] / "steps.jsonl").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="Changed collection"):
        list(paired_tasks(paths, env))


def test_local_edits():
    cards = []
    candidate = proposal()

    def edit(op, target=None, changes=None, task="1"):
        return apply_edit(cards, candidate, [Source(task=task, policy="P", step=2)], list(cards),
                          Edit(operation=op, target=target, changes=changes or {}, reason="test"), "alfworld")

    key = edit("ADD")
    edit("NOOP")
    edit("ADD")
    assert len(cards) == 1
    edit("PATCH", key, {"completion": "Two items delivered"})
    edit("NARROW", key, {"trigger": "Two bottles requested and one already delivered"})
    edit("MERGE", key, task="2")
    assert len(cards[0].sources) == 2 and cards[0].rule.completion == "Two items delivered"
    assert "already" in cards[0].rule.trigger
    for operation, changes in [("PATCH", {"type": "skill"}), ("NARROW", {"action": "anything"}),
                               ("MERGE", {"sources": []}), ("PATCH", {"action": ""})]:
        with pytest.raises(ValueError):
            edit(operation, key, changes)
    with pytest.raises(ValueError):
        edit("PATCH", "unknown", {"title": "bad"})


def test_citations_and_no_untested_remedy():
    runs = {k: {"steps": [{"valid": True, "action": k}], "success": False} for k in "ABC"}
    candidate = proposal("skill")
    with pytest.raises(ValueError, match="both outcomes"):
        verify(candidate, runs, "skill")
    contract = proposal()
    contract.finding = "contract"
    with pytest.raises(ValueError, match="No tested remedy"):
        verify(contract, runs, "function")
    candidate.finding = "error"
    verify(candidate, runs, "skill")
    candidate.evidence[0].step = 3
    with pytest.raises(ValueError, match="out of range"):
        verify(candidate, runs, "skill")


def test_sanitizer_and_config():
    text = 'token="token-value" password=abc abc@example.org'
    clean = sanitize(text, "task")
    assert "abc" not in clean and "token-value" not in clean
    assert clean == sanitize(text, "task") != sanitize(text, "other")
    config, _ = load_config("configs/experiments/alfworld_memorycard_eval.yaml")
    for override in [{"react": {"policy": "P"}}, {"memory": {"online_learning": True}},
                     {"evaluation": {"max_trials": 2}}, {"evaluation": {"split": "train"}}]:
        with pytest.raises(ConfigError):
            override_config(config, override)


def test_forced_and_infrastructure_do_not_call_model():
    from memory.memorycard.builder import build_task

    labels = dict(zip("ABC", "DPV"))
    runs = {k: {"steps": [{"choices": 1}]} for k in labels}
    assert build_task(None, "1", labels, {"benchmark": "alfworld", "runs": runs}, [])["skip"]
    assert build_task(None, "2", labels, {"skip": {"B": "api_error"}}, [])["usage"] == []


def test_identical_runs_and_single_source_skill():
    candidate = proposal("skill")
    runs = {k: {"steps": [{"valid": True, "action": "place"}], "success": True} for k in "ABC"}
    candidate.finding = "efficiency"
    with pytest.raises(ValueError, match="Identical"):
        verify(candidate, runs, "skill")
    candidate.evidence = candidate.evidence[:1]
    with pytest.raises(ValueError, match="cross-run"):
        verify(candidate, runs, "skill")


def test_ranking_and_whole_card_budget(tmp_path):
    from memory.memorycard.schema import Bank, Card

    source = Source(task="1", policy="P", step=1)
    cards = [Card(id=str(i), rule=proposal().rule, sources=[source]) for i in range(5)]
    cards[4].rule.title = "Deliver clocks"
    seed = tmp_path / "seed.json"
    seed.write_text(Bank(benchmark="alfworld", split="train", cards=cards).model_dump_json(), encoding="utf8")
    runtime = MemoryCard("alfworld")
    runtime.load_seed(seed)
    hit = runtime.prepare_attempt("1", "clocks bottles").retrieval
    assert hit["injected"] == ["4", "0", "1"]
    runtime.max_chars = 10
    assert not runtime.prepare_attempt("2", "clocks").retrieval["injected"]
    assert runtime.read() == ""


def test_scenario_requires_every_variant(tmp_path):
    from experiment.utils import atomic_write_json
    from record.metrics import build_summary

    tasks = [{"task_id": t, "group_id": t[0]} for t in ("a1", "a2", "b1")]
    atomic_write_json(tmp_path / "manifest.json", {"tasks": tasks})
    atomic_write_json(tmp_path / "config.resolved.json", {
        "benchmark": {"name": "appworld"}, "memory": {"strategy": "memorycard"}})
    log = tmp_path / "episodes.jsonl"
    log.write_text("\n".join(json.dumps(dict(t, steps=1, success=t["task_id"] != "a2")) for t in tasks))
    metrics = build_summary("run", log)["metrics"]
    assert metrics["SGC"] == 50
    assert metrics["TGC"] == pytest.approx(200 / 3)
