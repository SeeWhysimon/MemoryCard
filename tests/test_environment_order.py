from pathlib import Path
import copy
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from environment.alfworld import AlfworldTextEnvironment
from experiment.config import load_config


def test_inverse_shuffle_preserves_requested_first_cycle() -> None:
    environment = object.__new__(AlfworldTextEnvironment)
    environment.config = {"general": {"random_seed": 42}}
    desired = [Path(f"game-{index}") for index in range(20)]
    registration = environment._invert_textworld_shuffle(desired)
    replay = list(registration)
    np.random.RandomState(42).shuffle(replay)
    assert replay == [str(path) for path in desired]


@pytest.mark.parametrize("split", ["train", "eval_in_distribution", "eval_out_of_distribution"])
def test_react_environment_disables_expert_and_uses_episode_budget(split, tmp_path, monkeypatch):
    config, _ = load_config(Path(__file__).parents[1] / "configs/experiments/alfworld_memorycard_collect.yaml")
    config["evaluation"].update(split=split, max_steps=17)
    for key in ("data_path", "eval_id_data_path", "eval_ood_data_path"):
        config["dataset"][key] = str(tmp_path)
    original = copy.deepcopy(config)
    game = tmp_path / "game.tw-pddl"
    game.write_text("{}", encoding="utf-8")
    captured = {}
    active = SimpleNamespace(seed=lambda seed: captured.update(seed=seed), close=lambda: None)

    class Backend:
        def __init__(self, settings, train_eval):
            captured.update(config=settings, split=train_eval)

        def init_env(self, batch_size):
            captured.update(batch_size=batch_size, game_files=self.game_files, num_games=self.num_games)
            return active

    module = ModuleType("alfworld.agents.environment")
    module.get_environment = lambda name: Backend
    monkeypatch.setitem(sys.modules, "alfworld", ModuleType("alfworld"))
    monkeypatch.setitem(sys.modules, "alfworld.agents", ModuleType("alfworld.agents"))
    monkeypatch.setitem(sys.modules, "alfworld.agents.environment", module)
    environment = AlfworldTextEnvironment(config, [{"game_file": game.name}])
    assert captured["config"]["general"]["training_method"] == "dqn"
    assert captured["config"]["rl"]["training"]["max_nb_steps_per_episode"] == 17
    assert captured["split"] == split and captured["seed"] == 42
    assert captured["num_games"] == 1 and captured["game_files"] == [str(game)]
    assert config == original
    environment.close()
