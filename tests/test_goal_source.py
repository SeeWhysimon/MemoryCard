import pytest

from environment.alfworld import extract_goal


def test_extract_goal_uses_initial_environment_observation() -> None:
    observation = "You are in a room.\nYour task is to: put an apple in the fridge"
    assert extract_goal(observation) == "put an apple in the fridge"


def test_extract_goal_fails_fast_when_marker_is_missing() -> None:
    with pytest.raises(ValueError, match="Could not extract ALFWorld goal"):
        extract_goal("You are in a room, but no task was supplied.")
