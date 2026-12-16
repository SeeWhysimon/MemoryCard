from react.parser import canonical_action, parse_decision


def test_parse_valid_decision() -> None:
    parsed = parse_decision("Thought: I should inspect the fridge.\nAction: go to fridge 1")
    assert parsed.format_valid
    assert parsed.action == "go to fridge 1"


def test_reject_extra_text() -> None:
    parsed = parse_decision("Here is my answer\nThought: inspect\nAction: look")
    assert not parsed.format_valid


def test_action_matching_is_case_and_space_tolerant() -> None:
    assert canonical_action(" Go   To Fridge 1 ", ["look", "go to fridge 1"]) == "go to fridge 1"
