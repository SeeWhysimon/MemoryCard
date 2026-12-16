"""Separate model-authored rules from immutable source locators."""
from typing import Annotated, Literal
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=350)]
Items = Annotated[list[Text], Field(min_length=1, max_length=8)]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class Rule(Strict):
    title: Text
    trigger: Text
    completion: Text
    exceptions: list[Text] = Field(max_length=5)


class Function(Rule):
    type: Literal["function"]
    preconditions: Items
    action: Text
    parameters: list[Text] = Field(max_length=8)


class Skill(Rule):
    type: Literal["skill"]
    procedure: list[Text] = Field(min_length=2, max_length=8)


TypedRule = Annotated[Function | Skill, Field(discriminator="type")]


class Citation(Strict):
    run: Literal["A", "B", "C"]
    step: int = Field(ge=1)


class Candidate(Strict):
    rule: TypedRule
    subgoal: Text
    comparable_state: Text
    finding: Literal["contrast", "efficiency", "error", "recovery", "contract"]
    observed_effect: Text
    alternatives: list[Text]
    evidence: list[Citation] = Field(min_length=1)


class Extraction(Strict):
    candidates: list[Candidate] = Field(max_length=5)


class Source(Strict):
    task: Text
    policy: Literal["D", "P", "V"]
    step: int = Field(ge=1)


class Card(Strict):
    id: Text
    rule: TypedRule
    sources: list[Source] = Field(min_length=1)


class Bank(Strict):
    version: Literal[1] = 1
    strategy: Literal["memorycard"] = "memorycard"
    benchmark: Literal["alfworld", "appworld"]
    split: Literal["train"]
    cards: list[Card]

    @model_validator(mode="after")
    def unique_ids(self):
        if len({card.id for card in self.cards}) != len(self.cards):
            raise ValueError("Duplicate card IDs")
        return self


class Edit(Strict):
    operation: Literal["ADD", "NOOP", "MERGE", "PATCH", "NARROW"]
    reason: Text
    target: Text | None = None
    changes: dict[str, Text | list[Text]] = Field(default_factory=dict)
