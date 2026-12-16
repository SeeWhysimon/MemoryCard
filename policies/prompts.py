"""Render system prompts without calling the model or either environment."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def read(name):
    return (ROOT / name).read_text(encoding="utf-8-sig").strip()


ENVIRONMENTS = ("alfworld", "appworld")
POLICIES = {"D": "direct.txt", "P": "plan.txt", "V": "verify.txt", "N": None}


@lru_cache(maxsize=8)
def render(environment, policy):
    if environment not in ENVIRONMENTS:
        raise ValueError(environment)
    base = read(environment + ".txt")
    file = POLICIES[policy]
    parts = [base]
    if file is not None:
        parts.extend([read(file), json.loads(read(environment + ".json"))[policy]])
    parts.append(
        "The task, environment rules and response format above take priority. "
        "Keep Thought to one short state or goal summary. Never output a plan "
        "or extra fields. Treat retrieved memory as optional guidance."
    )
    return "\n\n".join(parts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("environment", choices=ENVIRONMENTS)
    parser.add_argument("policy", choices=POLICIES)
    args = parser.parse_args()
    print(render(args.environment, args.policy))
