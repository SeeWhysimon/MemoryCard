"""BM25 over public card content; evidence stays offline."""
from collections import Counter
from math import log1p
from pathlib import Path
import re

from memory.base import AgentMemory, MemoryUpdate
from .schema import Bank, Card, Rule


def render(rule: Rule) -> str:
    return "\n".join(f"{k}: " + (" | ".join(v) if isinstance(v, list) else v)
                     for k, v in rule.model_dump().items() if v)


def tokens(text):
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25:
    def __init__(self, cards: list[Card]):
        self.cards = cards
        self.docs = [Counter(tokens(" ".join(line.partition(": ")[2] for line in
                                             render(card.rule).splitlines()))) for card in cards]
        self.df = Counter(term for doc in self.docs for term in doc)
        self.avg = sum(map(Counter.total, self.docs)) / max(1, len(cards)) or 1

    def search(self, query, k):
        terms = set(tokens(query))
        hits = []
        for card, doc in zip(self.cards, self.docs):
            norm = 1.5 * (0.25 + 0.75 * doc.total() / self.avg)
            score = sum(log1p((len(self.docs) - self.df[t] + 0.5) / (self.df[t] + 0.5))
                        * doc[t] * 2.5 / (doc[t] + norm) for t in sorted(terms.intersection(doc)))
            if score > 0:
                hits.append((score, card))
        hits.sort(key=lambda hit: (-hit[0], hit[1].id))
        return [card for _, card in hits[:k]]


class MemoryCard(AgentMemory):
    strategy = "memorycard"
    scope = "run"

    def __init__(self, benchmark, top_k=3, max_chars=4000):
        self.benchmark, self.top_k, self.max_chars = benchmark, top_k, max_chars
        self.context = ""

    def load_seed(self, path: Path):
        bank = Bank.model_validate_json(path.read_bytes())
        if not {"strategy", "version"} <= bank.model_fields_set:
            raise ValueError("Missing bank format or method")
        if bank.benchmark != self.benchmark or not bank.cards:
            raise ValueError("Wrong benchmark or empty MemoryCard bank")
        self.index = BM25(bank.cards)

    def begin_attempt(self):
        self.context = ""

    def prepare_attempt(self, task_id, goal, llm=None):
        hits = self.index.search(goal, self.top_k)
        guidance = ("Use a card only for an authorized goal in this environment when the latest "
                    "evidence supports its trigger. Respect available actions and exceptions. "
                    "Stop once completion is confirmed. Never repeat a completed change.")
        used = []
        for card in hits:
            block = f"\n\n[{card.id}]\n{render(card.rule)}"
            if len(guidance) + len(block) <= self.max_chars:
                guidance += block
                used.append(card.id)
        self.context = guidance if used else ""
        return MemoryUpdate(retrieval={"candidates": [c.id for c in hits], "injected": used})

    def read(self):
        return self.context
