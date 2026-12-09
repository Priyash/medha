"""A synthetic world of invented facts for controlled experiments.

Facts are invented (key -> value), so none can be known in advance and every recall can be
checked exactly. Three question templates ask for the same fact in different surface forms, so
knowledge has to be stored as knowledge rather than as one memorised string.
"""

from __future__ import annotations

import random

from ..consolidation import Item, in_context

CONSONANTS, VOWELS = "bcdfghjklmnprstvz", "aeiou"
TEMPLATES = (
    lambda k: f"q:{k}>",
    lambda k: f"{k}?>",
    lambda k: f"w:{k}=",
)


def word(rng: random.Random, n: int) -> str:
    return "".join(rng.choice(CONSONANTS) if i % 2 == 0 else rng.choice(VOWELS) for i in range(n))


class FactWorld:
    def __init__(self, seed: int = 0, n_background: int = 300, key_len: int = 5, val_len: int = 4):
        self.rng = random.Random(seed)
        self.key_len, self.val_len = key_len, val_len
        self.used: set[str] = set()
        self.background = [self.new_fact() for _ in range(n_background)]

    # ------------------------------------------------------------------ facts
    def new_fact(self) -> tuple[str, str]:
        while True:
            key = word(self.rng, self.key_len)
            if key not in self.used:
                self.used.add(key)
                return key, word(self.rng, self.val_len)

    @staticmethod
    def queries(key: str, value: str) -> list[tuple[str, str]]:
        return [(t(key), value) for t in TEMPLATES]

    def item(self, key: str, value: str) -> Item:
        return Item(context=f"{key}>{value};", queries=self.queries(key, value), subject=key)

    # ------------------------------------------------------------------ data
    def reading_pair(self, rng: random.Random, max_facts: int = 3):
        """A reading task: up to `max_facts` facts in context, a question about one of them."""
        facts = [(word(rng, self.key_len), word(rng, self.val_len)) for _ in range(rng.randint(1, max_facts))]
        key, value = rng.choice(facts)
        return in_context("".join(f"{a}>{b};" for a, b in facts), rng.choice(TEMPLATES)(key)), value

    def pretrain_pairs(self, rng: random.Random, n: int, ctx_frac: float = 0.5, max_facts: int = 3):
        out = []
        for _ in range(n):
            if rng.random() < ctx_frac:
                out.append(self.reading_pair(rng, max_facts))
            else:
                key, value = rng.choice(self.background)
                out.append((rng.choice(TEMPLATES)(key), value))
        return out

    def background_closed(self, n: int | None = None) -> list[tuple[str, str]]:
        facts = self.background if n is None else self.background[:n]
        return [q for k, v in facts for q in self.queries(k, v)]

    def background_reading(self, rng: random.Random, n: int, max_facts: int = 1) -> list[tuple[str, str]]:
        return [self.reading_pair(rng, max_facts) for _ in range(n)]
