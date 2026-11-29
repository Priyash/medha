"""A synthetic world of invented SKILLS: named procedures that must generalise to unseen inputs.

A fact maps one key to one answer. A skill maps *any* input to an output by a procedure, so learning
it means the model must compute, not recall. Each skill is a string transformation over an
11-letter alphabet: shift every letter by k (mod 11), optionally reversing the word (20 procedures).

    closed book : "f:NAME:abcd>"                          -> the skill applied to abcd
    in context  : "c:abcd>bcde;ghij>hijk;|f:NAME:dcba>"   -> infer the procedure from examples, apply it

The cortex is pretrained on 30 named background skills (closed book) and on inferring a procedure
from three examples (in context). A new skill arrives as examples only; consolidation must turn it
into a closed-book skill that works on inputs never seen while learning it.
"""

from __future__ import annotations

import random

from ..consolidation import Item, in_context

ALPHABET = "abcdefghijk"
NAME_CHARS = "BCDFGHJKLMNPRSTVZ"


def make_skill(k: int, reverse: bool):
    def fn(word: str) -> str:
        out = "".join(ALPHABET[(ALPHABET.index(c) + k) % len(ALPHABET)] for c in word)
        return out[::-1] if reverse else out
    fn.spec = (k, reverse)
    return fn


PROCEDURES = [(k, False) for k in range(1, len(ALPHABET))]               # shifts: the default family
PROCEDURES_WITH_REVERSE = [(k, r) for k in range(1, len(ALPHABET)) for r in (False, True)]


class SkillWorld:
    def __init__(self, seed: int = 0, n_background: int = 30, word_len: int = 3, n_examples: int = 3,
                 procedures=PROCEDURES):
        self.rng = random.Random(seed)
        self.procedures = list(procedures)
        self.word_len, self.n_examples = word_len, n_examples
        self.used: set[str] = set()
        self.background = [self.new_skill() for _ in range(n_background)]

    # ------------------------------------------------------------------ skills
    def word(self, rng: random.Random) -> str:
        return "".join(rng.choice(ALPHABET) for _ in range(self.word_len))

    def new_skill(self):
        while True:
            name = "".join(self.rng.choice(NAME_CHARS) for _ in range(4))
            if name not in self.used:
                self.used.add(name)
                return name, make_skill(*self.rng.choice(self.procedures))

    @staticmethod
    def prompt(name: str, word: str) -> str:
        return f"f:{name}:{word}>"

    def examples(self, fn, rng: random.Random) -> str:
        return "".join(f"{x}>{fn(x)};" for x in (self.word(rng) for _ in range(self.n_examples)))

    def item(self, name: str, fn, rng: random.Random, n_train: int = 4) -> Item:
        """What the model experiences: a few worked examples, and a few uses of the skill to practise on."""
        return Item(context=self.examples(fn, rng),
                    queries=[(self.prompt(name, x), fn(x)) for x in (self.word(rng) for _ in range(n_train))])

    def test_queries(self, name: str, fn, rng: random.Random, n: int = 20) -> list[tuple[str, str]]:
        """Fresh inputs never used while learning: does the skill generalise?"""
        return [(self.prompt(name, x), fn(x)) for x in (self.word(rng) for _ in range(n))]

    # ------------------------------------------------------------------ pretraining data and probes
    def reading_pair(self, rng: random.Random):
        fn = make_skill(*rng.choice(self.procedures))
        name = "".join(rng.choice(NAME_CHARS) for _ in range(4))
        x = self.word(rng)
        return in_context(self.examples(fn, rng), self.prompt(name, x)), fn(x)

    def pretrain_pairs(self, rng: random.Random, n: int, ctx_frac: float = 0.5):
        out = []
        for _ in range(n):
            if rng.random() < ctx_frac:
                out.append(self.reading_pair(rng))
            else:
                name, fn = rng.choice(self.background)
                x = self.word(rng)
                out.append((self.prompt(name, x), fn(x)))
        return out

    def background_closed(self, rng: random.Random, per_skill: int = 10, skills=None):
        skills = self.background if skills is None else skills
        return [(self.prompt(name, x), fn(x)) for name, fn in skills for x in (self.word(rng) for _ in range(per_skill))]

    def background_reading(self, rng: random.Random, n: int):
        return [self.reading_pair(rng) for _ in range(n)]


__all__ = ["SkillWorld", "make_skill", "PROCEDURES", "ALPHABET"]
