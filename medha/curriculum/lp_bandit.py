"""Learning progress (Oudeyer; MAGELLAN) as the goal-selection signal.

A cell's learning progress is |mean of its last w scores - mean of the w before|: it is high where
the learner is changing, and low both where it has mastered the cell and where the cell is hopeless.
Cells with no ground-truth oracle cannot be registered at all: autonomy never drifts into territory
nobody can grade. Quarantined cells (after a rollback) are skipped for a cool-down.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from ..grounding import TIERS


@dataclass
class Cell:
    name: str
    tier: str                     # the strongest oracle tier available for this cell
    scores: list = field(default_factory=list)
    quarantined_until: int = -1


class LearningProgressBandit:
    def __init__(self, window: int = 3, epsilon: float = 0.1, cooldown: int = 3, seed: int = 0):
        self.window, self.epsilon, self.cooldown = window, epsilon, cooldown
        self.cells: dict[str, Cell] = {}
        self.rng, self.step = random.Random(seed), 0

    def add(self, name: str, tier: str | None) -> None:
        if tier not in TIERS:
            raise ValueError(f"cell {name!r} has no ground-truth oracle (tier {tier!r}); it cannot be practised")
        self.cells[name] = Cell(name, tier)

    def progress(self, cell: Cell) -> float:
        s, w = cell.scores, self.window
        if len(s) < 2:
            return float("inf")       # unexplored cells first
        recent, before = s[-w:], s[-2 * w:-w] or s[:1]
        return abs(sum(recent) / len(recent) - sum(before) / len(before))

    def choose(self) -> str:
        live = [c for c in self.cells.values() if c.quarantined_until < self.step]
        if not live:
            raise RuntimeError("every cell is quarantined")
        self.step += 1
        if self.rng.random() < self.epsilon:
            return self.rng.choice(live).name
        return max(live, key=lambda c: (self.progress(c), -len(c.scores), c.name)).name

    def update(self, name: str, score: float) -> None:
        self.cells[name].scores.append(float(score))

    def quarantine(self, name: str) -> None:
        self.cells[name].quarantined_until = self.step + self.cooldown
