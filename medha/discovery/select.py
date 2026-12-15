"""Which programs the next prompts are built from: parent selection, inspirations, and island resets.

    parent        ShinkaEvolve's weighted sampling within an island: p_i ∝ sigmoid(λ (F_i - median F)) / (1 + children_i)
                  (research/digests/shinka_evolve.md, L151-158; λ = 10). It beat hill-climbing and always mutating the seed.
    inspirations  the island's best other programs, shown beside the parent (AlphaEvolve's prompt, L258-274)
    reset         FunSearch's island reset: the worst half of the islands restart from the best program of a surviving one
                  (research/digests/funsearch.md)

Pure functions of the state and an RNG, so a run is reproducible from its seed.
"""

from __future__ import annotations

import math
import random
import statistics

from .state import Program, RunState

LAMBDA = 10.0


def _scale(values: list[float]) -> list[float]:
    """Fitness rescaled to [0, 1] within the island, so λ means the same for every problem's units."""
    lo, hi = min(values), max(values)
    return [0.5] * len(values) if hi - lo < 1e-15 else [(v - lo) / (hi - lo) for v in values]


def parent(state: RunState, island: int, rng: random.Random, lam: float = LAMBDA) -> Program | None:
    pool = state.valid_on(island)
    if not pool:
        return None
    f = _scale([p.fitness for p in pool])
    med = statistics.median(f)
    w = [1 / (1 + math.exp(-lam * (x - med))) / (1 + p.children) for x, p in zip(f, pool)]
    return rng.choices(pool, weights=w, k=1)[0]


def inspirations(state: RunState, island: int, exclude: int, k: int) -> list[Program]:
    pool = sorted((p for p in state.valid_on(island) if p.id != exclude), key=lambda p: -p.fitness)
    out, seen = [], set()
    for p in pool:                       # distinct code only: the same program twice teaches nothing
        if p.code not in seen:
            out.append(p)
            seen.add(p.code)
        if len(out) == k:
            break
    return out


def island_best(state: RunState, island: int) -> Program | None:
    pool = state.valid_on(island)
    return max(pool, key=lambda p: p.fitness) if pool else None


def reset_islands(state: RunState, rng: random.Random) -> list[int]:
    """Re-seed the worst half of the islands with a copy of a surviving island's best program. Returns the islands reset."""
    ranked = sorted(range(state.islands), key=lambda i: (island_best(state, i) or Program(-1, "", i, None, 0)).fitness)
    worst, keep = ranked[: state.islands // 2], ranked[state.islands // 2:]
    donors = [b for b in (island_best(state, i) for i in keep) if b is not None]
    if not donors:
        return []
    for i in worst:
        d = rng.choice(donors)
        for p in state.island(i):
            p.island = -1 - i                    # retired: kept for the record, never selected again
        state.programs.append(Program(len(state.programs), d.code, i, d.id, state.generation, d.fitness, d.value,
                                      stage=d.stage, model=d.model, patch="migrant", detail=dict(d.detail)))
    return worst


__all__ = ["parent", "inspirations", "island_best", "reset_islands", "LAMBDA"]
