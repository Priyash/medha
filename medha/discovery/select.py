"""Which programs the next prompts are built from: parent selection, inspirations, and island resets.

    parent        ShinkaEvolve's weighted sampling within an island: p_i ∝ sigmoid(λ (F_i - median F)) / (1 + children_i)
                  (research/digests/shinka_evolve.md, L151-158; λ = 10). It beat hill-climbing and always mutating the seed.
    puct_parents  TTT-Discover's PUCT over the whole archive, one generation's batch at a time, with lineage blocking
                  (research/digests/ttt_discover.md; paper A.2, L1321-1365). LoopConfig(selection="puct").
    inspirations  the island's best other programs, shown beside the parent (AlphaEvolve's prompt, L258-274)
    reset         FunSearch's island reset: the worst half of the islands restart from the best program of a surviving one
                  (research/digests/funsearch.md)

Pure functions of the state and an RNG, so a run is reproducible from its seed.
"""

from __future__ import annotations

import itertools
import math
import random
import statistics
from collections import defaultdict

from .state import Program, RunState

LAMBDA = 10.0
C_PUCT = 1.0          # the paper's exploration coefficient (L1252)
ARCHIVE_CAP = 1000    # the paper keeps the top-1000 states by reward, plus the seeds (L1353-1355)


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


# ---------------------------------------------------------------------------------------------------- PUCT (TTT-Discover)
#   score(s) = Q(s) + c * (R_max - R_min) * P(s) * sqrt(1 + T) / (1 + n(s))                       (paper L1325-1330)
#
# Our mapping of the paper's terms (A.2, L1321-1365):
#   - archive H   every valid program on a live island (not retired by an island reset), capped at the top ARCHIVE_CAP by
#                 fitness, with every live seed kept even if it falls below the cap. The cap is a view: nothing is deleted
#                 from the run's record.
#   - R(s)        Program.fitness (higher is better for every problem).
#   - expansion   one LLM child of a parent. In the paper an expansion is a group of 64 rollouts from one start state, of
#                 which the top 2 children enter the archive (L1353); here each expansion makes one child, so "top 2 per
#                 parent" holds by construction. Every recorded child is an expansion, valid or not (a broken answer still
#                 spent the visit); seeds, island-reset migrants and promotion re-runs (loop.node_promote) are not.
#   - n, m, T     derived from the parent links rather than stored, so a saved run resumes with them and the weighted
#                 selector is untouched: n(s) = expansions of s or any descendant (visits backpropagate to every ancestor,
#                 L1349); m(s) = the best valid direct child (the paper updates m for the direct parent only, L1347);
#                 T = expansions so far.
#
# Choices the paper leaves open (marked "open" below):
#   - Q(s) = m(s) when s has a valid direct child, else R(s). The paper uses m(s) once n(s) > 0, but does not say what m is
#     before a valid child exists; we keep R(s) then, so a parent whose children all failed is not scored -inf.
#   - rank ties (equal fitness) are broken by id, the older program first; score ties likewise.
#   - the batch: the k highest scores, greedily, each pick blocking its ancestors and descendants (L1364-1365). Scores are
#     not updated within a batch (the paper's updates follow each expansion). When every remaining program is blocked, the
#     rest of the batch takes the unpicked programs by score, then repeats picks by score: lineage blocking is kept as far
#     as the archive allows, and the batch size never shrinks.
#   - scale = 0 (every archived fitness equal, e.g. only the seeds): the bonus vanishes and Q alone ranks, as the formula says.


def _expansions(state: RunState):
    return (c for c in state.programs if c.parent is not None and c.patch not in ("migrant", "promoted"))


def puct_stats(state: RunState) -> tuple[dict[int, int], dict[int, float], int]:
    """(n, m, T): visit counts with backpropagation to ancestors, best valid direct child, and total expansions."""
    n: dict[int, int] = defaultdict(int)
    m: dict[int, float] = {}
    t = 0
    for c in _expansions(state):
        t += 1
        if c.valid:
            # hybrid-aware promotion (loop refine_k): a refined child counts with its refined fitness; under a refined
            # parent (whose R is a refined score) only refined children count, so Q stays in refined units. Without
            # refinement neither key exists and this is the plain m(s).
            r = c.detail.get("refined_fitness") if c.detail else None
            if r is None and "unrefined_fitness" not in (state.by_id(c.parent).detail or {}):
                r = c.fitness
            if r is not None:
                m[c.parent] = max(m.get(c.parent, -math.inf), r)
        a = c.parent
        while a is not None:                       # n(a) += 1 for a in {p} ∪ Anc(p)
            n[a] += 1
            a = state.by_id(a).parent
    return n, m, t


def archive(state: RunState, cap: int = ARCHIVE_CAP) -> list[Program]:
    """The top `cap` valid live programs by fitness, plus every live seed."""
    live = sorted((p for p in state.programs if p.valid and p.island >= 0), key=lambda p: (-p.fitness, p.id))
    top = live[:cap]
    kept = {p.id for p in top}
    return top + [p for p in live[cap:] if p.patch == "seed" and p.id not in kept]


def puct_scores(state: RunState, c: float = C_PUCT, cap: int = ARCHIVE_CAP) -> dict[int, float]:
    """score(s) for every archived program, by id."""
    h = archive(state, cap)
    if not h:
        return {}
    n, m, t = puct_stats(state)
    size = len(h)
    scale = h[0].fitness - min(p.fitness for p in h)
    total = size * (size + 1) / 2                  # Σ (|H| - rank) over ranks 0..|H|-1
    out = {}
    for rank, s in enumerate(sorted(h, key=lambda p: (-p.fitness, p.id))):
        q = m.get(s.id, s.fitness)                 # open: R(s) until s has a valid child
        prior = (size - rank) / total
        out[s.id] = q + c * scale * prior * math.sqrt(1 + t) / (1 + n.get(s.id, 0))
    return out


def lineage(state: RunState, pid: int) -> set[int]:
    """pid, its ancestors and its descendants."""
    kids: dict[int, list[int]] = defaultdict(list)
    for p in state.programs:
        if p.parent is not None:
            kids[p.parent].append(p.id)
    out, a = set(), pid
    while a is not None:
        out.add(a)
        a = state.by_id(a).parent
    stack = list(kids[pid])
    while stack:
        d = stack.pop()
        out.add(d)
        stack.extend(kids[d])
    return out


def puct_parents(state: RunState, k: int, c: float = C_PUCT, cap: int = ARCHIVE_CAP) -> list[Program]:
    """One batch of k parents: the highest PUCT scores, no two from one lineage while the archive allows (see above)."""
    sc = puct_scores(state, c, cap)
    order = [state.by_id(i) for i in sorted(sc, key=lambda i: (-sc[i], i))]
    if not order or k <= 0:
        return []
    picked, blocked = [], set()
    for s in order:
        if len(picked) == k:
            break
        if s.id not in blocked:
            picked.append(s)
            blocked |= lineage(state, s.id)
    chosen = {p.id for p in picked}
    fill = itertools.chain((s for s in order if s.id not in chosen), itertools.cycle(order))
    picked.extend(itertools.islice(fill, k - len(picked)))
    return picked


__all__ = ["parent", "inspirations", "island_best", "reset_islands", "puct_parents", "puct_scores", "puct_stats",
           "archive", "lineage", "LAMBDA", "C_PUCT", "ARCHIVE_CAP"]
