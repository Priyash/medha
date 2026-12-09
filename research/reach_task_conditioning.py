"""Reach test for the dream-trained task-conditioned policy inside cac_scale_sim's best-first Solver.

Solve rate on fresh GrammarWorld training tasks (no library, uniform token prior) at a fixed budget, with the
policy adding beta * (-log p(first step of token | state, goal) + log q(step)) to each child's cost, against
the plain solver at 1x, 4x and 16x budget. Feature computation is charged `feat_units` units per expansion.

    python3 -I research/reach_task_conditioning.py
"""

from __future__ import annotations

import heapq
import itertools
import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cac_scale_sim import N_STEPS, STEP_FNS, Attempt, GrammarWorld, Prior, Solver, run_many  # noqa: E402
from diag_task_conditioning import StepPolicy, dream_trajectories, features  # noqa: E402


class TCSolver(Solver):
    def __init__(self, *a, policy: StepPolicy, marg, beta: float = 1.0, feat_units: int = 2, **k):
        super().__init__(*a, **k)
        self.policy, self.lq, self.beta, self.feat_units = policy, [math.log(m) for m in marg], beta, feat_units

    def solve(self, task):
        order = self.prior.order
        cnt = itertools.count()
        heap = [(0.0, next(cnt), (), (), task.ex_in, None, 0)]
        units = 0
        while heap and units < self.budget:
            c, _, toks, base, parent_out, tid, run = heapq.heappop(heap)
            if tid is not None:
                tok = self.tokens[tid]
                outs = parent_out
                for s in tok:
                    f = STEP_FNS[s]
                    outs = tuple(f(x) for x in outs)
                units += len(tok)
                if outs == task.ex_out:
                    units += 2
                    if run_many(base, task.te_in) == task.te_out:
                        return Attempt(True, units, base, toks)
            else:
                outs = parent_out
            if len(base) >= self.max_len:
                continue
            units += self.feat_units
            p = self.policy.probs(features(outs, task.ex_out))
            adj = [self.beta * (-math.log(max(p[s], 1e-12)) + self.lq[s]) for s in range(N_STEPS)]
            ctx = toks[-order:] if order else ()
            for j, tok in enumerate(self.tokens):
                nb = base + tok
                if len(nb) > self.max_len:
                    continue
                heapq.heappush(heap, (c + self.prior.nlp(ctx, j) + adj[tok[0]], next(cnt), toks + (j,), nb, outs, j,
                                      run + 1 if j < N_STEPS else 0))
        return Attempt(False, self.budget)


def main() -> None:
    rng = random.Random(0)
    data = dream_trajectories(6000, rng)
    marg = [1e-9] * N_STEPS
    for _, y in data:
        marg[y] += 1
    z = sum(marg)
    marg = [m / z for m in marg]
    pol = StepPolicy().train(data)
    tasks = [t for seed in range(5) for c in (0, 10, 20, 29) for t in GrammarWorld(seed).stream("train", c, 12)]
    B = 6000
    pr = Prior(N_STEPS, 0)
    print(f"{len(tasks)} tasks (hidden length mean {sum(len(t.steps) for t in tasks) / len(tasks):.1f}), budget {B}")
    for name, sv in [("plain 1x", Solver([], pr, frozenset(), 0, B, 8)),
                     ("plain 4x", Solver([], pr, frozenset(), 0, 4 * B, 8)),
                     ("plain 16x", Solver([], pr, frozenset(), 0, 16 * B, 8)),
                     ("task-cond 1x b=0.5", TCSolver([], pr, frozenset(), 0, B, 8, policy=pol, marg=marg, beta=0.5)),
                     ("task-cond 1x b=1", TCSolver([], pr, frozenset(), 0, B, 8, policy=pol, marg=marg, beta=1.0)),
                     ("task-cond 4x b=1", TCSolver([], pr, frozenset(), 0, 4 * B, 8, policy=pol, marg=marg, beta=1.0))]:
        res = [sv.solve(t) for t in tasks]
        byL = {}
        for t, r in zip(tasks, res):
            byL.setdefault(len(t.steps), []).append(r.solved)
        print(f"  {name:20s} solve {sum(r.solved for r in res) / len(res):.3f}  mean cost {sum(r.cost for r in res) / len(res):7.0f}  "
              "by hidden length " + " ".join(f"{L}:{sum(v) / len(v):.2f}" for L, v in sorted(byL.items())))


if __name__ == "__main__":
    main()
