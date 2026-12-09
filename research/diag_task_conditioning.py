"""Offline test: do a task's examples carry enough signal to guide search? (task-conditioned policy, dream-trained)

The search prior in research/cac_scale_sim.py never looks at the task: p(next token | previous tokens). The
theory (research_notes/CAC at scale/genesis_entropy.md) says such a learner pays ~exp(H) per new concept, with
H growing with the world. A policy conditioned on the task can beat that only if the examples are informative.

This trains p(next step | current state, goal) - a multinomial logistic model over the 23 primitive steps, on
features of how the current outputs relate to the goal outputs - ONLY on dreams: random programs executed on
random inputs (exact by construction; no world data). It then scores the hidden programs of fresh GrammarWorld
training tasks: nats per step under (uniform, the dream marginal, the task-conditioned policy), and the rank of
the true next step. Lower nats = exponentially less best-first search.

    python3 -I research/diag_task_conditioning.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cac_scale_sim import N_STEPS, STEP_FNS, GrammarWorld, _informative  # noqa: E402


def _sub(y, x):           # y is a subsequence of x
    it = iter(x)
    return all(v in it for v in y)


def features(state, goal) -> list[int]:
    """Indices of active binary features describing (current outputs, goal outputs) over the examples.
    Each relation is aggregated as 'holds on every example'."""
    rel = []
    for x, y in zip(state, goal):
        x, y = list(x), list(y)
        lx, ly = len(x), len(y)
        r = [y == x, ly == lx, ly < lx, ly == 0,
             y == sorted(y), x == sorted(x), y == x[::-1], y == sorted(x),
             sorted(y) == sorted(x), set(y) <= set(x), _sub(y, x), y == x[:ly], y == x[lx - ly:] if ly else True,
             all(v % 2 == 0 for v in y), all(v % 2 == 1 for v in y), all(v % 2 == 0 for v in x), all(v % 2 == 1 for v in x),
             bool(y) and min(y) > 0, bool(y) and min(y) > 2, bool(y) and min(y) > 4, bool(y) and min(y) > 6,
             len(set(y)) < ly, len(set(x)) < lx,
             bool(y) and bool(x) and max(y) > max(x), bool(y) and bool(x) and max(y) >= 2 * max(x),
             bool(y) and bool(x) and max(y) >= max(x) ** 2 and max(x) > 1, sum(y) > sum(x),
             all(v % 3 == 0 for v in y),
             bool(y) and all(b >= a for a, b in zip(y, y[1:])),
             ly == 2, ly == 3, ly == 4, lx - ly == 1, lx - ly == 2,
             ly == lx and lx > 0 and len({b - a for a, b in zip(x, y)}) == 1,
             y == [v + 1 for v in x], y == [v + 2 for v in x], y == [v + 3 for v in x], y == [v + 4 for v in x],
             y == [v + 5 for v in x], y == [2 * v for v in x], y == [3 * v for v in x], y == [v * v for v in x],
             y == [sum(x[:i + 1]) for i in range(lx)], y == list(dict.fromkeys(x)),
             y == [v for v in x if v % 2 == 0], y == [v for v in x if v % 2 == 1],
             y == [v for v in x if v > 0], y == [v for v in x if v > 2], y == [v for v in x if v > 4],
             y == [v for v in x if v > 6], y == x[:2], y == x[:3], y == x[:4], y == x[1:], y == x[2:]]
        rel.append(r)
    n = len(rel[0])
    return [i for i in range(n) if all(r[i] for r in rel)] + [n]          # last = bias


N_FEAT = features(((1, 2),), ((1, 2),))[-1] + 1          # bias index + 1


class StepPolicy:
    """Multinomial logistic regression p(step | features(state, goal)), trained by SGD on dream trajectories."""

    def __init__(self, n_feat: int = N_FEAT, n_out: int = N_STEPS):
        self.W = [[0.0] * n_out for _ in range(n_feat)]
        self.n_out = n_out

    def logits(self, fs):
        z = [0.0] * self.n_out
        for f in fs:
            w = self.W[f]
            for k in range(self.n_out):
                z[k] += w[k]
        return z

    def probs(self, fs):
        z = self.logits(fs)
        m = max(z)
        e = [math.exp(v - m) for v in z]
        s = sum(e)
        return [v / s for v in e]

    def train(self, data, epochs: int = 3, lr: float = 0.1, l2: float = 1e-4, seed: int = 0):
        rng = random.Random(seed)
        for ep in range(epochs):
            rng.shuffle(data)
            for fs, y in data:
                p = self.probs(fs)
                p[y] -= 1.0
                for f in fs:
                    w = self.W[f]
                    for k in range(self.n_out):
                        w[k] -= lr * (p[k] + l2 * w[k])
            lr *= 0.5
        return self


def dream_trajectories(n_programs: int, rng: random.Random, max_len: int = 8):
    """(features(state_i, goal), next step) along random programs executed on random inputs."""
    data, kept = [], 0
    while kept < n_programs:
        steps = [rng.randrange(N_STEPS) for _ in range(rng.randint(1, max_len))]
        t = _informative(steps, rng)
        if t is None:
            continue
        kept += 1
        state = t.ex_in
        for s in steps:
            data.append((features(state, t.ex_out), s))
            state = tuple(STEP_FNS[s](x) for x in state)
    return data


def main() -> None:
    rng = random.Random(0)
    data = dream_trajectories(6000, rng)
    marg = [1e-9] * N_STEPS
    for _, y in data:
        marg[y] += 1
    z = sum(marg)
    marg = [m / z for m in marg]
    pol = StepPolicy().train(data)
    print(f"dreams: 6000 programs, {len(data)} states, {N_FEAT} features")
    for name, world_seeds, cycles in (("GrammarWorld train tasks", range(5), (0, 10, 20, 29)),):
        tot = {"uniform": 0.0, "marginal": 0.0, "task-cond": 0.0}
        ranks, n = [], 0
        for seed in world_seeds:
            w = GrammarWorld(seed)
            for c in cycles:
                for t in w.stream("train", c, 24):
                    state = t.ex_in
                    for s in t.steps:
                        p = pol.probs(features(state, t.ex_out))
                        tot["uniform"] += math.log(N_STEPS)
                        tot["marginal"] += -math.log(marg[s])
                        tot["task-cond"] += -math.log(p[s])
                        ranks.append(sorted(range(N_STEPS), key=lambda k: -p[k]).index(s))
                        n += 1
                        state = tuple(STEP_FNS[s](x) for x in state)
        print(f"{name}: {n} steps")
        for k, v in tot.items():
            print(f"  {k:10s} {v / n:.2f} nats/step")
        print(f"  true next step: rank 0 {sum(r == 0 for r in ranks) / n:.2f}, in top 3 {sum(r < 3 for r in ranks) / n:.2f}, "
              f"in top 5 {sum(r < 5 for r in ranks) / n:.2f}, median rank {sorted(ranks)[n // 2]}")


if __name__ == "__main__":
    main()
