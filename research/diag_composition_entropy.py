"""Diagnostic for v15 (anticipatory composition): can any proposal ranking put the world's next concept in a screen of K?

Assume perfect absorption so far (library = the world's first k concepts). The next concept is one of the pairs a+b over
primitives + library (len <= 4). Rank the proposal pool (fingerprint-deduplicated, minus what single tokens cover) and
record where the next concept lands, under:
    random   uniform order
    usage    -log p(a) - log p(b), p = the world's own token usage distribution (the best a unigram learner can know)
    genesis  -log q(a) - log q(b), q = the world's true part distribution for new concepts (Bayes-optimal ranking)
Genesis modes of the world: 'uniform' (as in GrammarWorld: parts uniform over existing concepts) and 'recent' (parts
drawn with weight 1/(r+1)^2 over recency rank r): a world whose concept formation is itself predictable.

    python3 -I research/diag_composition_entropy.py
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cac_scale_sim import N_STEPS, GrammarWorld, reachable_probes, run_many  # noqa: E402


def concepts(seed: int, genesis: str, n: int = 40, p_existing: float = 0.6, max_len: int = 4):
    rng = random.Random(7_000 + seed)
    cs: list[tuple] = []
    while len(cs) < n:
        parts = []
        for _ in range(2):
            if cs and rng.random() < p_existing:
                if genesis == "uniform":
                    parts.append(rng.choice(cs))
                else:
                    w = [1.0 / (r + 1) ** 2 for r in range(len(cs))]
                    parts.append(cs[len(cs) - 1 - rng.choices(range(len(cs)), w)[0]])
            else:
                parts.append((rng.randrange(N_STEPS),))
        c = parts[0] + parts[1]
        if len(c) <= max_len and c not in cs and len(set(c)) > 1:
            cs.append(c)
    return cs


def part_q(genesis: str, k: int, p_existing: float = 0.6):
    """True part distribution over tokens (primitives, then concepts 0..k-1) for concept k."""
    q = [(1 - p_existing) / N_STEPS] * N_STEPS
    if genesis == "uniform":
        q += [p_existing / k] * k
    else:
        w = [1.0 / (k - j) ** 2 for j in range(k)]        # concept j has recency rank k-1-j
        z = sum(w)
        q += [p_existing * x / z for x in w]
    return q


def main() -> None:
    Ks = (48, 200)
    print("| genesis | ranking | pool size (mean) | next concept in top 48 | in top 200 | median rank / pool |")
    print("|---|---|---|---|---|---|")
    for genesis in ("uniform", "recent"):
        stats = {r: [] for r in ("random", "usage", "genesis")}
        pools = []
        for seed in range(5):
            cs = concepts(seed, genesis)
            probes = reachable_probes(random.Random(99_000 + seed), 16)
            w = GrammarWorld(seed)
            for k in range(3, 33):
                lib = cs[:k]
                toks = [(i,) for i in range(N_STEPS)] + lib
                # usage distribution of the world when concepts 0..k-1 are available (newest most popular)
                wz = [1.0 / (r + 1) ** w.zipf for r in range(k)]
                z = sum(wz)
                usage = [(1 - w.p_concept) / N_STEPS] * N_STEPS + [w.p_concept * wz[k - 1 - j] / z for j in range(k)]
                q = part_q(genesis, k)
                covered = {run_many(t, probes) for t in toks} | {probes}
                target = run_many(cs[k], probes)
                if target in covered:
                    continue
                best: dict = {}
                rng = random.Random(seed * 1000 + k)
                for ia, a in enumerate(toks):
                    for ib, b in enumerate(toks):
                        ab = a + b
                        if len(ab) > 4:
                            continue
                        f = run_many(ab, probes)
                        if f in covered:
                            continue
                        sc = {"random": rng.random(),
                              "usage": -math.log(usage[ia]) - math.log(usage[ib]) + 1e-9 * rng.random(),
                              "genesis": -math.log(q[ia]) - math.log(q[ib]) + 1e-9 * rng.random()}
                        if f not in best:
                            best[f] = sc
                        else:
                            best[f] = {r: min(best[f][r], sc[r]) for r in sc}
                if target not in best:
                    continue          # next concept not reachable as a pair over the (oracle) library
                pools.append(len(best))
                for r in stats:
                    order = sorted(best, key=lambda f: best[f][r])
                    stats[r].append((order.index(target), len(order)))
        for r, v in stats.items():
            ranks = sorted(x / n for x, n in v)
            print(f"| {genesis} | {r} | {sum(pools) / len(pools):.0f} | "
                  + " | ".join(f"{sum(x < K for x, _ in v) / len(v):.2f}" for K in Ks)
                  + f" | {ranks[len(ranks) // 2]:.2f} |")


if __name__ == "__main__":
    main()
