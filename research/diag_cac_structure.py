"""How much reusable structure does the CAC Stage 1 task stream contain?

A library of sub-compositions (chunks) can shorten programs only by exploiting redundancy in the task source.
This measures that redundancy: the generator's entropy per step, the empirical marginal and first-order
conditional entropies after the rejection filter, and how often the most frequent chunks recur.

    python3 -I research/diag_cac_structure.py [--tasks 20000] [--seed 1003]

Used in research_notes/CAC at scale/compounding_limits.md, section 1.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding.dsl import PRIMITIVES, TaskGenerator  # noqa: E402

SEALED_DEPTHS = (2, 3, 4, 5)


def entropy(counts: Counter) -> float:
    n = sum(counts.values())
    return -sum(v / n * math.log2(v / n) for v in counts.values())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=1003)
    args = ap.parse_args()

    h_gen = math.log2(len(PRIMITIVES)) + sum(math.log2(len(v[0])) for v in PRIMITIVES.values()) / len(PRIMITIVES)
    gen = TaskGenerator(args.seed)
    uni, bi, c2, c3 = Counter(), Counter(), Counter(), Counter()
    for i in range(args.tasks):
        s = [str(x) for x in gen.task(SEALED_DEPTHS[i % len(SEALED_DEPTHS)]).steps]
        uni.update(s)
        bi.update(zip(s, s[1:]))
        c2.update(set(zip(s, s[1:])))
        c3.update(set(zip(s, s[1:], s[2:])))
    prev = Counter()
    for (a, _), v in bi.items():
        prev[a] += v
    h_cond = entropy(bi) - entropy(prev)

    n = args.tasks
    print(f"distinct parameterised steps         {sum(len(v[0]) for v in PRIMITIVES.values())}")
    print(f"generator entropy per step           {h_gen:.3f} bits")
    print(f"empirical marginal entropy per step  {entropy(uni):.3f} bits")
    print(f"empirical H(step | previous step)    {h_cond:.3f} bits")
    print(f"first-order compressible structure   {h_gen - h_cond:.3f} bits/step ({100 * (h_gen - h_cond) / h_gen:.1f}%)")
    print("top 2-step chunks (share of tasks)  ", [(" > ".join(k), round(v / n, 4)) for k, v in c2.most_common(3)])
    print("top 3-step chunks (share of tasks)  ", [(" > ".join(k), round(v / n, 4)) for k, v in c3.most_common(3)])
    print(f"chunk hits per task, best 64 chunks  {sum(v for _, v in c2.most_common(64)) / n:.3f}")


if __name__ == "__main__":
    main()
