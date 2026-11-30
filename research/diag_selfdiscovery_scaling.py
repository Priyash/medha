"""Does self-discovered structure grow with the richness of the domain?

Enumerates behaviourally distinct (canonical) programs up to length L for random subsets of the CAC primitive
steps of increasing size, using execution on reachable states with a confirmation pass (as in
research/cac_scale_sim.py). Reports the canonical fraction (distinct / all programs) and the effective
branching factor b_eff = canonical(L)^(1/L), per vocabulary size.

    python3 -I research/diag_selfdiscovery_scaling.py [--max-len 4] [--subsets 3]
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from cac_scale_sim import N_STEPS, STEP_FNS, reachable_probes, run_many  # noqa: E402


def canonical_counts(steps: list[int], max_len: int, seed: int, n_probes: int = 32, n_confirm: int = 256):
    probes = reachable_probes(random.Random(55_000 + seed), n_probes)
    confirm = reachable_probes(random.Random(77_000 + seed), n_confirm)
    owners = {tuple(probes): [()]}
    conf = {(): tuple(confirm)}
    frontier = {(): tuple(probes)}
    forbidden: set = set()
    counts = []
    for _ in range(max_len):
        nxt = {}
        for prog in sorted(frontier):
            outs = frontier[prog]
            for s in steps:
                cand = prog + (s,)
                if any(cand[len(cand) - L:] in forbidden for L in range(2, len(cand))):
                    continue
                new = tuple(STEP_FNS[s](x) for x in outs)
                group = owners.get(new)
                match = False
                if group:
                    co = run_many(cand, confirm)
                    for o in group:
                        if o not in conf:
                            conf[o] = run_many(o, confirm)
                        if conf[o] == co:
                            match = True
                            break
                if match:
                    forbidden.add(cand)
                else:
                    owners.setdefault(new, []).append(cand)
                    nxt[cand] = new
        frontier = nxt
        counts.append(len(nxt))
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-len", type=int, default=4)
    ap.add_argument("--subsets", type=int, default=3)
    a = ap.parse_args()
    print("vocab  " + "  ".join(f"frac@L{L}" for L in range(1, a.max_len + 1)) + "   b_eff@Lmax  (mean over subsets)")
    for v in (6, 10, 14, 18, N_STEPS):
        fr = [[0.0] * a.max_len for _ in range(a.subsets)]
        be = []
        for k in range(a.subsets):
            steps = sorted(random.Random(1000 * v + k).sample(range(N_STEPS), v)) if v < N_STEPS else list(range(N_STEPS))
            c = canonical_counts(steps, a.max_len, seed=k)
            fr[k] = [c[L] / v ** (L + 1) for L in range(a.max_len)]
            be.append(c[-1] ** (1 / a.max_len))
            if v == N_STEPS:
                fr, be = fr[:1], be[:1]
                break
        mean = [sum(r[L] for r in fr) / len(fr) for L in range(a.max_len)]
        print(f"{v:5d}  " + "  ".join(f"{m:7.3f}" for m in mean) + f"   {sum(be) / len(be):6.2f} (b_eff/vocab {sum(be) / len(be) / v:.2f})",
              flush=True)


if __name__ == "__main__":
    main()
