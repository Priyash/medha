"""Absorption funnel: where does each arriving concept get lost?

For every concept that arrives during a run, look at the cycles from its arrival to `horizon` cycles later and
classify it by the furthest stage a behaviourally equivalent chunk (same fingerprint on the run's probes) reached:
    covered-before  already in the library when it arrived (a covered parent or an equivalent earlier token)
    never-candidate never among the mined candidates (segmentation, count, or rank)
    prescreen-reject a candidate, but every attempt failed the 4-task pre-screen
    gate-reject     passed a pre-screen at least once, but rejected by the full gate
    admitted        admitted within the horizon

    python3 -I research/diag_absorption_funnel.py results/cac_scale_sim_v22_deep deep ARM [ARM ...]
"""

from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cac_scale_sim as m  # noqa: E402


def world_for(name: str, seed: int, n_concepts: int):
    if name == "deep":
        return m.GrammarWorld(seed, n_concepts=n_concepts, p_existing=0.75, len_every=4)
    return m.GrammarWorld(seed, n_concepts=n_concepts)


def funnel(run: dict, world_name: str, horizon: int = 4) -> Counter:
    seed = run["seed"]
    world = world_for(world_name, seed, run["cfg"].get("n_concepts", 64))
    probes = m.reachable_probes(random.Random(99_000 + seed), 16)
    name_to_idx = {n: i for i, n in enumerate(m.STEP_NAMES)}

    def fp_names(names):
        return m.run_many(tuple(name_to_idx[n] for n in names), probes)

    def fp_idx(idx):
        return m.run_many(tuple(idx), probes)

    cycles = run["cycles"]
    out = Counter()
    lib_fp: set = set()                       # library fingerprints as of the start of each cycle
    lib_by_cycle = []
    for c in cycles:
        lib_by_cycle.append(set(lib_fp))
        for a in c["admitted"]:
            lib_fp.add(fp_names(a))
        for p in c["pruned"]:
            lib_fp.discard(fp_names(p))
    n0 = world.n0
    for t, c in enumerate(cycles):
        concept = world.concepts[n0 + t - 1] if t > 0 else None    # the concept that became available at cycle t
        if concept is None or t + horizon > len(cycles):
            continue
        k = fp_idx(concept)
        if k in lib_by_cycle[t]:
            out["covered-before"] += 1
            continue
        stage = "never-candidate"
        for u in range(t, t + horizon):
            cu = cycles[u]
            if any(fp_idx(ch) == k for ch in cu["candidates"]):
                stage = max(stage, "prescreen-reject", key=ORDER.index)
            for r in cu["rejected"]:
                if fp_idx(r["chunk"]) == k and not r.get("prescreen"):
                    stage = max(stage, "gate-reject", key=ORDER.index)
            if any(fp_names(a) == k for a in cu["admitted"]):
                stage = "admitted"
        out[stage] += 1
    return out


ORDER = ["never-candidate", "prescreen-reject", "gate-reject", "admitted"]


def main() -> None:
    d, world_name, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    for arm in arms:
        tot = Counter()
        files = sorted(d.glob(f"{world_name}__{arm}__s*.json"))
        for f in files:
            tot += funnel(json.loads(f.read_text()), world_name)
        n = sum(tot.values())
        cols = ["covered-before"] + ORDER
        print(f"{arm:24s} {len(files)} seeds, {n} concept arrivals: " +
              "  ".join(f"{k} {tot[k]} ({tot[k] / max(1, n):.0%})" for k in cols))


if __name__ == "__main__":
    main()
