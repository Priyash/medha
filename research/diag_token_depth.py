"""Token depth: how many of the learner's own tokens does a newly arrived concept take?

Branching-process view (research_notes/CAC at scale/absorption_threshold.md): a concept made of k parts, each an
existing concept with probability r, absorbed with probability p, has expected token length growing like
(k r (1 - p))^depth. Token depth stays bounded as the world deepens iff p > 1 - 1/(k r). This script measures it.

For every cycle t it reconstructs the run's library (from the logged admissions and prunings), takes the concepts
that arrived in cycles t-3..t, and parses each into the fewest library tokens + primitives (a token matches any
chunk with the same fingerprint on the run's probes). Reports, per generation (seed means): mean token length tau
of recent concepts, their mean base length, and the eventual absorption rate p (fraction of arrived concepts that
are ever covered by the library within 4 cycles of arriving, or were covered on arrival).

    python3 -I research/diag_token_depth.py results/cac_scale_sim_v22_deep deep ARM [ARM ...]
"""

from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import cac_scale_sim as m  # noqa: E402
from diag_absorption_funnel import world_for  # noqa: E402

IDX = {n: i for i, n in enumerate(m.STEP_NAMES)}


def tau(concept: tuple, lib_fps: set, probes) -> int:
    """Fewest tokens: dp over the concept's base steps; a span is one token if its fingerprint is in the library."""
    n = len(concept)
    dp = [0] + [10 ** 9] * n
    for i in range(1, n + 1):
        dp[i] = dp[i - 1] + 1
        for j in range(0, i - 1):
            if dp[j] + 1 < dp[i] and m.run_many(concept[j:i], probes) in lib_fps:
                dp[i] = dp[j] + 1
    return dp[n]


def run_depth(run: dict, world_name: str, recent: int = 4, horizon: int = 4):
    seed = run["seed"]
    world = world_for(world_name, seed, run["cfg"].get("n_concepts", 64))
    probes = m.reachable_probes(random.Random(99_000 + seed), 16)
    oracle = run["arm"].startswith("oracle")
    lib: set = set()
    per_cycle = []
    for t, c in enumerate(run["cycles"]):
        for a in c["admitted"]:
            lib.add(m.run_many(tuple(IDX[x] for x in a), probes))
        for p in c["pruned"]:
            lib.discard(m.run_many(tuple(IDX[x] for x in p), probes))
        avail = world.available(t)
        lib_t = {m.run_many(x, probes) for x in avail} if oracle else lib
        new = avail[max(0, len(avail) - recent):]
        per_cycle.append((c["generation"], [tau(x, lib_t, probes) for x in new], [len(x) for x in new], set(lib_t)))
    # eventual absorption of each arrived concept (covered by the library within `horizon` cycles of arrival)
    hits = tries = 0
    by_window = defaultdict(lambda: [0, 0])          # arrival generation // 5 -> [absorbed, arrived]
    for t in range(1, len(per_cycle) - horizon):
        x = world.concepts[world.n0 + t - 1]
        k = m.run_many(x, probes)
        tries += 1
        h = any(k in per_cycle[u][3] for u in range(t, t + horizon))
        hits += h
        w = by_window[per_cycle[t][0] // 5]
        w[0] += h
        w[1] += 1
    return per_cycle, hits / max(1, tries), dict(by_window)


def main() -> None:
    d, world_name, arms = Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
    for arm in arms:
        files = sorted(d.glob(f"{world_name}__{arm}__s*.json"))
        if not files:
            continue
        by_g_tau, by_g_len, ps = defaultdict(list), defaultdict(list), []
        win = defaultdict(lambda: [0, 0])
        for f in files:
            pc, p, bw = run_depth(json.loads(f.read_text()), world_name)
            ps.append(p)
            for k, (a, b) in bw.items():
                win[k][0] += a
                win[k][1] += b
            g_tau, g_len = defaultdict(list), defaultdict(list)
            for g, ts, ls, _ in pc:
                g_tau[g] += ts
                g_len[g] += ls
            for g in g_tau:
                by_g_tau[g].append(sum(g_tau[g]) / len(g_tau[g]))
                by_g_len[g].append(sum(g_len[g]) / len(g_len[g]))
        G = sorted(by_g_tau)
        mt = [sum(by_g_tau[g]) / len(by_g_tau[g]) for g in G]
        ml = [sum(by_g_len[g]) / len(by_g_len[g]) for g in G]
        print(f"{arm:22s} {len(files)} seeds  p(absorbed<=4 cycles) {sum(ps) / len(ps):.2f}   "
              f"tau by gen: {' '.join(f'{x:.2f}' for x in mt)}   (base length {ml[0]:.1f} -> {ml[-1]:.1f})")
        print(f"{'':22s} p by arrival window: " + "  ".join(
            f"g{5 * k}-{5 * k + 4} {a / b:.2f}" for k, (a, b) in sorted(win.items()) if b))


if __name__ == "__main__":
    main()
