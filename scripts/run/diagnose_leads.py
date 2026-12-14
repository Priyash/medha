"""What limits each lead? The four-lead study's runs, instrumented (12 Dec).

    python scripts/run/diagnose_leads.py --arm reference --seeds 0 1 2 --cycles 40 --out results/leads

The same runs as scripts/run/ablate_leads.py (same configuration, same seeds: the reach series must match the earlier
study's exactly, and tests/test_diagnose_leads.py checks that instrumenting changes nothing), plus what that study
could not see:

capability   at the snapshot cycles, the system as it would be deployed (library as it is, policy refit on all its
             certified programs, a FIXED search budget) is tried on tasks of the world as it was at each snapshot
             cycle ("age"). The tasks are made once per seed from their own stream, so every arm meets the same
             ones. This is capability independent of how the run trained: the study's `reach` is measured on the
             run's own wake-time attempts, so an arm with a bigger wake budget gets a bigger reach by construction.
cover        for each task, the fewest symbols (primitive steps and library macros, matched exactly against the
             task's hidden steps) that write it. The search looks 4 symbols deep, so a task needing more than 4
             cannot be found at any budget: what the library covers. pass / cover separates the two limits:
             "the library lacks the structure" from "the search did not find structure the library has".
retention    the system at a later snapshot on the tasks of an earlier world: a drop is forgetting, no drop with a
             low score on the new world is failure to absorb.
phases       search evaluations spent while learning (wake) and while evaluating (sealed, probe), exactly. The
             study's `search_evals` sums the cumulative counter over cycles (a time integral, not a total).
series       per cycle: solve rate by depth near the frontier, library size, admissions, probe results.
policy       how much of the search policy's mass, and of its training programs, is macros.
"""

import argparse
import copy
import json
import math
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ablate_leads import metrics  # noqa: E402

from medha.compounding.backends import NullBackend  # noqa: E402
from medha.compounding.depth import BOUND  # noqa: E402
from medha.compounding.dsl import TaskGenerator  # noqa: E402
from medha.compounding.leads import ARMS, lead_config  # noqa: E402
from medha.compounding.loop import CACRun  # noqa: E402

DEPTHS = (2, 4, 6, 8, 10, 12, 14, 16, 20)
PER = 5                      # tasks per depth, per world age
BUDGET = 600                 # the deployed search budget (the sealed and probe budget of the study)
BIG_BUDGET = 2400            # tried at the last snapshot only: is the limit the budget?
TEST_TRIES = 600             # draws per test task. Some worlds make no informative task at a depth: a young one at
                             # depth 20, and seed 10's, which never grows past its 8 routines of 2-3 steps (the first
                             # instrumented chunks died on such a task after 20,000 draws). That depth is skipped
                             # for the age, the same for every arm, since the stream and the world are the seed's own


def min_symbols(steps: tuple, bodies: list[tuple]) -> int:
    """The fewest symbols that write `steps` exactly: each symbol's body (a primitive step, or a macro's steps) must
    match the steps at its position. Primitive steps always match, so there is always an answer."""
    n = len(steps)
    best = [0] + [10 ** 9] * n
    for i in range(n):
        if best[i] >= 10 ** 9:
            continue
        for b in bodies:
            j = i + len(b)
            if j <= n and steps[i:j] == b and best[i] + 1 < best[j]:
                best[j] = best[i] + 1
    return best[n]


class DiagRun(CACRun):
    """CACRun plus the measurements above. It only reads the run's state, never changes it: the tasks it tests on
    come from a stream of their own, the search it tries is deterministic, and it restores the evaluation counter."""

    def __init__(self, *args, snaps=(10, 20, 30, 40), dsnaps=(5, 15, 25, 35), depths=DEPTHS, per=PER, **kw):
        """snaps: cycles at which every snapshot age is tried (the system of cycle t on the world of cycle a, for
        each a in snaps: forward, retention). dsnaps: cycles at which only the world of that cycle is tried, to see
        capability over time at a finer step."""
        super().__init__(*args, **kw)
        self.snaps, self.depths, self.per = tuple(snaps), tuple(depths), per
        self.dsnaps = tuple(c for c in dsnaps if c not in self.snaps and c <= self.cfg.cycles)
        self.phase_evals = {"wake": 0, "eval": 0}
        self.series: list[dict] = []
        self.capability: list[dict] = []
        self.policy_series: list[dict] = []
        BOUND["hits"] = 0
        self._policy_after_refit: dict = {}
        self.skipped: dict[int, int] = {}
        self._tests: dict | None = None

    def _attempts(self, tasks, samples, sequential=False, learn=True, budget=None):
        before = self.channel.evals if self.channel else 0
        yield from super()._attempts(tasks, samples, sequential, learn, budget)
        if self.channel:
            self.phase_evals["wake" if learn else "eval"] += self.channel.evals - before

    def cycle(self, c: int) -> dict:
        r = super().cycle(c)
        near = r["reach"] + 4
        self.series.append({"c": c, "rate": {d: round(v, 3) for d, v in self._rate().items() if d <= near},
                            "library": r["library"], "macros": r["macros"], "admitted": r["admitted"],
                            "train_solved": r["train_solved"], "sealed": r["sealed_solve_rate"], "probe": r["probe"],
                            "evals": r["search_evals"], "steps": r.get("search_steps", 0),
                            "admission_evals": r.get("admission_evals", 0), "retired": len(r.get("retired", [])),
                            "audit": r.get("audit", {})})
        if self.channel is not None and (c in self.snaps or c in self.dsnaps):
            self.capability += self._capability(c, self.snaps if c in self.snaps else (c,))
            self.policy_series.append({"c": c, **self._policy_after_refit})
        return r

    def _test_sets(self) -> dict:
        if self._tests is None:
            cfg = self.cfg
            extra = {"ladder_width": cfg.ladder_width} if cfg.grammar == "ladder" else {}
            if cfg.grammar == "ladder" and cfg.ladder_len:
                extra["ladder_len"] = cfg.ladder_len
            gen = TaskGenerator(1000 * self.seed + 6, grammar=cfg.grammar, grammar_seed=self.seed,
                                irreducible=cfg.irreducible, depth_cap=cfg.depth_cap, whole=cfg.world_whole, **extra)
            gen.MAX_TRIES = TEST_TRIES
            grown, self._tests = 0, {}
            for age in sorted(set(self.snaps) | set(self.dsnaps)):   # the world of cycle `age` has been grown age - 1 times
                while grown < cfg.world_offset + age - 1:
                    gen.grow(cfg.world_grow)
                    grown += 1
                tasks = []
                for d in self.depths:
                    for k in range(self.per):
                        try:
                            tasks.append((d, gen.task(d)))
                        except RuntimeError:        # this world makes none at this depth: skip the rest of the depth too
                            self.skipped[age] = self.skipped.get(age, 0) + self.per - k
                            break
                self._tests[age] = tasks
        return self._tests

    def _capability(self, c: int, ages) -> list[dict]:
        ch = self.channel
        saved = None
        if self.arm != "frozen" and self.cfg.search_learn:
            # Tried with the policy the next cycle will refit from the same programs. The bigram refit is idempotent; a
            # conditioned policy is retrained from fresh dreams and a seeded shuffle, so the policies and the generator
            # are kept as they were and put back after: the measurement leaves the run exactly as it was.
            saved = (copy.deepcopy(ch.policy), copy.deepcopy(ch.cond), ch._rng.getstate())
            ch.refit()
        self._policy_after_refit = self.policy_state()      # what the earlier studies recorded: the policy once refit
        try:
            return self._capability_rows(c, ages)
        finally:
            if saved is not None:
                ch.policy, ch.cond = saved[0], saved[1]
                ch._rng.setstate(saved[2])

    def _capability_rows(self, c: int, ages) -> list[dict]:
        ch = self.channel
        syms = ch.symbols()
        bodies = [s.body for s in syms]
        last = c == max(self.snaps)
        out = []
        for age in ages:
            tasks = self._test_sets()[age]
            row = {"t": c, "age": age, "depth": [], "pass": [], "cover": []}
            if last and age == c:
                row["pass_big"] = []
            for d, task in tasks:
                p = ch.searcher(BUDGET).solve(task.examples, syms)
                row["depth"].append(d)
                row["pass"].append(int(p is not None and ch.verifies(p, task)))
                row["cover"].append(min_symbols(tuple(str(s) for s in task.steps), bodies))
                if "pass_big" in row:
                    q = ch.searcher(BIG_BUDGET).solve(task.examples, syms)
                    row["pass_big"].append(int(q is not None and ch.verifies(q, task)))
            out.append(row)
        return out

    def policy_state(self) -> dict:
        ch = self.channel
        if ch is None:
            return {}
        syms, names = ch.symbols(), set(ch.bodies)
        n = len(syms)
        mass = sum(math.exp(-ch.policy.cost("<s>", s.name, n)) for s in syms if s.name in ch.macros)
        window = ch.certified[-ch.window:] if ch.window else ch.certified
        toks = [t for p in window for t in p]
        everything = [t for p in ch.certified for t in p]
        share = lambda xs: sum(t in names for t in xs) / len(xs) if xs else 0.0  # noqa: E731
        return {"macro_mass_at_start": round(mass, 4), "macro_token_share_fit": round(share(toks), 4),
                "macro_token_share_all": round(share(everything), 4), "certified": len(ch.certified),
                "window": ch.window}

    def diagnostics(self) -> dict:
        ch = self.channel
        macros = {n: {"len": len(m.body), "uses": self.library.entries[n].uses if n in self.library.entries else 0}
                  for n, m in (ch.macros.items() if ch else [])}
        return {"snaps": list(self.snaps), "dsnaps": list(self.dsnaps), "depths": list(self.depths), "per": self.per, "budget": BUDGET,
                "big_budget": BIG_BUDGET, "capability": self.capability, "series": self.series,
                "phase_evals": self.phase_evals, "total_evals": ch.evals if ch else 0, "macros": macros,
                "policy": self._policy_after_refit or self.policy_state(), "policy_series": self.policy_series,
                "bound_hits": BOUND["hits"],
                "skipped": self.skipped}


def snap_cycles(cycles: int) -> tuple[list[int], list[int]]:
    """Where to measure: the snaps a quarter of the run apart and the finer dsnaps between them. For 40 cycles this is
    the 10, 20, 30, 40 and 5, 15, 25, 35 of the first studies; 80 cycles give 20, 40, 60, 80 and 10, 30, 50, 70."""
    return [cycles * i // 4 for i in (1, 2, 3, 4)], [cycles * (2 * i - 1) // 8 for i in (1, 2, 3, 4)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seeds", type=int, nargs="+", required=True)
    ap.add_argument("--cycles", type=int, default=40)
    ap.add_argument("--snaps", type=int, nargs="+", default=None,
                    help="cycles at which every snapshot age is tried (default: a quarter of the run apart)")
    ap.add_argument("--dsnaps", type=int, nargs="*", default=None,
                    help="cycles at which only the world of that cycle is tried (default: between the snaps)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.snaps = a.snaps or snap_cycles(a.cycles)[0]
    a.dsnaps = snap_cycles(a.cycles)[1] if a.dsnaps is None else a.dsnaps
    out = Path(a.out) / a.arm
    out.mkdir(parents=True, exist_ok=True)
    failed = []
    for seed in a.seeds:
        try:
            one(a, out, seed)
        except Exception as e:  # noqa: BLE001 - one seed's failure must not lose the chunk's other seeds
            failed.append(seed)
            print(f"[{a.arm} s{seed}] FAILED: {type(e).__name__}: {e}", flush=True)
    if failed:
        sys.exit(f"seeds that failed: {failed}")


def one(a, out, seed):
    t = time.time()
    random.seed(seed)
    run = DiagRun(lead_config(a.arm, a.cycles), "cac", seed, out / "records", backend=NullBackend(),
                  snaps=[s for s in a.snaps if s <= a.cycles], dsnaps=[s for s in a.dsnaps if s <= a.cycles])
    record = run.run(log=lambda *_: None)
    m = metrics(record, time.time() - t)
    m["arm"] = a.arm
    m["diag"] = run.diagnostics()
    (out / f"s{seed}.json").write_text(json.dumps(m))
    (out / "records" / f"cac__s{seed}.json").unlink(missing_ok=True)
    cap = [r for r in m["diag"]["capability"] if r["t"] == r["age"] == max(run.snaps)]
    print(f"[{a.arm} s{seed}] late reach {m['late_reach']:.2f}, deployed pass at the end "
          f"{(sum(cap[0]['pass']) / len(cap[0]['pass'])) if cap else float('nan'):.2f}, "
          f"evals wake {run.phase_evals['wake']} eval {run.phase_evals['eval']}, {m['seconds']:.0f} s", flush=True)


if __name__ == "__main__":
    main()
