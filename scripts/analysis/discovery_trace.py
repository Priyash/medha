"""Where does the loop lose the world's newest routines? A trace of discovery (13 Dec).

    python scripts/analysis/discovery_trace.py ARM SEED [CYCLES]          (ARM: any lead arm, e.g. cond-topk-prefix-anchored)

One run of the loop, instrumented only by reading: the symbolic sleep's candidates and decisions are classified against
the generator's own routines. For every routine of the world (a "true routine") it asks, in order:

  supported   at its last sleep before it aged out, did >= 3 of the programs the miner was given contain the routine
              whole (contiguous steps)? A miner that needs 3 programs cannot propose what fewer programs show.
  proposed    did a miner or the composition step put exactly this chunk on the table for admission?
  admitted    did admission accept it?
  kept        is it in the library at the end?

and so it separates four ways to lose a routine: never SEEN in solved programs (the supply: you cannot learn from
programs you cannot write), seen but never PROPOSED (the miner), proposed but REJECTED (admission), admitted but
REMOVED (eviction). The same table for the routines' prefixes (a task is cut at its depth, so most show only a prefix).
Age is how many cycles ago the routine was born; the rows are by age group, because a routine born last cycle has had
one sleep to be found and one born ten cycles ago has had ten.

ADMISSION=1 adds a probe that changes nothing: at every sleep the six newest true routines the library does not hold are
put through the loop's own admission (same validation tasks, same search, same baseline) and the verdict is recorded, but
they are not added and the evaluations are not charged. If they fail the gate it is the gate, not the miner, that keeps the
world's structure out.
"""
import json
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from medha.compounding.backends import NullBackend  # noqa: E402
from medha.compounding.leads import lead_config  # noqa: E402
from medha.compounding.loop import CACRun  # noqa: E402
from medha.compounding.symbolic import expand, macro_name  # noqa: E402

GROUPS = ((0, 5), (5, 10), (10, 20), (20, 41))        # routine age in cycles when looked at (end of the run)


def contains(prog, chunk) -> bool:
    n = len(chunk)
    return any(tuple(prog[i:i + n]) == chunk for i in range(len(prog) - n + 1))


class TraceRun(CACRun):
    """CACRun that records, per cycle, what the symbolic sleep proposed and decided, and what the miner was shown."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.trace: list[dict] = []
        self.n0 = None
        self.best_support: dict[int, int] = {}         # routine -> most programs that held it whole in one sleep
        self.best_prefix_support: dict[int, int] = {}  # ... that held its first 4 steps (what a short task shows)
        self.proposed: dict[int, str] = {}              # routine -> "exact" the first time that was proposed
        self.admitted_at: dict[int, int] = {}
        self.removed_at: dict[int, int] = {}
        self.prefix_proposed: dict[int, int] = {}       # routine -> longest proper prefix proposed (steps)
        self.prefix_admitted: dict[int, int] = {}

    def _routines(self):
        return [tuple(str(s) for s in r) for r in self.train.routines]

    def born(self, k: int, c_now: int) -> int:
        return 1 if k < self.n0 else 2 + (k - self.n0) // self.cfg.world_grow

    def _symbolic_sleep(self, c, validation):
        if self.n0 is None:
            self.n0 = len(self.train.routines) - self.cfg.world_grow * max(0, c - 1)
        ch = self.channel
        routines = self._routines()
        recent = ch.certified[-self.cfg.symbolic_window:]
        progs = [expand(p, ch.bodies) for p in recent]
        for k, r in enumerate(routines):
            s = sum(contains(p, r) for p in progs)
            self.best_support[k] = max(self.best_support.get(k, 0), s)
            if len(r) > 4:
                sp = sum(contains(p, r[:4]) for p in progs)
                self.best_prefix_support[k] = max(self.best_prefix_support.get(k, 0), sp)
        lib_before = set(self.library.entries)
        out = super()._symbolic_sleep(c, validation)
        n_kept = len(self.library.entries)
        by_chunk = {r: k for k, r in enumerate(routines)}
        composed = set(getattr(self, "_composed", []))
        row = {"c": c, "supply": len(progs), "proposed": 0, "exact": 0, "prefix": 0, "admitted": 0, "rejected": 0,
               "reasons": {}, "library": n_kept, "composed": 0, "composed_admitted": 0,
               "composition_evals": getattr(self, "_composition_evals", 0), "failed": len(getattr(self, "_failed", []) or [])}
        self._composed = []
        for d in out[1]:
            chunk = tuple(d["chunk"])
            row["proposed"] += 1
            row["admitted"] += bool(d["admitted"])
            if chunk in composed:
                row["composed"] += 1
                row["composed_admitted"] += bool(d["admitted"])
            row["rejected"] += not d["admitted"]
            row["reasons"][d["reason"]] = row["reasons"].get(d["reason"], 0) + 1
            k = by_chunk.get(chunk)
            if k is not None:
                row["exact"] += 1
                self.proposed.setdefault(k, "exact")
                if d["admitted"]:
                    self.admitted_at.setdefault(k, c)
            else:
                for k2, r in enumerate(routines):
                    if len(chunk) < len(r) and r[:len(chunk)] == chunk:
                        row["prefix"] += 1
                        if len(chunk) > self.prefix_proposed.get(k2, 0):
                            self.prefix_proposed[k2] = len(chunk)
                        if d["admitted"] and len(chunk) > self.prefix_admitted.get(k2, 0):
                            self.prefix_admitted[k2] = len(chunk)
        for action, name, cyc in self.library.ledger:
            if action == "remove" and cyc == c and name in lib_before | {macro_name(r) for r in routines}:
                for k, r in enumerate(routines):
                    if macro_name(r) == name:
                        self.removed_at[k] = c
        if os.environ.get("ADMISSION") and validation is not None and self.sym_admission is not None:
            row["probe"] = self._admission_probe(c, validation, routines)
        if os.environ.get("RUNGS") and validation is not None and self.sym_admission is not None:
            row["rungs"] = self._rung_probe(c, validation, routines)
        self.trace.append(row)
        return out

    def _admission_probe(self, c, validation, routines):
        """The six newest true routines not in the library, judged by the loop's own admission (nothing is added)."""
        ch, spent = self.channel, self.sym_admission.evals
        baseline = self.sym_admission.baseline(validation)
        res = []
        newest = [k for k in range(len(routines) - 1, -1, -1) if macro_name(routines[k]) not in self.library.entries][:6]
        for k in newest:
            chunk = routines[k]
            name = macro_name(chunk)
            d = self.sym_admission.decide(name, ch.make_symbol(name, chunk), validation, baseline, 0.0)
            res.append({"k": k, "born": self.born(k, c), "len": len(chunk), "admitted": bool(d.admitted),
                        "reason": d.reason, "base_solved": d.evidence["base_solved"], "solved": d.evidence["solved"],
                        "base_evals": d.evidence["base_evals"], "evals": d.evidence["evals"], "uses": d.evidence["uses"]})
        self.sym_admission.evals = spent
        return res

    def _rung_probe(self, c, validation, routines):
        """Is the gate what stops the ladder? For each of the 12 newest true routines, find the longest macro the library holds
        that does what a prefix of the routine does, and put that prefix extended by 3 and by 6 steps (and the routine whole)
        through the loop's own admission. Nothing is added and nothing is charged. A rung the gate refuses is a rung the
        miner could propose all day without effect; one it accepts is a rung the miner never proposed."""
        from medha.compounding.symbolic import _same_function
        ch, spent = self.channel, self.sym_admission.evals
        baseline = self.sym_admission.baseline(validation)
        have = [tuple(str(x) for x in m.body) for m in ch.macros.values() if len(m.body) >= 4]
        out = []
        for k in range(len(routines) - 1, max(-1, len(routines) - 13), -1):
            r = routines[k]
            base = 0
            for m in sorted(have, key=len, reverse=True):
                if len(m) < len(r) and _same_function(m, r[:len(m)]):
                    base = len(m)
                    break
            for label, n in (("+3", base + 3), ("+6", base + 6), ("whole", len(r))):
                if n > len(r) or (label != "whole" and n >= len(r)) or n < 4:
                    continue
                chunk = r[:n]
                name = macro_name(chunk)
                if name in self.library.entries:
                    continue
                d = self.sym_admission.decide(name, ch.make_symbol(name, chunk), validation, baseline, 0.0)
                out.append({"k": k, "born": self.born(k, c), "have": base, "rung": label, "len": n, "of": len(r),
                            "admitted": bool(d.admitted), "reason": d.reason, "base_solved": d.evidence["base_solved"],
                            "solved": d.evidence["solved"], "base_evals": d.evidence["base_evals"],
                            "evals": d.evidence["evals"], "uses": d.evidence["uses"]})
        self.sym_admission.evals = spent
        return out


def summary(run: TraceRun, cycles: int) -> dict:
    routines = run._routines()
    names = {macro_name(r): k for k, r in enumerate(routines)}
    kept = {names[n] for n in run.library.entries if n in names}
    rows = {}
    for lo, hi in GROUPS:
        ks = [k for k in range(len(routines)) if lo <= cycles - run.born(k, cycles) < hi and run.born(k, cycles) >= 2]
        if not ks:
            continue
        f = lambda test: round(sum(map(test, ks)) / len(ks), 3)  # noqa: E731
        rows[f"age {lo}-{hi - 1}"] = {
            "routines": len(ks),
            "supported (>=3 programs hold it whole)": f(lambda k: run.best_support.get(k, 0) >= 3),
            "first 4 steps seen in >=3 programs": f(lambda k: run.best_prefix_support.get(k, 0) >= 3),
            "proposed whole": f(lambda k: k in run.proposed),
            "admitted whole": f(lambda k: k in run.admitted_at),
            "removed later": f(lambda k: k in run.removed_at),
            "kept at the end": f(lambda k: k in kept),
            "a prefix of 5+ steps proposed": f(lambda k: run.prefix_proposed.get(k, 0) >= 5),
            "a prefix of 5+ steps admitted": f(lambda k: run.prefix_admitted.get(k, 0) >= 5),
            "mean routine length": round(sum(len(routines[k]) for k in ks) / len(ks), 1),
        }
    return rows


def main():
    arm, seed = sys.argv[1], int(sys.argv[2])
    cycles = int(sys.argv[3]) if len(sys.argv) > 3 else 40
    random.seed(seed)
    out = Path(f"/tmp/trace/{arm}/s{seed}")
    out.mkdir(parents=True, exist_ok=True)
    run = TraceRun(lead_config(arm, cycles), "cac", seed, out, backend=NullBackend())
    run.run(log=lambda *_: None)
    res = {"arm": arm, "seed": seed, "cycles": cycles, "by_age": summary(run, cycles), "trace": run.trace}
    (out / "trace.json").write_text(json.dumps(res))
    print(f"[{arm} s{seed}] routines {len(run._routines())}, library {len(run.library.entries)}")
    for g, r in res["by_age"].items():
        print(f"  {g}: " + ", ".join(f"{k} {v}" for k, v in r.items()))
    tot = {k: sum(t[k] for t in run.trace) for k in ("proposed", "exact", "prefix", "admitted", "rejected")}
    print("  all sleeps:", tot)
    reasons: dict = {}
    for t in run.trace:
        for k, v in t["reasons"].items():
            reasons[k] = reasons.get(k, 0) + v
    print("  decisions by reason:", reasons)
    if any(t["composition_evals"] for t in run.trace):
        print("  composition: candidates", sum(t["composed"] for t in run.trace), "admitted",
              sum(t["composed_admitted"] for t in run.trace), "evals", sum(t["composition_evals"] for t in run.trace),
              "| failed training tasks per sleep", round(sum(t["failed"] for t in run.trace) / len(run.trace), 1))
    rungs = [q for t in run.trace for q in t.get("rungs", [])]
    if rungs:
        print(f"  RUNG PROBE: {len(rungs)} candidates over {len(run.trace)} sleeps (the library's longest prefix-equivalent macro of a "
              "routine, extended by 3 or 6 steps, or the routine whole), through the loop's own gate")
        for label in ("+3", "+6", "whole"):
            qs = [q for q in rungs if q["rung"] == label]
            if not qs:
                continue
            why: dict = {}
            for q in qs:
                why[q["reason"]] = why.get(q["reason"], 0) + 1
            print(f"    {label:5s} n={len(qs):3d}  pass {sum(q['admitted'] for q in qs) / len(qs):5.1%}  "
                  f"solved {sum(q['solved'] for q in qs) / len(qs):5.2f} vs {sum(q['base_solved'] for q in qs) / len(qs):5.2f}  "
                  f"evals {sum(q['evals'] for q in qs) / len(qs):6.0f} vs {sum(q['base_evals'] for q in qs) / len(qs):6.0f}  "
                  f"used {sum(q['uses'] > 0 for q in qs) / len(qs):5.1%}  mean length {sum(q['len'] for q in qs) / len(qs):4.1f}  {why}")
    probes = [q for t in run.trace for q in t.get("probe", [])]
    if probes:
        n = len(probes)
        print(f"  ADMISSION PROBE: {n} true-routine candidates over {len(run.trace)} sleeps, "
              f"{sum(q['admitted'] for q in probes)} pass the loop's own gate ({sum(q['admitted'] for q in probes) / n:.1%})")
        why: dict = {}
        for q in probes:
            why[q["reason"]] = why.get(q["reason"], 0) + 1
        print("  verdicts:", why)
        print("  solved with vs without (mean): "
              f"{sum(q['solved'] for q in probes) / n:.2f} vs {sum(q['base_solved'] for q in probes) / n:.2f} of 16; "
              f"evals {sum(q['evals'] for q in probes) / n:.0f} vs {sum(q['base_evals'] for q in probes) / n:.0f}; "
              f"used in {sum(q['uses'] > 0 for q in probes) / n:.1%} of the cases")


if __name__ == "__main__":
    main()
