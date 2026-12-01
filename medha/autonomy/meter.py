"""UnboundednessMeter: turns "unbounded self-evolution" into numbers that can fail (Governance).

The four conditions for a horizon that keeps growing (research_notes/Unbounded.md):
  C1 information  new VERIFIED information per cycle V_t is not summable: fit V_t ~ t^a; need a > -1
  C2 reach        reach cost grows sub-exponentially with depth: the depth-cost slope must fall over time
  C3 capacity     no accumulated interference: the sealed frontier never drops (exact rollback guarantees
                  it for slots; generations must earn it)
  C4 returns      r = elasticity of capability with respect to cumulative verified input; r > 0 with C1 is
                  unbounded (no ceiling), r >= 1 is compounding
Every estimate has a bootstrap CI over cycles. The meter reads only governance-owned quantities (sealed
scores, verified bits from the ledger, compute), never anything the loop reports about itself.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def _ols(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else float("nan")


def _boot(xs, ys, n=2000, seed=0):
    rng, idx = random.Random(seed), list(range(len(xs)))
    vals = []
    for _ in range(n):
        s = [rng.choice(idx) for _ in idx]
        bx, by = [xs[i] for i in s], [ys[i] for i in s]
        if len(set(bx)) > 1:
            vals.append(_ols(bx, by))
    vals.sort()
    return _ols(xs, ys), vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


@dataclass
class UnboundednessMeter:
    cycles: list = field(default_factory=list)

    def record(self, verified_bits: float, compute: float, sealed_score: float, depth_cost_slope: float | None = None):
        self.cycles.append({"t": len(self.cycles) + 1, "bits": verified_bits, "compute": compute,
                            "score": sealed_score, "slope": depth_cost_slope})

    def information(self):
        """C1: exponent a of V_t ~ t^a on cycles with V_t > 0. Not summable iff a > -1."""
        pts = [(math.log(c["t"]), math.log(c["bits"])) for c in self.cycles if c["bits"] > 0]
        if len(pts) < 4:
            return None
        a, lo, hi = _boot(*zip(*pts))
        return {"exponent": a, "ci": (lo, hi), "not_summable": lo > -1}

    def reach(self):
        """C2: trend of the depth-cost slope over cycles (negative = reach getting cheaper)."""
        pts = [(c["t"], c["slope"]) for c in self.cycles if c["slope"] is not None]
        if len(pts) < 4:
            return None
        b, lo, hi = _boot(*zip(*pts))
        return {"trend": b, "ci": (lo, hi), "improving": hi < 0}

    def capacity(self):
        """C3: the sealed frontier is monotone (running max never exceeded by a later drop)."""
        best, drops = -math.inf, 0
        for c in self.cycles:
            drops += c["score"] < best - 1e-9
            best = max(best, c["score"])
        return {"drops": drops, "monotone": drops == 0}

    def returns(self):
        """C4: r = d log(capability) / d log(cumulative verified input)."""
        cum, pts = 0.0, []
        for c in self.cycles:
            cum += c["bits"]
            if cum > 0 and c["score"] > 0:
                pts.append((math.log(cum), math.log(c["score"])))
        if len(pts) < 4:
            return None
        r, lo, hi = _boot(*zip(*pts))
        return {"r": r, "ci": (lo, hi), "positive": lo > 0, "compounding": lo >= 1}

    def report(self) -> dict:
        rep = {"cycles": len(self.cycles), "C1_information": self.information(), "C2_reach": self.reach(),
               "C3_capacity": self.capacity(), "C4_returns": self.returns()}
        ok = [rep["C1_information"] and rep["C1_information"]["not_summable"],
              rep["C3_capacity"]["monotone"], rep["C4_returns"] and rep["C4_returns"]["positive"]]
        rep["unbounded_so_far"] = all(bool(x) for x in ok)
        return rep
