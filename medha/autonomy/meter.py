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
    if not vals:          # every resample degenerate (e.g. a constant regressor): no CI
        return _ols(xs, ys), float("nan"), float("nan")
    return _ols(xs, ys), vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


@dataclass
class UnboundednessMeter:
    cycles: list = field(default_factory=list)

    def record(self, verified_bits: float, compute: float, sealed_score: float, depth_cost_slope: float | None = None):
        self.cycles.append({"t": len(self.cycles) + 1, "bits": verified_bits, "compute": compute,
                            "score": sealed_score, "slope": depth_cost_slope})

    def information(self):
        """C1 on CUMULATIVE verified bits S_T (zero-information cycles count): fit S_T ~ T^b over the second
        half of the run. V_t ~ t^a gives b = a + 1, so V is not summable iff b > 0; a drying stream shows
        b -> 0. Uses the second half so early growth cannot mask a late plateau."""
        cum, pts = 0.0, []
        for c in self.cycles:
            cum += c["bits"]
            if cum > 0:
                pts.append((math.log(c["t"]), math.log(cum)))
        pts = pts[len(pts) // 2:]
        if len(pts) < 4:
            return None
        b, lo, hi = _boot(*zip(*pts))
        return {"exponent": b - 1, "cumulative_exponent": b, "ci": (lo - 1, hi - 1), "not_summable": lo > 0.1}

    def reach(self):
        """C2: trend of the depth-cost slope over cycles (negative = reach getting cheaper)."""
        pts = [(c["t"], c["slope"]) for c in self.cycles if c["slope"] is not None]
        if len(pts) < 4:
            return None
        b, lo, hi = _boot(*zip(*pts))
        return {"trend": b, "ci": (lo, hi), "improving": hi < 0}

    def capacity(self, tolerance: float = 0.0, window: int = 1):
        """C3: the sealed frontier never drops by more than `tolerance` below its running best, measured on a
        moving average of `window` cycles (so a noisy sealed estimate is not read as forgetting). With
        governance's exact rollback in the loop, drops should be 0 even at tolerance 0."""
        scores = [c["score"] for c in self.cycles]
        sm = [sum(scores[max(0, i - window + 1):i + 1]) / len(scores[max(0, i - window + 1):i + 1])
              for i in range(len(scores))]
        best, drops, worst = -math.inf, 0, 0.0
        for v in sm:
            drops += v < best - tolerance - 1e-9
            worst = max(worst, best - v if best > -math.inf else 0.0)
            best = max(best, v)
        return {"drops": drops, "monotone": drops == 0, "largest_drop": worst}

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

    def report(self, tolerance: float = 0.0, window: int = 1) -> dict:
        rep = {"cycles": len(self.cycles), "C1_information": self.information(), "C2_reach": self.reach(),
               "C3_capacity": self.capacity(tolerance, window), "C4_returns": self.returns()}
        ok = [rep["C1_information"] and rep["C1_information"]["not_summable"],
              rep["C3_capacity"]["monotone"], rep["C4_returns"] and rep["C4_returns"]["positive"]]
        rep["unbounded_so_far"] = all(bool(x) for x in ok)
        return rep
