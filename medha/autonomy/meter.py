"""UnboundednessMeter: turns "unbounded self-evolution" into numbers that can fail (Governance).

The four conditions for a horizon that keeps growing (research/archive/notes/Unbounded.md):
  C1 information  new VERIFIED information per cycle V_t is not summable: fit V_t ~ t^a; need a > -1
  C2 reach        reach cost grows sub-exponentially with depth: the depth-cost slope must fall over time
  C3 capacity     no accumulated interference: the sealed frontier never drops (exact rollback guarantees
                  it for slots; generations must earn it)
  C4 returns      r = elasticity of capability with respect to cumulative verified input; r > 0 with C1 is
                  unbounded (no ceiling), r >= 1 is compounding
Every estimate has a bootstrap CI over cycles. The meter reads only governance-owned quantities (sealed
scores, verified bits from the ledger, compute), never anything the loop reports about itself.

Version 2 (9 Dec). Version 1 could not fail where it mattered. Its C1 bits were each solve's surprise against
the recent solve rate, so they stayed positive for any solver: C1 passed in 100% of simulated runs even for a
FROZEN learner. A learner that rose to a plateau by cycle 5 was "unbounded so far" in 46% of runs, and a
saturating one in 99%, because C4 was fit over all cycles (early growth hid a late plateau), compute was
never used, and the bootstrap treated autocorrelated cumulative points as independent. Now:
  C1  uses `novel_bits` when the loop gives them: bits from solves BEYOND the best reach so far, credited only
      while the solve rate at that depth is still improving. It fails outright if the last quarter of the run
      adds nothing.
  C4  is the elasticity of the FRONTIER (reach) with respect to cumulative compute, fit on the second half only.
  Both bootstraps resample contiguous blocks of cycles. `basis` records what was measured. Without a frontier
  or novel bits (older callers), C4 falls back to the sealed score and C1 to verified bits.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field


def _ols(xs, ys):
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    den = sum((x - mx) ** 2 for x in xs)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den if den else float("nan")


def _boot(xs, ys, n=2000, seed=0, block: int = 3):
    """OLS slope with a moving-block bootstrap CI: contiguous blocks of `block` points are resampled, so the
    autocorrelation of cumulative series is not mistaken for independent evidence (block=1: the plain bootstrap)."""
    rng, m = random.Random(seed), len(xs)
    block = max(1, min(block, m))
    starts = list(range(m - block + 1))
    vals = []
    for _ in range(n):
        s: list[int] = []
        while len(s) < m:
            b = rng.choice(starts)
            s.extend(range(b, b + block))
        s = s[:m]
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

    def record(self, verified_bits: float, compute: float, sealed_score: float, depth_cost_slope: float | None = None,
               frontier: float | None = None, novel_bits: float | None = None):
        """frontier: a capability with no ceiling of its own (the loop's reach). novel_bits: verified bits beyond
        the best frontier so far, credited only while that depth is still improving (see the module docstring)."""
        self.cycles.append({"t": len(self.cycles) + 1, "bits": verified_bits, "compute": compute,
                            "score": sealed_score, "slope": depth_cost_slope, "frontier": frontier,
                            "novel": novel_bits})

    def _basis(self) -> dict:
        return {"information": "novel" if any(c.get("novel") is not None for c in self.cycles) else "verified",
                "capability": "frontier" if any(c.get("frontier") is not None for c in self.cycles) else "sealed",
                "compute": "compute" if any(c["compute"] for c in self.cycles) else "cycles"}

    def information(self):
        """C1 on CUMULATIVE information S_T (zero-information cycles count): fit S_T ~ T^b over the second half
        of the run. V_t ~ t^a gives b = a + 1, so V is not summable iff b > 0; a drying stream shows b -> 0. Uses
        the second half so early growth cannot mask a late plateau, and fails if the last quarter adds nothing."""
        key = "novel" if self._basis()["information"] == "novel" else "bits"
        vals = [c.get(key) or 0.0 for c in self.cycles]
        cum, pts = 0.0, []
        for c, v in zip(self.cycles, vals):
            cum += v
            if cum > 0:
                pts.append((math.log(c["t"]), math.log(cum)))
        pts = pts[len(pts) // 2:]
        if len(pts) < 4:
            return None
        b, lo, hi = _boot(*zip(*pts))
        tail = vals[-max(1, len(vals) // 4):]
        dried = sum(tail) <= 0
        return {"exponent": b - 1, "cumulative_exponent": b, "ci": (lo - 1, hi - 1), "basis": key,
                "dried_up": dried, "not_summable": lo > 0.1 and not dried}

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
        """C4: r = d log(capability) / d log(cumulative compute) over the SECOND HALF of the run. Capability is
        the frontier when the loop reports one (log(1 + reach)), else the sealed score; compute is the recorded
        compute, else the cycle count. A plateau in the second half gives r ~ 0, whatever happened before."""
        basis = self._basis()
        cum, pts = 0.0, []
        for c in self.cycles:
            cum += c["compute"] if basis["compute"] == "compute" else 1.0
            if basis["capability"] == "frontier":
                if c.get("frontier") is not None and cum > 0:
                    pts.append((math.log(cum), math.log1p(max(0.0, c["frontier"]))))
            elif cum > 0 and c["score"] > 0:
                pts.append((math.log(cum), math.log(c["score"])))
        pts = pts[len(pts) // 2:]
        if len(pts) < 4:
            return None
        r, lo, hi = _boot(*zip(*pts))
        return {"r": r, "ci": (lo, hi), "positive": lo > 0, "compounding": lo >= 1, "basis": basis}

    def report(self, tolerance: float = 0.0, window: int = 1) -> dict:
        rep = {"version": 2, "basis": self._basis(), "cycles": len(self.cycles),
               "C1_information": self.information(), "C2_reach": self.reach(),
               "C3_capacity": self.capacity(tolerance, window), "C4_returns": self.returns()}
        ok = [rep["C1_information"] and rep["C1_information"]["not_summable"],
              rep["C3_capacity"]["monotone"], rep["C4_returns"] and rep["C4_returns"]["positive"]]
        rep["unbounded_so_far"] = all(bool(x) for x in ok)
        return rep
