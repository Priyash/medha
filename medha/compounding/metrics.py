"""Pre-registered endpoints for compounding (docs/experiments/CAC_STAGE1.md).

primary    beta: slope of log c(k) on log k over the sealed stream (k = order of sealed tasks).
           Compounding means beta < 0 with the bootstrap 95% CI excluding 0, and beta_CAC < beta_control.
secondary  metaproductivity elasticity: d log(admitted per 1M tokens) / d log(library size), cycles 5..N
           non-saturation: gain in the second half of cycles >= 50% of the gain in the first half
"""

from __future__ import annotations

import math
import random


def _ols(xs, ys):
    n = len(xs)
    mx, my = sum(xs) / n, sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    return 0.0 if sxx == 0 else sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx


def cost_slope(costs: list[float], n_boot: int = 2000, seed: int = 0) -> dict:
    """beta with a bootstrap 95% CI. Unsolved tasks enter at their (censored) full cost."""
    pts = [(math.log(k + 1), math.log(max(c, 1.0))) for k, c in enumerate(costs)]
    if len(pts) < 3:
        return {"beta": float("nan"), "ci": (float("nan"), float("nan")), "n": len(pts)}
    beta = _ols([p[0] for p in pts], [p[1] for p in pts])
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        s = [pts[rng.randrange(len(pts))] for _ in pts]
        boots.append(_ols([p[0] for p in s], [p[1] for p in s]))
    boots.sort()
    return {"beta": beta, "ci": (boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]), "n": len(pts)}


def elasticity(cycles: list[dict], start: int = 5) -> float:
    pts = [(math.log(c["library"]), math.log(max(c["admitted"], 1e-3) / max(c["tokens"], 1) * 1e6))
           for c in cycles[start - 1:] if c["library"] > 0]
    return _ols([p[0] for p in pts], [p[1] for p in pts]) if len(pts) >= 3 else float("nan")


def non_saturation(solve_rates: list[float]) -> float:
    if len(solve_rates) < 4:
        return float("nan")
    h = len(solve_rates) // 2
    first, second = solve_rates[h - 1] - solve_rates[0], solve_rates[-1] - solve_rates[h - 1]
    return float("inf") if first <= 0 < second else (second / first if first > 0 else float("nan"))
