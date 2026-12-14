"""The statistics every verdict uses, in one place (they lived in scripts and were imported script to script).

    bootstrap_ci    percentile bootstrap interval of a mean (paired differences, seeds as the unit)
    sign_flip_p     two-sided paired permutation test (exact up to 16 pairs, Monte Carlo above)
    sign_test       exact two-sided binomial test on the tasks exactly one of two models solves
    holm            Holm's step-down adjustment of a family of p-values
    sign_test_power the exact power of the paired sign test, and tasks_needed: how many tasks a study must judge

Pure Python and deterministic (fixed seeds), so a verdict recomputed from the same files is the same verdict.
"""

from __future__ import annotations

import functools
import itertools
import math
import random
from math import comb


def bootstrap_ci(d: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def sign_flip_p(d: list[float], n: int = 20_000, seed: int = 0) -> float:
    """Two-sided paired permutation test: how often random sign flips give a mean at least as far from 0."""
    obs = abs(sum(d))
    if len(d) <= 16:
        hits = sum(abs(sum(x * s for x, s in zip(d, signs))) >= obs - 1e-12
                   for signs in itertools.product((1, -1), repeat=len(d)))
        return hits / 2 ** len(d)
    rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def sign_test(a: list, b: list) -> dict:
    """a vs b on the same tasks: wins (a solves, b does not), losses, and the exact two-sided binomial p."""
    if len(a) != len(b):
        raise ValueError(f"different task counts ({len(a)} vs {len(b)}): not the same tasks")
    wins = sum(1 for x, y in zip(a, b) if x and not y)
    losses = sum(1 for x, y in zip(a, b) if y and not x)
    n = wins + losses
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(wins, losses) + 1)) / 2 ** n)
    return {"wins": wins, "losses": losses, "p": p}


def holm(ps: dict[str, float]) -> dict[str, float]:
    order, m, out, running = sorted(ps, key=ps.get), len(ps), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def _log_pmf(n: int, k: int, p: float) -> float:
    if p <= 0.0:
        return 0.0 if k == 0 else -math.inf
    if p >= 1.0:
        return 0.0 if k == n else -math.inf
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)
            + k * math.log(p) + (n - k) * math.log1p(-p))


def _upper_tail(n: int, k: int, p: float) -> float:
    """P(Binomial(n, p) >= k), summed in log space from the top."""
    if k <= 0:
        return 1.0
    if k > n:
        return 0.0
    logs = [_log_pmf(n, j, p) for j in range(k, n + 1)]
    top = max(logs)
    return 0.0 if top == -math.inf else math.exp(top) * sum(math.exp(x - top) for x in logs)


@functools.lru_cache(maxsize=None)
def _critical_wins(d: int, level: float) -> int:
    """The fewest wins out of d discordant tasks for which the exact two-sided sign test has p < level (d + 1: none)."""
    for w in range(d // 2 + 1, d + 1):
        if min(1.0, 2 * _upper_tail(d, w, 0.5)) < level:
            return w
    return d + 1


def sign_test_power(n_tasks: int, discordance: float, win_share: float, alpha: float = 0.05, m: int = 1) -> float:
    """Exact power of the two-sided sign test on n_tasks paired tasks, when a task is discordant (exactly one model solves
    it) with probability `discordance` and a discordant task is a win with probability `win_share`. It rejects when
    p < alpha / m (Holm's first step over m hypotheses: the bar the weakest member must clear) and wins exceed losses.
    Discordant counts more than 8 standard deviations from the mean are skipped (their probability is below 1e-15)."""
    level = alpha / m
    mean = n_tasks * discordance
    sd = math.sqrt(max(n_tasks * discordance * (1 - discordance), 1e-12))
    lo, hi = max(0, int(mean - 8 * sd)), min(n_tasks, int(mean + 8 * sd) + 1)
    power = 0.0
    for d in range(lo, hi + 1):
        w = _critical_wins(d, level)
        if w <= d:
            power += math.exp(_log_pmf(n_tasks, d, discordance)) * _upper_tail(d, w, win_share)
    return power


def tasks_needed(discordance: float, win_share: float, power: float = 0.8, alpha: float = 0.05, m: int = 1,
                 limit: int = 4000) -> int | None:
    """The fewest paired tasks for the sign test to reach `power` (None if not within `limit`). The sign test's power
    is not quite monotone in n (discreteness), so the answer is the first n of a search that is then confirmed upward."""
    if sign_test_power(limit, discordance, win_share, alpha, m) < power:
        return None
    lo, hi = 1, limit
    while lo < hi:
        mid = (lo + hi) // 2
        if sign_test_power(mid, discordance, win_share, alpha, m) >= power:
            hi = mid
        else:
            lo = mid + 1
    return lo


__all__ = ["bootstrap_ci", "sign_flip_p", "sign_test", "holm", "sign_test_power", "tasks_needed"]
