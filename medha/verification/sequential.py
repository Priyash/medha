"""Anytime-valid, multi-round control for self-improvement gates (crawl leads, 2026 RSI literature).

Two problems with testing each proposed update on its own, round after round:
  1. FALSE EVOLUTION: at alpha = 0.05 per round, a loop that tries hundreds of updates adopts dozens of
     useless or harmful ones (TRUST, arXiv 2611.10787). Fix: online FDR control across rounds (LORD++,
     Ramdas et al. 2017): each test gets an alpha from a wealth that only rejections replenish.
  2. VERIFICATION COST: verification is 75-94% of a self-improvement loop's spend ("The RSI Tax",
     arXiv 2611.13524). Fix: an anytime-valid e-process (testing by betting) on per-task paired outcomes,
     so a test can stop as soon as the evidence suffices, without inflating error ("When Is Enough
     Enough", arXiv 2610.04756, uses the same idea to stop the loop itself).
"""

from __future__ import annotations

import math


class PairedEProcess:
    """H0: mean paired improvement <= margin. Outcomes d in [-1, 1] (e.g. candidate - incumbent per task).
    A mixture over betting fractions is an e-process: P(sup_t K_t >= 1/a) <= a under H0, at any stopping time."""

    def __init__(self, margin: float = 0.0, lambdas=(0.05, 0.1, 0.2, 0.3, 0.45)):
        self.margin, self.lambdas = margin, lambdas
        self.logk = [0.0] * len(lambdas)
        self.n = 0

    def update(self, d: float) -> float:
        self.n += 1
        x = d - self.margin   # in [-1 - margin, 1 - margin]; lambda <= 0.45 keeps 1 + lambda * x > 0
        self.logk = [lk + math.log(1 + lam * x) for lk, lam in zip(self.logk, self.lambdas)]
        return self.value

    @property
    def value(self) -> float:
        m = max(self.logk)
        return math.exp(m) * sum(math.exp(lk - m) for lk in self.logk) / len(self.logk)


class LORD:
    """LORD++ online FDR control: alpha_t from the wealth earned by earlier discoveries."""

    def __init__(self, alpha: float = 0.05, w0: float | None = None, spending: str = "standard"):
        """spending="standard": Javanmard & Montanari's gamma (very small early alphas: 'alpha death' when
        discoveries are rare). spending="front": gamma_j = 6 / (pi^2 j^2) with w0 = alpha (front-loaded)."""
        self.alpha = alpha
        self.w0 = (alpha if spending == "front" else alpha / 2) if w0 is None else w0
        self.t, self.rejections = 0, []
        c = 0.0722  # normalises gamma_j = c * log(max(j, 2)) / (j * exp(sqrt(log j))) to sum about 1

        def gamma(j):
            if j < 1:
                return 0.0
            if spending == "front":
                return 6 / (math.pi ** 2 * j * j)
            return c * math.log(max(j, 2)) / (j * math.exp(math.sqrt(math.log(j))))
        self.gamma = gamma

    def next_alpha(self) -> float:
        self.t += 1
        t = self.t
        a = self.gamma(t) * self.w0
        for k, tau in enumerate(self.rejections):
            a += (self.alpha - self.w0 if k == 0 else self.alpha) * self.gamma(t - tau)
        return a

    def record(self, rejected: bool) -> None:
        if rejected:
            self.rejections.append(self.t)


class SequentialGate:
    """Adopt an update only if its e-process crosses 1/alpha_t (alpha_t from LORD) before `max_tasks`
    paired outcomes; stop early either way (futility: when even all-wins could not cross in time)."""

    def __init__(self, alpha: float = 0.05, max_tasks: int = 400, margin: float = 0.0, fdr: str = "lord"):
        """fdr: "lord" (LORD++ standard spending), "lord-front" (front-loaded), or "fixed" (alpha every round:
        no multi-round control, isolates the e-process's early stopping)."""
        self.fixed = alpha if fdr == "fixed" else None
        self.fdr = LORD(alpha, spending="front" if fdr == "lord-front" else "standard")
        self.max_tasks, self.margin = max_tasks, margin

    def test(self, outcomes) -> tuple[bool, int]:
        """outcomes: an iterator of paired differences. Returns (adopt, tasks used)."""
        a = self.fixed if self.fixed is not None else self.fdr.next_alpha()
        e = PairedEProcess(self.margin)
        best = max(e.lambdas)
        used = 0
        for d in outcomes:
            used += 1
            if e.update(d) >= 1 / a:
                self.fdr.record(True)
                return True, used
            left = self.max_tasks - used
            if left <= 0 or max(e.logk) + left * math.log(1 + best * (1 - self.margin)) < math.log(1 / a):
                break
        self.fdr.record(False)
        return False, used
