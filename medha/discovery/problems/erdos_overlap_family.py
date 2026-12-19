"""Problem 6.5 (Erdős minimum overlap) as a STRUCTURED FAMILY search (medha/discovery/structured.py): the model writes a
parametrised family of step functions, a fixed engine fits its parameters, the exact 6.5 scorer certifies.

The score is M(f) = max_x int f(t) (1 - f(x + t)) dt for f: [-1, 1] -> [0, 1] with int f = 1
(problems/erdos_overlap.py). Records: Haugland 0.3809268534, AlphaEvolve 0.380924, TTT-Discover 0.38087532; free-height
L-BFGS from scratch (scripts/eval/opt_6_5.py): 0.381024814 certified (20 minutes, results/gaps/65_scratch.json).

The objective part: project() maps the family's values v to h = clip(v + s, 0, 1) with the shift s solved (safeguarded
Newton) so that mean h = 1/2, i.e. int f = 1: the family shapes f and the engine sets its level and its bounds.
smooth() is the log-sum-exp of the lag overlaps with its exact gradient; finalize() shrinks the heights towards their
mean by a relative 1e-10 so that n max(p) <= 2 sum(p) holds exactly (the score moves by about 1e-11).

Seed families (SEED_VARIANTS): "simple" (the seed of every run: a symmetric 4-mode cosine profile, 4 parameters); for
calibration only, "rich" (a free 64-knot piecewise-linear profile from random starts) and "symmetric" (a 32-knot
symmetric piecewise-linear profile of |x| plus 4 odd modes, 36 parameters).

Calibration (19 Dec 2026, n = 600, 200000 family calls, seeds 4400-4402, one core with two other CPU jobs): simple
0.3834511, 0.3834509, 0.3834510 (1.6 s a run); symmetric 0.381512, 0.381541, 0.381405 (14 s); rich 0.381244, 0.381186,
0.381334 (mean 0.381255; 11 s), near free-height L-BFGS from scratch (0.381025 certified after 20 minutes,
results/gaps/65_scratch.json); its grade over seed bases 4400, 5400, 6400, 7400 has sd 7.6e-5 (grade_noise 1e-4).
Headroom over the seed: 0.0022; the record (TTT-Discover) is a further 0.00038 away.

Registered as 6.5s.

Hybrid mode (ErdosOverlapHybrid65, registered as 6.5h; run_discovery's --problem 6.5s --seed-program problem:hybrid
selects it through for_seed_variant): "build on an existing solution". The family is a FIXED base construction (our
certified 0.3808728433 refinement of TTT-Discover's published function, data/constructions/6.5_medha_n2400_from_ttt.json)
behind base_heights(n), plus a correction the model redesigns; the engine's projection keeps it in [0, 1] with
integral 1. Noise floor 6e-8 (measured; the class docstring).
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from ..structured import HELPERS, ROOT, StructuredFamily, unwrap
from .erdos_overlap import ErdosMinimumOverlap65, certify as certify65, overlap
from .signed_autocorrelation_family import base_fixed_src

OBJECTIVE = '''"""Problem 6.5, the objective part (fixed): M = max_k (2/n) sum_i h_i (1 - h_{i+k}), h in [0, 1] with mean 1/2."""

DOMAIN = (-1.0, 1.0)
N_DEFAULT = 600
EVALS_DEFAULT = 200000


def project(v):
    """h = clip(v + s, 0, 1) with the shift s that makes mean(h) = 1/2 (int f = 1)."""
    lo, hi = -float(v.max()), 1.0 - float(v.min())       # mean 0 at lo, 1 at hi
    s = min(max(0.5 - float(v.mean()), lo), hi)
    h = np.clip(v + s, 0.0, 1.0)
    for _ in range(100):
        r = float(h.mean()) - 0.5
        if abs(r) < 1e-15:
            break
        if r > 0:
            hi = s
        else:
            lo = s
        slope = np.count_nonzero((v + s > 0) & (v + s < 1)) / len(v)
        t = s - r / slope if slope > 0 else 0.5 * (lo + hi)
        s = t if lo < t < hi else 0.5 * (lo + hi)
        h = np.clip(v + s, 0.0, 1.0)
    return h


def objective(h):
    s = float(h.sum())
    if not s > 0:
        return math.inf
    n = len(h)
    hn = h * (n / (2 * s))
    if hn.max() > 1 + 1e-9:
        return math.inf
    return float(np.correlate(1 - hn, hn, "full").max() * 2 / n)


def smooth(h, beta):
    """The log-sum-exp (sharpness beta) of the lag overlaps L_k = (2/n) sum_i h_i (1 - h_{i+k}), and its gradient."""
    n = len(h)
    g = 1 - h
    L = np.correlate(g, h, "full") * (2 / n)
    m = L.max()
    e = np.exp(beta * (L - m))
    z = e.sum()
    w = e / z
    grad = (2 / n) * (np.correlate(w, g, "valid")[::-1] - np.convolve(w, h)[n - 1:2 * n - 1])
    return float(m + math.log(z) / beta), grad


def finalize(h):
    p = h * (len(h) / (2 * float(h.sum())))
    m = float(p.mean())
    top = 2 * m * (1 - 1e-10)
    mx = float(p.max())
    if mx > top:
        p = m + (p - m) * ((top - m) / (mx - m))
    return np.maximum(p, 0.0).tolist()
'''

SIMPLE = '''def family(params, n):
    # a symmetric profile: four even cosine modes on [-1, 1] (the engine shifts and clips it to [0, 1], mean 1/2)
    x = grid(n)
    c1, c2, c3, c4 = params
    return (c1 * np.cos(np.pi * x / 2) + c2 * np.cos(np.pi * x) + c3 * np.cos(3 * np.pi * x / 2)
            + c4 * np.cos(2 * np.pi * x))


def init_params(rng):
    return [1.0 + 0.2 * rng.standard_normal(), 0.2 * rng.standard_normal(), 0.2 * rng.standard_normal(),
            0.2 * rng.standard_normal()]


def describe():
    return "symmetric 4-mode cosine profile (4 parameters)"
'''

SYMMETRIC = '''K = 32


def family(params, n):
    # a symmetric piecewise-linear profile on K knots of |x| plus 4 odd (antisymmetric) modes
    x = grid(n)
    body = pw_linear(np.abs(x), params[:K])
    c = np.zeros(8)
    c[1::2] = params[K:K + 4]
    return body + sin_series((x + 1) / 2, c)


def init_params(rng):
    knots = np.clip(1.1 - np.linspace(0, 1, K) * 1.2, 0, 1) + 0.05 * rng.standard_normal(K)
    return list(knots) + list(0.01 * rng.standard_normal(4))


def describe():
    return "32-knot symmetric piecewise-linear profile + 4 odd modes (36 parameters)"
'''

RICH = '''K = 64


def family(params, n):
    # a free piecewise-linear profile on K equally spaced knots
    return pw_linear(unit(n), params)


def init_params(rng):
    return list(0.5 + 0.3 * rng.standard_normal(K))


def describe():
    return "64-knot piecewise-linear profile, random starts (64 parameters)"
'''

HYBRID = '''KNOTS = 8
CENTRES = (0.1, 0.35, 0.65, 0.9)


def family(params, n):
    # the fixed base construction times a smooth multiplicative correction (piecewise linear on KNOTS knots), plus
    # Gaussian bumps of fitted amplitude at fixed centres; all parameters 0 give exactly the base (whose heights already
    # lie in [0, 1] with mean 1/2, so the engine's shift-and-clip leaves it unchanged)
    u = unit(n)
    scale = 1.0 + pw_linear(u, params[:KNOTS])
    bumps = sum(params[KNOTS + j] * bump(u, c, 0.05) for j, c in enumerate(CENTRES))
    return base_heights(n) * scale + bumps


def init_params(rng):
    return [0.0] * (KNOTS + len(CENTRES))


def describe():
    return "fixed base x (1 + 8-knot piecewise-linear) + 4 fixed-centre bumps (12 parameters; all 0: the base)"
'''

FAMILY_SEEDS = {"simple": SIMPLE, "rich": RICH, "symmetric": SYMMETRIC}
SEED_VARIANTS = {**FAMILY_SEEDS, "hybrid": HYBRID}     # "hybrid": the 6.5h problem (for_seed_variant)

# the base of "hybrid": our certified refinement (0.3808728433, 2400 steps) of TTT-Discover's published 600-step function.
# A "hybrid_ttt" variant (TTT's own function as the base) is not offered: that file is third-party data, git-ignored
# (data/constructions/discover/), so a fresh checkout (CI, Kaggle) does not have it.
HYBRID_BASE = "data/constructions/6.5_medha_n2400_from_ttt.json"
HYBRID_EVALS = 60000


def normalised_heights(rec: dict) -> list[float]:
    """A 6.5 construction file's heights as f's values on n equal steps (in [0, 1], mean 1/2): p n / (2 sum p), exact
    for integer heights over a power-of-two denominator (each value is then a dyadic rational, a float)."""
    p = rec["heights"]
    n = len(p)
    if all(isinstance(x, int) for x in p):
        s = sum(p)
        return [float(Fraction(x * n, 2 * s)) for x in p]
    s = sum(float(x) for x in p)
    return [float(x) * n / (2 * s) for x in p]


def coarsest(h: list[float]) -> list[float]:
    """The same step function on the fewest equal steps that merging equal neighbour pairs gives (exact: the merged
    heights are the pairs' common values). The 2400-step base is a 1200-step function (each pair of steps equal)."""
    while len(h) % 2 == 0 and len(h) > 2 and all(h[i] == h[i + 1] for i in range(0, len(h), 2)):
        h = h[::2]
    return h


def certify(construction) -> Fraction:
    """M(p) exactly (an upper bound on C_6.5): the heights, or the engine's result dict."""
    return certify65(list(unwrap(construction)))


class ErdosOverlapFamily65(StructuredFamily):
    key = "6.5s"
    title = "Erdős minimum overlap problem, upper bound on C_6.5, by a parametrised family fitted by a fixed optimiser"
    base = ErdosMinimumOverlap65()
    objective_src = OBJECTIVE
    seed_families = FAMILY_SEEDS
    worst_value = 0.5                              # a constant function
    grade_noise = 1e-4                             # the rich family's grade sd over 4 seed sets: 7.6e-5
    certify_fn = staticmethod(certify)
    record_name = "6.5_medha_structured"
    statement = """Find a step function f: [-1, 1] -> [0, 1] with integral 1 that makes M(f) = max_x int f(t) \
(1 - f(x+t)) dt as small as possible (1 - f is taken as zero outside [-1, 1]). For n equal steps with heights h (each \
in [0, 1], mean 1/2), exactly M = max(np.correlate(1 - h, h, 'full')) * 2 / n; a constant function scores 0.5. Records \
(smaller is better): Haugland 0.3809269 (51 steps), AlphaEvolve 0.380924 (95 steps), TTT-Discover 0.3808753 (600 \
steps); fitting all heights freely with L-BFGS from scratch reaches 0.381025 (20 minutes)."""
    projection = ("Your family gives the SHAPE only: the engine adds the constant that makes the mean 1/2 and clips to "
                  "[0, 1] (h = clip(v + s, 0, 1)), so the level of your values does not matter, flat parts at 0 or 1 "
                  "come for free, and a larger spread of values means more steps at 0 or 1.")
    extra_directions = (
        ("symmetry", "family",
         "impose the symmetry f(x) = f(-x) (half the parameters, a better-conditioned fit: the published 51- and 95-step "
         "functions are symmetric) or break it with odd terms (sin_series, a fitted tilt), as TTT-Discover's is"),
        ("flat parts and support", "family",
         "where f is exactly 0 or 1: the engine clips, so a steeper profile with a fitted slope makes plateaus at 0 and "
         "1 of fitted length; or put the support of f on a fitted sub-interval"),
    )
    hints = (
        "Haugland's 51-step and AlphaEvolve's 95-step functions are symmetric; TTT-Discover's 600-step record is not.",
        "Good functions are near 1 around the middle and fall to near 0 at the ends of [-1, 1], with small "
        "oscillations that equalise the overlaps of many shifts.",
    )

    def for_seed_variant(self, variant: str) -> StructuredFamily:
        """The problem a run with seed variant `variant` uses (scripts/run/run_discovery.py): "hybrid" has its own fixed
        part (the embedded base), prompt and noise floor, so it is the 6.5h problem."""
        return ErdosOverlapHybrid65() if variant == "hybrid" else self


class ErdosOverlapHybrid65(ErdosOverlapFamily65):
    """6.5, hybrid mode ("build on an existing solution"): the family is a FIXED base construction (base_heights(n),
    embedded in the fixed part as a tuple constant: the sandbox runs the program alone) plus a parametrised correction
    the model redesigns; the engine's projection (shift to mean 1/2, clip to [0, 1]) keeps every corrected function
    admissible. The base (HYBRID_BASE) is our certified 2400-step refinement of TTT-Discover's published function,
    M = 0.3808728433, below every published bound. The seed (HYBRID) is the base times (1 + an 8-knot piecewise-linear
    function) plus 4 fixed-centre bumps, 12 parameters starting at 0, so its first start is exactly the base.

    The base file's 2400 heights are a 1200-step function (each pair of steps equal; coarsest() merges them), so n
    defaults to 1200, exactly the base (resampled to 2400 or 4800 it scores the same; to 600, 0.3808741). The budget is
    HYBRID_EVALS family calls.

    Calibration (20 Dec 2026, n = 1200, 60000 family calls, one core next to 4 other CPU jobs, 10-15 s a case, never
    time-capped; grades = minus the mean of 3 cases, over seed bases 4400, 5400, 6400, 7400): the seed grades
    -0.3808728419687 on every seed base (the Nelder-Mead polish gains 1.3e-9 on the base); a zero-started 24-mode cosine
    correction grades exactly -base on every seed base (sd 0); the seed correction started at 0.002 rng.standard_normal
    grades -0.380872900, -0.380872892, -0.380872901, -0.380872908 (sd 6.2e-9, mean 5.7e-8 worse than the base). So
    grade_noise = 6e-8, about 10x that sd (the 6.4bh rule); the 6.5s floor (1e-4) would hide every gain here."""

    key = "6.5h"
    title = ("Erdős minimum overlap problem, upper bound on C_6.5, by a correction of a fixed base construction fitted by "
             "a fixed optimiser")
    seed_families = {"hybrid": HYBRID}
    helpers = HELPERS | {"base_heights"}
    grade_noise = 6e-8                             # see the calibration in the class docstring
    record_name = "6.5_medha_structured_hybrid"
    extra_directions = (
        ("where the correction acts", "family",
         "localise it: bumps or a spline with fitted centres and widths near the ends of the support, on the plateau "
         "near 1, or on the oscillations of the body, instead of one smooth change everywhere"),
        ("multiplicative or additive", "family",
         "base * (1 + c) changes the heights in proportion (it keeps the zeros of f); base + c moves them by the same "
         "amount (it can fill near-zero steps); 1 - (1 - base) * (1 + c) acts on g = 1 - f instead; use separate "
         "parameters for each"),
        ("fine structure", "family",
         "the base is irregular at the scale of a few steps: higher-frequency modes cos(k pi u), k up to 20-60, with "
         "amplitudes scaled down with k, or a periodic modulation with a fitted period and phase"),
        ("symmetry", "family",
         "the base is not symmetric: an odd correction (sin_series of 2u - 1, a tilt) or one acting on f(x) - f(-x)"),
    )
    worked_guidance = (
        "A multiplicative spline: heights = base_heights(n) * (1 + pw_linear(u, v)) with v on 8 to 24 knots, started at "
        "0 (init_params returns zeros): the optimiser bends the base smoothly where the score is binding.",
        "Fitted bumps: heights = base_heights(n) + sum_j a_j * bump(u, c_j, exp(w_j)) with 3 to 8 bumps; a_j start at 0, "
        "the centres c_j at chosen places (e.g. near the ends of the support or on the plateau), the log-widths w_j "
        "near log(0.02).",
        "Oscillating modes: heights = base_heights(n) + cos_series(u, c) with 16 to 40 coefficients c started at 0, "
        "each scaled down with its frequency (c[k] / (1 + k)) so the fit is well conditioned.",
    )

    def __init__(self, n: int | None = None, evals: int | None = None, base_path: str | Path | None = None):
        path = Path(base_path) if base_path else ROOT / HYBRID_BASE
        rec = json.loads(path.read_text())
        self.base_construction = coarsest(normalised_heights(rec))
        try:
            self.base_source = str(path.resolve().relative_to(ROOT))
        except ValueError:
            self.base_source = path.name
        self.base_value = overlap(self.base_construction)
        super().__init__(n or len(self.base_construction), evals or HYBRID_EVALS)
        # the base already beats the published record (TTT-Discover 0.3808753233): the record to beat is the base (its
        # file's exact bound, else its float score), so a run writes data/constructions/<record_name>.json
        # (save_if_record) only for a certified gain over it
        bound = float(Fraction(rec["bound"])) if isinstance(rec.get("bound"), str) else self.base_value
        self.best_known = min(self.best_known, bound)

    def extra_fixed_src(self) -> str:
        return base_fixed_src(self.base_construction, self.base_source)

    def seed_family(self, variant: str = "hybrid") -> str:
        return self.seed_families[variant]

    def seed_program(self, variant: str = "hybrid") -> str:
        return self.compose(self.seed_family(variant))

    def for_seed_variant(self, variant: str) -> StructuredFamily:
        return self

    def answer_instruction(self, budget_s: float, diff: bool) -> str:
        return super().answer_instruction(budget_s, diff).replace(
            "Change the SHAPE CLASS (the basis, the endpoint behaviour, symmetry, which parameters there are and how "
            "they enter)",
            "Keep base_heights(n) as the starting shape and change the CORRECTION (its basis, where it acts, "
            "multiplicative or additive, which parameters there are and how they enter)")

    def prompt_block(self, hints: bool = False) -> str:
        m, v = len(self.base_construction), self.base_value
        at = "exactly the base" if self.n == m else "the base resampled by cell averages"
        return super().prompt_block(hints) + f"""
HYBRID MODE: one more helper, base_heights(n), returns the n heights of a FIXED BASE construction (part of the fixed \
program; it cannot be changed): {m} heights (in [0, 1], mean 1/2) found by refining TTT-Discover's published function \
with a classical optimiser, M = {v:.10f}, already below every published bound; the run's n is {self.n} ({at}). Your \
family is the base plus a parametrised CORRECTION that you design, e.g. base_heights(n) * (1 + c(u)) or \
base_heights(n) + c(u), with c a few bumps, a low-order spline, or oscillating modes; the engine's shift and clip keep \
the result admissible. With all parameters at 0 the family should return the base exactly, and init_params should \
return zeros (or small values): the fit then starts at M = {v:.10f} and a correction counts only if its fit goes \
lower. Gains here are small (in the 7th to 9th decimal), and every one is a new upper bound."""


__all__ = ["ErdosOverlapFamily65", "ErdosOverlapHybrid65", "certify", "SEED_VARIANTS", "FAMILY_SEEDS", "HYBRID",
           "OBJECTIVE", "normalised_heights"]
