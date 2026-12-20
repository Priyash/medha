"""Problem 6.4(b) as a STRUCTURED FAMILY search (medha/discovery/structured.py): the model writes a parametrised family
of signed step functions, a fixed engine fits its parameters, the exact 6.4(b) scorer certifies.

The score is R_b(f) = max_t (f*f)(t) / (int f)^2 for f on (-1/4, 1/4) of any sign (problems/signed_autocorrelation.py):
for n equal steps with heights a, R_b = 2n max(a (*) a) / (sum a)^2, exactly. Records: [290] 1.45810 before AlphaEvolve,
AlphaEvolve 1.4557. Free-height L-BFGS from scratch (scripts/eval/lbfgs_6_4.py, 800 heights): 1.46288 certified, and
1.459868 (float) after a 20-minute chain (results/gaps/64b_scratch.json, 19 Dec 2026): the classical bar.

The objective part: project() divides by the RMS height (the score does not depend on scale), smooth() is the
log-sum-exp of r = 2n c / S^2 with its exact gradient, finalize() scales to max |a| = 1.

Seed families (SEED_VARIANTS): "simple" (the seed of every run: a left power-law spike u^(-alpha) on a constant plus two
cosine modes, 5 parameters); for calibration only, "rich" (a free 64-knot piecewise-linear profile from random starts)
and "spikes" (power-law spikes at both ends on a 40-knot piecewise-linear body started flat, 44 parameters). A
symmetric f always scores >= 2 ((f*f)(0) = int f^2 >= 2 (int f)^2), so all three are asymmetric; the one-sided
u^(-1/2) alone scores pi/2 in the limit.

Calibration (19 Dec 2026, n = 600, 200000 family calls, seeds 4400-4402, one core with two other CPU jobs): simple
1.5728709 on every seed (the u^(-1/2) basin; 0.7 s a run); spikes 1.57174 (stuck in the same basin; 9 s); rich 1.49943,
1.50236, 1.49573 (mean 1.49917; 5 s), and grades -1.49918, -1.49180, -1.49004, -1.49248 over seed bases 4400, 5400,
6400, 7400 (sd 0.0040: grade_noise; the simple seed's grade does not move). So the benchmark has headroom: a better
family gains 0.07 over the seed, and the classical bar (1.45987) and the record (1.4557) are 0.04 further.

Registered as 6.4bs.

Hybrid mode (SignedAutocorrelationHybrid64b, registered as 6.4bh; run_discovery's --problem 6.4bs --seed-program
problem:hybrid selects it through for_seed_variant): the family is a FIXED base construction plus a parametrised
correction the model redesigns. The base (default HYBRID_BASE, the 14B run's family refined by scripts/eval/lbfgs_6_4.py,
R_b = 1.4579982523 at 1200 heights) is embedded in the fixed part as a tuple constant (the sandbox runs the program
alone, without file access) behind the helper base_heights(n); check_program keeps it immutable like the rest of the
fixed part. The seed correction's parameters start at 0, so its first start is exactly the base.
"""

from __future__ import annotations

import json
from fractions import Fraction
from pathlib import Path

from ..structured import HELPERS, ROOT, StructuredFamily, unwrap
from . import signed_refine
from .signed_autocorrelation import SignedAutocorrelation64, certify as certify64

OBJECTIVE = '''"""Problem 6.4(b), the objective part (fixed): R_b = 2n max(a (*) a) / (sum a)^2 for heights a of any sign."""

DOMAIN = (-0.25, 0.25)
N_DEFAULT = 600
EVALS_DEFAULT = 200000


def project(h):
    """Scale to RMS 1 (R_b does not depend on scale)."""
    s = math.sqrt(float(h @ h) / len(h))
    return h / s if s > 0 else h


def objective(h):
    s = float(h.sum())
    if not abs(s) > 1e-9 * len(h):
        return math.inf
    return float(2 * len(h) * np.convolve(h, h).max() / (s * s))


def smooth(h, beta):
    """The log-sum-exp (sharpness beta) of r = 2n (h (*) h) / (sum h)^2, and its gradient in h."""
    n = len(h)
    s = float(h.sum())
    if not abs(s) > 1e-9 * n:
        return math.inf, np.zeros(n)
    c = np.convolve(h, h)
    r = 2 * n * c / (s * s)
    m = r.max()
    e = np.exp(beta * (r - m))
    z = e.sum()
    w = e / z
    g = (4 * n / (s * s)) * np.correlate(w, h, "valid") - (2 / s) * float(w @ r)
    return float(m + math.log(z) / beta), g


def finalize(h):
    return (h / np.abs(h).max()).tolist()
'''

SIMPLE = '''def family(params, n):
    # a power-law spike at the left end, u^(-alpha), on a constant plus two cosine modes
    u = unit(n)
    a, alpha, b, c1, c2 = params
    return a * u ** (-alpha) + b + c1 * np.cos(np.pi * u) + c2 * np.cos(2 * np.pi * u)


def init_params(rng):
    return [1.0 + 0.1 * rng.standard_normal(), 0.4 + 0.05 * rng.standard_normal(), 0.3 + 0.1 * rng.standard_normal(),
            0.1 * rng.standard_normal(), 0.1 * rng.standard_normal()]


def describe():
    return "left power-law spike + constant + 2 cosine modes (5 parameters)"
'''

SPIKES = '''K = 40


def family(params, n):
    # power-law spikes at both ends (fitted heights and exponents) on a K-knot piecewise-linear body
    u = unit(n)
    a, alpha, b, beta = params[K:K + 4]
    return a * u ** (-alpha) + b * (1 - u) ** (-beta) + pw_linear(u, params[:K])


def init_params(rng):
    knots = 0.3 + 0.03 * rng.standard_normal(K)
    return list(knots) + [1.0 + 0.1 * rng.standard_normal(), 0.4, 0.2, 0.2]


def describe():
    return "two endpoint power-law spikes + 40-knot piecewise-linear body (44 parameters)"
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
    # Gaussian bumps of fitted amplitude at fixed centres; all parameters 0 give exactly the base
    u = unit(n)
    scale = 1.0 + pw_linear(u, params[:KNOTS])
    bumps = sum(params[KNOTS + j] * bump(u, c, 0.05) for j, c in enumerate(CENTRES))
    return base_heights(n) * scale + bumps


def init_params(rng):
    return [0.0] * (KNOTS + len(CENTRES))


def describe():
    return "fixed base x (1 + 8-knot piecewise-linear) + 4 fixed-centre bumps (12 parameters; all 0: the base)"
'''

FAMILY_SEEDS = {"simple": SIMPLE, "rich": RICH, "spikes": SPIKES}
SEED_VARIANTS = {**FAMILY_SEEDS, "rich_ideas": RICH, "hybrid": HYBRID, "hybrid2": HYBRID}   # rich_ideas: rich + notes   # hybrid2: iterate from the seed-2 hybrid (1.4569358)       # "hybrid": the 6.4bh problem (for_seed_variant)

HYBRID_BASE = "data/constructions/6.4b_medha_llm_hybrid_n1200.json"
HYBRID_BASE_2 = "data/constructions/6.4b_medha_llm_hybrid_s2_n1200.json"
HYBRID_EVALS = 60000
IDEAS_PATH = "data/ideas/6.4b_rich_ideas.json"     # rich_ideas: written by scripts/analysis/extract_ideas_64b.py
IDEAS_HEADER = ("WHAT WORKED IN EARLIER RUNS of this problem (the same engine and benchmark; ideas only, no code; a "
                "family's fitted score is what the engine reached at n = 600, its refined score what a classical "
                "optimiser on all the free heights then reached from it):")


def base_value(h) -> float:
    """R_b of heights h in floating point (the objective part's objective())."""
    import numpy as np

    a = np.asarray(h, dtype=float)
    return float(2 * a.size * np.convolve(a, a).max() / a.sum() ** 2)


def base_fixed_src(heights, source: str) -> str:
    """The fixed-part text of a hybrid problem: the base heights as a tuple constant (repr: exact round trip) and
    base_heights(n), the helper a family calls. Embedded as data because the sandbox runs the program alone."""
    rows = ",\n".join("    " + ", ".join(repr(float(x)) for x in heights[i:i + 6]) for i in range(0, len(heights), 6))
    return f'''# ---------------------------------------------------------------------------------------------- the fixed base
# (hybrid mode) the base construction: {len(heights)} heights from {source}
BASE_HEIGHTS = (
{rows},
)
BASE_CACHE = {{}}


def base_heights(n):
    """The fixed base construction as n heights (a new array each call): BASE_HEIGHTS exactly when n is their number,
    else the cell averages of its step function on n equal steps."""
    h = BASE_CACHE.get(n)
    if h is None:
        b = np.asarray(BASE_HEIGHTS, dtype=float)
        m = b.size
        if n == m:
            h = b
        else:
            cum = np.concatenate(([0.0], np.cumsum(b))) / m
            h = np.diff(np.interp(np.linspace(0.0, 1.0, n + 1), np.linspace(0.0, 1.0, m + 1), cum)) * n
        BASE_CACHE[n] = h
    return h.copy()
'''


def certify(construction) -> Fraction:
    """R_b exactly (an upper bound on C'_6.4): the heights, or the engine's result dict."""
    return certify64(list(unwrap(construction)), "b")


class SignedAutocorrelationFamily64b(StructuredFamily):
    key = "6.4bs"
    title = ("signed autocorrelation inequality (b), upper bound on C'_6.4, by a parametrised family fitted by a fixed "
             "optimiser")
    base = SignedAutocorrelation64("b")
    objective_src = OBJECTIVE
    seed_families = FAMILY_SEEDS
    worst_value = 2.0                              # a constant function
    grade_noise = 0.004                            # the rich family's grade sd over 4 seed sets (the seed's is ~0)
    certify_fn = staticmethod(certify)
    refiner = staticmethod(signed_refine.refine)   # hybrid-aware promotion (loop refine_k): lbfgs_6_4.py in process
    record_name = "6.4b_medha_structured"
    statement = """Find a real function f on (-1/4, 1/4) (negative values allowed) that makes R(f) = max_t (f*f)(t) / \
(integral of f)^2 as small as possible, where f*f is the autoconvolution (no absolute value: only the largest positive \
value of f*f counts). For a step function with n equal steps of heights a, exactly R = 2n * max(np.convolve(a, a)) / \
sum(a)^2; scale does not matter, and a constant function scores 2. A symmetric f always scores at least 2, since \
(f*f)(0) = int f^2 >= 2 (int f)^2; the one-sided spike f(x) = (x + 1/4)^(-1/2) scores pi/2 = 1.5708. Records (smaller is better): 1.45810 before \
AlphaEvolve, AlphaEvolve 1.4557; fitting all 800 heights freely with L-BFGS from scratch reaches 1.45987 (20 minutes)."""
    projection = ("The engine rescales the heights (the score does not depend on scale), so only the shape matters; the "
                  "sum of the heights must stay away from 0.")
    extra_directions = (
        ("asymmetry", "family",
         "how f differs between its two ends: a symmetric f always scores at least 2 (because (f*f)(0) = int f^2), so "
         "the gain comes from asymmetry, e.g. a stronger spike at one end, a tilt, odd cosine modes cos(k pi u), k odd"),
        ("negative lobes", "family",
         "where f is negative: a dip of fitted depth, position and width (bump), or a sign-changing oscillating term "
         "near the ends; R counts only the largest positive value of f*f, so negative parts can flatten its peak"),
    )
    hints = (
        "Free-height optima are irregular: large values in the outermost steps, a body with small oscillations and a "
        "few negative dips (about a fifth of the steps negative).",
        "f*f is largest near t = 0; spreading mass towards the ends and adding negative parts flattens its maximum.",
    )

    def for_seed_variant(self, variant: str) -> StructuredFamily:
        """The problem a run with seed variant `variant` uses (scripts/run/run_discovery.py): "hybrid" has its own fixed
        part (the embedded base), prompt and noise floor, so it is the 6.4bh problem."""
        if variant == "rich_ideas":                 # cross-seed idea seeding: the rich seed plus earlier runs' ideas
            return SignedAutocorrelationIdeas64b()
        if variant == "hybrid2":                    # the next iteration: the certified seed-2 hybrid (C' <= 1.4569358258)
            return SignedAutocorrelationHybrid64b(base_path=ROOT / HYBRID_BASE_2)
        return SignedAutocorrelationHybrid64b() if variant == "hybrid" else self


class SignedAutocorrelationIdeas64b(SignedAutocorrelationFamily64b):
    """6.4bs with cross-seed idea seeding (seed variant "rich_ideas"): the same fixed part, benchmark, noise floor and
    seed (the 64-knot "rich" family), so grades compare with plain 6.4bs runs; only the prompt differs, by notes on the
    structures that worked in earlier runs (no code), read from a committed data file (IDEAS_PATH, written by
    scripts/analysis/extract_ideas_64b.py from the runs' state.json: IDEA lines, describe(), the best programs'
    lineage), so a rerun sees exactly the same notes."""

    seed_families = {**FAMILY_SEEDS, "rich_ideas": RICH}

    def __init__(self, n: int | None = None, evals: int | None = None, ideas_path: str | Path | None = None):
        from .. import ideas

        path = Path(ideas_path) if ideas_path else ROOT / IDEAS_PATH
        self.ideas = ideas.load(path)
        try:
            self.ideas_source = str(path.resolve().relative_to(ROOT))
        except ValueError:
            self.ideas_source = path.name
        super().__init__(n, evals)

    def seed_family(self, variant: str = "rich_ideas") -> str:
        return self.seed_families[variant]

    def seed_program(self, variant: str = "rich_ideas") -> str:
        return self.compose(self.seed_family(variant))

    def for_seed_variant(self, variant: str) -> StructuredFamily:
        return self if variant == "rich_ideas" else super().for_seed_variant(variant)

    def ideas_block(self) -> str:
        return IDEAS_HEADER + "\n" + "\n".join(f"- {n}" for n in self.ideas["notes"])

    def prompt_block(self, hints: bool = False) -> str:
        return super().prompt_block(hints) + "\n" + self.ideas_block()


class SignedAutocorrelationHybrid64b(SignedAutocorrelationFamily64b):
    """6.4(b), hybrid mode: the family is a FIXED base construction (base_heights(n), embedded in the fixed part) plus a
    parametrised correction the model redesigns. The seed (HYBRID) is the base times (1 + an 8-knot piecewise-linear
    function) plus 4 fixed-centre bumps, 12 parameters starting at 0, so its first start is exactly the base.

    n defaults to the base's own length (1200): resampled to 600 the base scores 1.6106, to 800 1.5924 (its structure is
    at the scale of single steps), while 2400 keeps 1.4579982523. The budget is HYBRID_EVALS family calls (a call costs
    about 4x one at n = 600).

    Calibration (19 Dec 2026, n = 1200, 60000 family calls, one core next to 6 other CPU jobs, about 9 s a case, never
    time-capped): the seed grades -1.4579982483 on every seed base 4400, 5400, 6400, 7400 (the fit gains 4e-9 on the
    base: smooth corrections of an L-BFGS optimum barely move it); the same correction started at 0.02 rng.standard_normal
    grades -1.45799875, -1.45799890, -1.45799871, -1.45799881 (sd 8e-8). So the 6.4bs floor (0.004, larger than the
    whole gap to the record) would hide every gain here: grade_noise = 1e-6, about 10x the measured sd."""

    key = "6.4bh"
    title = ("signed autocorrelation inequality (b), upper bound on C'_6.4, by a correction of a fixed base construction "
             "fitted by a fixed optimiser")
    seed_families = {"hybrid": HYBRID, "hybrid2": HYBRID}
    helpers = HELPERS | {"base_heights"}
    grade_noise = 1e-6                             # see the calibration above (not the 6.4bs floor)
    record_name = "6.4b_medha_structured_hybrid"
    extra_directions = (
        ("where the correction acts", "family",
         "localise it: bumps or a spline with fitted centres and widths on the outermost steps, on the negative dips, "
         "or on the middle, instead of one smooth change everywhere"),
        ("multiplicative or additive", "family",
         "base * (1 + c) changes the heights in proportion (it keeps their signs and zeros); base + c can create new "
         "negative parts or fill dips; use both, with separate parameters"),
        ("fine structure", "family",
         "the base is irregular at the scale of a few steps: higher-frequency modes cos(k pi u), k up to 20-60, with "
         "amplitudes scaled down with k, or a periodic modulation with a fitted period and phase"),
    )
    worked_guidance = (
        "A multiplicative spline: heights = base_heights(n) * (1 + pw_linear(u, v)) with v on 8 to 24 knots, started at "
        "0 (init_params returns zeros): the optimiser bends the base smoothly where the score is binding.",
        "Fitted bumps: heights = base_heights(n) + sum_j a_j * bump(u, c_j, exp(w_j)) with 3 to 8 bumps; a_j start at 0, "
        "the centres c_j at chosen places (e.g. near the ends or the dips), the log-widths w_j near log(0.02).",
        "The outermost steps: separate additive amplitudes on the first and last few steps (e.g. a_j * (u < (j + 1) / n)) "
        "plus a smooth multiplicative correction of the body.",
    )

    def __init__(self, n: int | None = None, evals: int | None = None, base_path: str | Path | None = None):
        path = Path(base_path) if base_path else ROOT / HYBRID_BASE
        self.base_construction = [float(x) for x in json.loads(path.read_text())["heights"]]
        try:
            self.base_source = str(path.resolve().relative_to(ROOT))
        except ValueError:
            self.base_source = path.name
        self.base_value = base_value(self.base_construction)
        super().__init__(n or len(self.base_construction), evals or HYBRID_EVALS)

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
program; it cannot be changed): {m} heights found by an earlier run (a model-written family refined by a classical \
optimiser), R = {v:.10f}; the run's n is {self.n} ({at}). Your family is the base plus a parametrised CORRECTION that \
you design, e.g. base_heights(n) * (1 + c(u)) or base_heights(n) + c(u), with c a few bumps, a low-order spline, \
oscillating modes, or changes of the outermost steps. With all parameters at 0 the family should return the base \
exactly, and init_params should return zeros (or small values): the fit then starts at R = {v:.10f} and a correction \
counts only if its fit goes lower. The record, 1.4557, is {v - 1.4557:.4f} lower."""


__all__ = ["SignedAutocorrelationFamily64b", "SignedAutocorrelationHybrid64b", "SignedAutocorrelationIdeas64b", "certify", "SEED_VARIANTS",
           "FAMILY_SEEDS", "HYBRID", "OBJECTIVE", "base_fixed_src"]
