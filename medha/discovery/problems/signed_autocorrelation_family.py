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
"""

from __future__ import annotations

from fractions import Fraction

from ..structured import StructuredFamily, unwrap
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

SEED_VARIANTS = {"simple": SIMPLE, "rich": RICH, "spikes": SPIKES}


def certify(construction) -> Fraction:
    """R_b exactly (an upper bound on C'_6.4): the heights, or the engine's result dict."""
    return certify64(list(unwrap(construction)), "b")


class SignedAutocorrelationFamily64b(StructuredFamily):
    key = "6.4bs"
    title = ("signed autocorrelation inequality (b), upper bound on C'_6.4, by a parametrised family fitted by a fixed "
             "optimiser")
    base = SignedAutocorrelation64("b")
    objective_src = OBJECTIVE
    seed_families = SEED_VARIANTS
    worst_value = 2.0                              # a constant function
    grade_noise = 0.004                            # the rich family's grade sd over 4 seed sets (the seed's is ~0)
    certify_fn = staticmethod(certify)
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


__all__ = ["SignedAutocorrelationFamily64b", "certify", "SEED_VARIANTS", "OBJECTIVE"]
