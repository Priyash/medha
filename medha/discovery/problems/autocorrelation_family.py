"""Problem 6.2 (the first autocorrelation inequality) as a STRUCTURED FAMILY search (medha/discovery/structured.py): the
model writes a parametrised family of non-negative step functions, a fixed engine fits its parameters, the exact 6.2
scorer certifies.

The score is R(f) = max_t (f*f)(t) / (int f)^2 for f >= 0 on (-1/4, 1/4) (problems/autocorrelation.py): for n equal
steps with heights a >= 0, R = 2n max(a (*) a) / (sum a)^2, exactly. Records: TTT-Discover 1.50286 (30,000 steps);
ours, classical, 1.5027571268 (docs/RESULTS_6_2.md).

The objective part: project() takes |v| (f must be non-negative; |v| keeps a gradient where v crosses 0, unlike a clip)
and divides by the RMS height (the score does not depend on scale); smooth() is the log-sum-exp of r = 2n c / S^2 with
its exact gradient (the same surrogate as 6.4bs); finalize() scales to max a = 1.

Seed families (SEED_VARIANTS): "simple" (the seed of every run: a left power-law spike u^(-alpha) on a constant plus two
cosine modes, 5 parameters, as 6.4bs); for calibration, "rich" (a free 64-knot piecewise-linear profile from random
starts).

Calibration (19 Dec 2026, n = 600, 200000 family calls, seeds 4400-4402, one core next to 6 other CPU jobs): simple
1.5728709 on every seed (the u^(-1/2) basin; 0.7 s a run); rich 1.53003, 1.53115, 1.53008 (5 s a run), grades
-1.53042, -1.53431, -1.53186, -1.53263 over seed bases 4400, 5400, 6400, 7400 (mean -1.53231, sd 0.0016: grade_noise).
So the benchmark has headroom: a better family gains 0.041 over the seed (about 25 noise floors), and our classical
record (1.5027571) is 0.030 further. Clipping instead of |v| in project() gives the same rich level (1.5302 vs 1.5304
on seeds 4400-4402).

Registered as 6.2s.
"""

from __future__ import annotations

from fractions import Fraction

from ..structured import StructuredFamily, unwrap
from .autocorrelation import Autocorrelation62, certify as certify62

OBJECTIVE = '''"""Problem 6.2, the objective part (fixed): R = 2n max(a (*) a) / (sum a)^2 for heights a >= 0."""

DOMAIN = (-0.25, 0.25)
N_DEFAULT = 600
EVALS_DEFAULT = 200000


def project(v):
    """a = |v| (f >= 0), scaled to RMS 1 (R does not depend on scale)."""
    h = np.abs(v)
    s = math.sqrt(float(h @ h) / len(h))
    return h / s if s > 0 else h


def objective(h):
    s = float(h.sum())
    if not s > 1e-9 * len(h):
        return math.inf
    return float(2 * len(h) * np.convolve(h, h).max() / (s * s))


def smooth(h, beta):
    """The log-sum-exp (sharpness beta) of r = 2n (h (*) h) / (sum h)^2, and its gradient in h."""
    n = len(h)
    s = float(h.sum())
    if not s > 1e-9 * n:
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
    return (h / h.max()).tolist()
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

RICH = '''K = 64


def family(params, n):
    # a free piecewise-linear profile on K equally spaced knots
    return pw_linear(unit(n), params)


def init_params(rng):
    return list(0.5 + 0.3 * rng.standard_normal(K))


def describe():
    return "64-knot piecewise-linear profile, random starts (64 parameters)"
'''

SEED_VARIANTS = {"simple": SIMPLE, "rich": RICH}


def certify(construction) -> Fraction:
    """R exactly (an upper bound on C_6.2): the heights, or the engine's result dict."""
    return certify62(list(unwrap(construction)))


class AutocorrelationFamily62(StructuredFamily):
    key = "6.2s"
    title = ("autocorrelation inequality, upper bound on C_6.2, by a parametrised family fitted by a fixed optimiser")
    base = Autocorrelation62()
    objective_src = OBJECTIVE
    seed_families = SEED_VARIANTS
    worst_value = 2.0                              # a constant function
    grade_noise = 0.0016                           # the rich family's grade sd over 4 seed sets (the seed's is ~0)
    certify_fn = staticmethod(certify)
    record_name = "6.2_medha_structured"
    statement = """Find a non-negative function f on (-1/4, 1/4) that makes R(f) = max_t (f*f)(t) / (integral of f)^2 \
as small as possible, where f*f is the autoconvolution. For a step function with n equal steps of heights a >= 0, \
exactly R = 2n * max(np.convolve(a, a)) / sum(a)^2; scale does not matter, and a constant function scores 2. The \
one-sided spike f(x) = (x + 1/4)^(-1/2) scores pi/2 = 1.5708 (once conjectured optimal). Records (smaller is better): \
Matolcsi-Vinuesa 1.50972 (208 steps), AlphaEvolve V2 1.50317, TTT-Discover 1.50286 (30,000 steps), 1.5027571 (a \
classical optimiser, our best)."""
    projection = ("The engine takes the absolute value of your heights (f must be non-negative) and rescales them (the "
                  "score does not depend on scale), so only the shape of |family| matters; it must not be 0 everywhere.")
    extra_directions = (
        ("asymmetry", "family",
         "how f differs between its two ends: a symmetric f always scores at least 2 ((f*f)(0) = int f^2 >= 2 (int f)^2), so "
         "the gain comes from asymmetry, e.g. a stronger spike at one end, a tilt, odd cosine modes cos(k pi u), k odd"),
        ("zeros and gaps", "family",
         "where f is 0: the record functions vanish on some intervals and have tall narrow blocks elsewhere; a fitted "
         "gap (a factor that is 0 on a fitted interval) or values that cross 0 (the engine takes |v|)"),
    )
    hints = (
        "The record functions are irregular: a tall block at one end, a body with large oscillations and some exact "
        "zeros, so that f*f has a long flat top (many lags within 1e-6 of the max).",
        "f*f is largest near the middle of its support; moving mass towards one end and leaving gaps flattens its top.",
    )


__all__ = ["AutocorrelationFamily62", "certify", "SEED_VARIANTS", "OBJECTIVE"]
