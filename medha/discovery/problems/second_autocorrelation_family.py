"""Problem 6.3 (the second autocorrelation inequality) as a STRUCTURED FAMILY search (medha/discovery/structured.py): the
model writes a parametrised family of non-negative step functions, a fixed engine fits its parameters, the exact 6.3
scorer certifies.

The score is Q(f) = ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf) for f >= 0, to MAXIMISE (problems/second_autocorrelation.py):
for n equal steps with heights a >= 0 and c = a (*) a, exactly Q = (2 sum c_k^2 + sum c_k c_{k+1}) / (3 sum c_k max c_k).
Records: AlphaEvolve V2 0.9610 (50,000 steps); ours, classical, 0.9613352427 (126,980 steps).

The objective part: the engine minimises, so objective() is -Q. project() takes |v| (f >= 0) and divides by the RMS
height; smooth() is -Q with max c replaced by the log-sum-exp of r = c / mean(c) (sharpness beta), with its exact
gradient; finalize() scales to max a = 1.

Seed families (SEED_VARIANTS): "simple" (the seed of every run: a symmetric profile, a constant plus a fitted edge power
plus one cosine mode, 4 parameters); for calibration, "rich" (a free 64-knot piecewise-linear profile from random starts).

Calibration (19 Dec 2026, n = 600, 200000 family calls, seeds 4400-4402, one core next to 6 other CPU jobs): simple
0.7238857 on every seed (0.7 s a run); rich 0.86607, 0.87175, 0.87076 (5 s a run), grades 0.86953, 0.87458, 0.86830,
0.87606 over seed bases 4400, 5400, 6400, 7400 (mean 0.87212, sd 0.0038: grade_noise 0.004). Headroom: a better family
gains 0.148 over the seed; our classical record (0.9613352, at 126,980 steps) is 0.089 further (part of that is
resolution: n = 600 here).

Registered as 6.3s.
"""

from __future__ import annotations

from fractions import Fraction

from ..structured import StructuredFamily, unwrap
from .second_autocorrelation import SecondAutocorrelation63, certify as certify63

OBJECTIVE = '''"""Problem 6.3, the objective part (fixed). The score to MAXIMISE is Q = (2 sum c_k^2 + sum c_k c_{k+1}) /
(3 sum c_k max c_k) with c = a (*) a, a >= 0; the engine minimises, so objective() returns -Q."""

DOMAIN = (-0.25, 0.25)
N_DEFAULT = 600
EVALS_DEFAULT = 200000


def project(v):
    """a = |v| (f >= 0), scaled to RMS 1 (Q does not depend on scale)."""
    h = np.abs(v)
    s = math.sqrt(float(h @ h) / len(h))
    return h / s if s > 0 else h


def objective(h):
    """-Q (the engine minimises)."""
    c = np.convolve(h, h)
    s = float(c.sum())
    if not s > 0:
        return math.inf
    return -float((2 * (c @ c) + c[:-1] @ c[1:]) / (3 * s * c.max()))


def smooth(h, beta):
    """-Q with max c replaced by its log-sum-exp (sharpness beta, on r = c / mean c), and its gradient in h."""
    n = len(h)
    c = np.convolve(h, h)
    s = float(c.sum())
    if not s > 0:
        return math.inf, np.zeros(n)
    k = len(c)
    r = c * (k / s)
    m = r.max()
    e = np.exp(beta * (r - m))
    z = e.sum()
    w = e / z
    big = m + math.log(z) / beta                      # the smooth max of r; max c = big * s / k
    num = 2 * float(c @ c) + float(c[:-1] @ c[1:])
    q = num * k / (3 * s * s * big)
    dnum = 4 * c
    dnum[1:] += c[:-1]
    dnum[:-1] += c[1:]
    dq = q * (dnum / num - 2 / s - ((k / s) * w - float(w @ r) / s) / big)
    return -q, -2 * np.correlate(dq, h, "valid")


def finalize(h):
    return (h / h.max()).tolist()
'''

SIMPLE = '''def family(params, n):
    # a symmetric profile: a constant plus a fitted power of the distance to the ends plus one cosine mode
    u = unit(n)
    b, a, alpha, c = params
    return b + a * edge(u, alpha) + c * np.cos(2 * np.pi * u)


def init_params(rng):
    return [1.0 + 0.1 * rng.standard_normal(), 0.5 + 0.1 * rng.standard_normal(), 0.5 + 0.1 * rng.standard_normal(),
            0.1 * rng.standard_normal()]


def describe():
    return "constant + edge power + 1 cosine mode, symmetric (4 parameters)"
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
    """Q exactly (a lower bound on C_6.3: round it DOWN): the heights, or the engine's result dict."""
    return certify63(list(unwrap(construction)))


class SecondAutocorrelationFamily63(StructuredFamily):
    key = "6.3s"
    title = ("second autocorrelation inequality, lower bound on C_6.3, by a parametrised family fitted by a fixed "
             "optimiser")
    base = SecondAutocorrelation63()
    objective_src = OBJECTIVE
    seed_families = SEED_VARIANTS
    worst_value = 2 / 3                            # a constant function
    grade_noise = 0.004                            # the rich family's grade sd over 4 seed sets: 0.0038
    certify_fn = staticmethod(certify)
    record_name = "6.3_medha_structured"
    grade_about = ("the mean of the case scores Q (Q is maximised, so a higher grade is a higher score); every case fits "
                   "the family from scratch with the same family-call budget")
    statement = """Find a non-negative function f that makes Q(f) = ||f*f||_2^2 / (||f*f||_1 ||f*f||_inf) as LARGE as \
possible (Q <= 1 always; f*f is the autoconvolution). For a step function with n equal steps of heights a >= 0 and \
c = np.convolve(a, a), exactly Q = (2 sum c_k^2 + sum c_k c_{k+1}) / (3 sum c_k max c_k); scale and translation do not \
matter, and a constant function scores 2/3 (f*f is a triangle). Q is near 1 when f*f is flat-topped: close to its \
maximum over most of its support. Records (larger is better): Matolcsi-Vinuesa 0.88922, AlphaEvolve 0.8962, \
Jaech-Joseph 0.9414 (2399 steps), AlphaEvolve V2 0.9610 (50,000 steps), 0.9613352 (a classical optimiser, our best, \
126,980 steps)."""
    projection = ("The engine takes the absolute value of your heights (f must be non-negative) and rescales them (the "
                  "score does not depend on scale), so only the shape of |family| matters; it must not be 0 everywhere. "
                  "The engine minimises -Q.")
    extra_directions = (
        ("flat top of f*f", "family",
         "what makes f*f flat-topped: f with high values near both ends and a lower middle (a U shape), or a comb of "
         "evenly spaced blocks whose autoconvolution overlaps into a plateau"),
        ("irregular fine structure", "family",
         "the extremisers are highly irregular: many narrow blocks with gaps (values crossing 0: the engine takes |v|), "
         "or oscillating modes of fitted frequency on top of a smooth envelope"),
    )
    hints = (
        "The record functions are highly irregular, with many spikes and gaps, and their autoconvolution is almost "
        "constant over most of its support.",
        "Symmetry is not required; a fitted envelope times a fitted oscillation can put mass in many narrow blocks.",
    )


__all__ = ["SecondAutocorrelationFamily63", "certify", "SEED_VARIANTS", "OBJECTIVE"]
