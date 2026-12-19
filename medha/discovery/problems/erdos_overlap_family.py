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
"""

from __future__ import annotations

from fractions import Fraction

from ..structured import StructuredFamily, unwrap
from .erdos_overlap import ErdosMinimumOverlap65, certify as certify65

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

SEED_VARIANTS = {"simple": SIMPLE, "rich": RICH, "symmetric": SYMMETRIC}


def certify(construction) -> Fraction:
    """M(p) exactly (an upper bound on C_6.5): the heights, or the engine's result dict."""
    return certify65(list(unwrap(construction)))


class ErdosOverlapFamily65(StructuredFamily):
    key = "6.5s"
    title = "Erdős minimum overlap problem, upper bound on C_6.5, by a parametrised family fitted by a fixed optimiser"
    base = ErdosMinimumOverlap65()
    objective_src = OBJECTIVE
    seed_families = SEED_VARIANTS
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


__all__ = ["ErdosOverlapFamily65", "certify", "SEED_VARIANTS", "OBJECTIVE"]
