"""Problem 6.6 (the minimum of the autocorrelation) as a STRUCTURED FAMILY search (medha/discovery/structured.py): the
model writes a parametrised family of step functions, a fixed engine fits its parameters, the exact 6.6 scorer
certifies.

The score is R(f) = min_{0<=t<=1} int f(x) f(x+t) dx / (int |f|)^2, to MAXIMISE (problems/min_autocorrelation.py): for
steps of width 1/m with heights a, exactly R = m min_{k=0..m} c_k / (sum |a|)^2 with c_k = sum_i a_i a_{i+k}. Bounds:
Barnard-Steinerberger 0.37 <= C <= 0.411; ours, classical, 0.410346381562 (m = 10,000, docs/RESULTS_6_6.md), whose
function uses about 1.01-1.03 units of support.

The objective part: f lives on DOMAIN = (0, 1.25), n steps, so m = steps_per_unit(n) = round(n / 1.25) (n = 500: m = 400;
use n a multiple of 5 so the support is exactly 1.25). The engine minimises, so objective() is -R. project() divides by
the mean |height| (heights of any sign are allowed, as in the base problem); smooth() is -(the soft minimum of
r_k = m c_k / (sum |a|)^2 over k = 0..m), i.e. the log-sum-exp of -r, with its exact gradient; finalize() returns the base
problem's construction {"steps_per_unit": m, "heights": a / max |a|}.

Seed families (SEED_VARIANTS): "simple" (the seed of every run: an arcsine-like edge power on the whole domain plus a
constant and one cosine mode, 4 parameters); for calibration, "rich" (a free 64-knot piecewise-linear profile from random
starts); "pointmass" (20 Dec 2026, the structure of Chen and Gu, arXiv 2610.18888, rebuilt from its one-line
description: one cell at x = 0 holding a point mass A * M plus a nondecreasing degree-10 Bernstein density of mass M on
a fitted [b, L], b in (0, 0.5), L in (1, 1.25); 14 parameters, heights = exact cell averages) and "pointmass2" (plus a
second point mass at x = L; it fits to 0). Run with --seed-program problem:pointmass.

Pointmass calibration (20 Dec 2026, scripts/eval/fit_pointmass_6_6.py: engine multi-start at m = 500, then SLSQP on the
minimax epigraph with continuation in m; results/pointmass66): exact R = 0.4098470 (m = 2000), 0.4099082 (m = 5000),
0.4099300 (m = 10000), b = 0.09, L = 1.0001, A / M = 0.67; the family is far below free heights (degree 20: 0.41010 at
m = 2000). But it is the right START: free-height refinement from it (scripts/eval/refine_pointmass_6_6.py, 10-15 min)
keeps the single point-mass cell and reaches 0.410357581 (m = 10000) and 0.410367839 (m = 19996), above our earlier
0.410346382 and 1.0e-5 below Chen and Gu's 0.4103779773.

Calibration (19 Dec 2026, n = 500 (m = 400), 200000 family calls, seeds 4400-4402, one core next to 6 other CPU jobs):
simple 0.3387610 on every seed (symmetric over the whole 1.25 units, so worse than the arcsine's 0.37; 0.6 s a run);
rich 0.39560, 0.39415, 0.39518 (5 s a run), grades 0.39498, 0.39765, 0.39558, 0.39672 over seed bases 4400, 5400, 6400,
7400 (mean 0.39623, sd 0.0012: grade_noise). Headroom: a better family gains 0.057 over the seed; free heights at m = 400
reach 0.409854 (docs/RESULTS_6_6.md), our record (m = 10,000) 0.4103464.

Registered as 6.6s.
"""

from __future__ import annotations

from fractions import Fraction

from ..structured import StructuredFamily, unwrap
from .min_autocorrelation import MinAutocorrelation66, certify as certify66

OBJECTIVE = '''"""Problem 6.6, the objective part (fixed). The score to MAXIMISE is R = m min_{k=0..m} c_k / (sum |a|)^2 with
c_k = sum_i a_i a_{i+k}, for n steps of width 1/m on DOMAIN; the engine minimises, so objective() returns -R."""

DOMAIN = (0.0, 1.25)
N_DEFAULT = 500
EVALS_DEFAULT = 200000


def steps_per_unit(n):
    """m: the number of steps per unit length (n steps cover DOMAIN)."""
    return max(1, int(round(n / (DOMAIN[1] - DOMAIN[0]))))


def project(v):
    """Scale to mean |height| 1 (R does not depend on scale; heights of any sign are allowed)."""
    s = float(np.abs(v).mean())
    return v / s if s > 0 else v


def lags(h, m):
    """c_k = sum_i h_i h_{i+k} for k = 0..m (0 beyond the support)."""
    n = len(h)
    c = np.correlate(h, h, "full")[n - 1:]
    return c[:m + 1] if m < n else np.concatenate([c, np.zeros(m + 1 - n)])


def objective(h):
    """-R (the engine minimises)."""
    n = len(h)
    m = steps_per_unit(n)
    l1 = float(np.abs(h).sum())
    if not l1 > 0:
        return math.inf
    return -float(m * lags(h, m).min() / (l1 * l1))


def smooth(h, beta):
    """-(the soft minimum, sharpness beta, of r_k = m c_k / (sum |h|)^2 over k = 0..m), and its gradient in h."""
    n = len(h)
    m = steps_per_unit(n)
    l1 = float(np.abs(h).sum())
    if not l1 > 0:
        return math.inf, np.zeros(n)
    r = m * lags(h, m) / (l1 * l1)
    x = -r
    top = x.max()
    e = np.exp(beta * (x - top))
    z = e.sum()
    w = e / z
    wk = w[:n]                                        # lags k >= n are 0 whatever h is
    k = len(wk)
    ahead = np.correlate(h, wk, "full")[k - 1:k - 1 + n]          # sum_k w_k h_{j+k}
    behind = np.convolve(h, wk)[:n]                               # sum_k w_k h_{j-k}
    dr = m * (ahead + behind) / (l1 * l1) - 2 * float(w @ r) * np.sign(h) / l1
    return float(top + math.log(z) / beta), -dr


def finalize(h):
    return {"steps_per_unit": steps_per_unit(len(h)), "heights": (h / np.abs(h).max()).tolist()}
'''

SIMPLE = '''def family(params, n):
    # an arcsine-like profile on the whole domain: a constant plus a fitted edge power (alpha < 0: spikes at both ends)
    # plus one cosine mode
    u = unit(n)
    b, a, alpha, c = params
    return b + a * edge(u, alpha) + c * np.cos(2 * np.pi * u)


def init_params(rng):
    return [0.1 * rng.standard_normal(), 1.0 + 0.1 * rng.standard_normal(), -0.5 + 0.05 * rng.standard_normal(),
            0.1 * rng.standard_normal()]


def describe():
    return "constant + edge power (arcsine-like) + 1 cosine mode, symmetric (4 parameters)"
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

POINTMASS = '''DEG = 10
SPIKE2 = False


def family(params, n):
    # a point mass at x = 0 (one cell of mass A * M) plus a nondecreasing polynomial density p of degree DEG on [b, L]
    # (x = 1.25 u; f = 0 elsewhere), in the Bernstein basis with ordered coefficients c_0 <= c_1 <= ... (c_0 = s_0^2,
    # c_j = c_{j-1} + s_j^2): p >= 0 and monotone for every parameter value. M is the density's mass. The heights are the
    # EXACT cell averages (from the antiderivative), so they move smoothly with b and L. With SPIKE2, a second point mass
    # A2 * M at x = L, split linearly between the two nearest cells.
    la, zb, zl = params[0], params[1], params[2]
    s = np.asarray(params[3:4 + DEG], dtype=float)
    b = 0.5 * sigmoid(zb)
    big_l = 1.0 + 0.25 * sigmoid(zl)
    c = np.cumsum(s * s)
    cum = np.concatenate([[0.0], np.cumsum(c)])               # C_i = c_0 + ... + c_{i-1}, i = 0..DEG+1
    x = 1.25 * np.arange(n + 1) / n                           # cell edges
    t = np.clip((x - b) / (big_l - b), 0.0, 1.0)
    k = DEG + 1
    prim = np.zeros(n + 1)                                    # int_0^t p = (L - b) / (DEG + 1) sum_i C_i B_{i,DEG+1}(t)
    for i in range(1, k + 1):
        prim += cum[i] * math.comb(k, i) * t ** i * (1.0 - t) ** (k - i)
    prim *= (big_l - b) / k
    h = np.diff(prim) * n / 1.25                              # cell averages of p
    mass = prim[-1]
    h[0] += math.exp(la) * mass * n / 1.25                    # the point mass at 0
    if SPIKE2:
        pos = min(max(big_l * n / 1.25 - 0.5, 0.0), n - 1.0)
        j = int(pos)
        w = pos - j
        a2 = math.exp(params[4 + DEG]) * mass * n / 1.25
        h[j] += (1.0 - w) * a2
        h[min(j + 1, n - 1)] += w * a2
    return h


def init_params(rng):
    # point mass about 0.6 of the density mass, b about 0.13, L about 1.025, a density rising from about 0 to about 1
    p = [math.log(0.6) + 0.2 * rng.standard_normal(), -1.0 + 0.3 * rng.standard_normal(),
         -2.2 + 0.3 * rng.standard_normal()]
    p += list(np.sqrt(np.linspace(0.0, 0.2, DEG + 1)) + 0.05 * rng.standard_normal(DEG + 1))
    if SPIKE2:
        p.append(math.log(0.02) + 0.2 * rng.standard_normal())
    return p


def describe():
    return f"point mass at 0 + nondecreasing degree-{DEG} Bernstein density on fitted [b, L]" + (
        " + end spike" if SPIKE2 else "")
'''

POINTMASS2 = POINTMASS.replace("SPIKE2 = False\n", "SPIKE2 = True\n", 1)

SEED_VARIANTS = {"simple": SIMPLE, "rich": RICH, "pointmass": POINTMASS, "pointmass2": POINTMASS2}


def certify(construction) -> Fraction:
    """R exactly (a lower bound on C_6.6: round it DOWN): a {"steps_per_unit", "heights"} dict, or the engine's result."""
    return certify66(unwrap(construction))


class MinAutocorrelationFamily66(StructuredFamily):
    key = "6.6s"
    title = ("minimum of the autocorrelation over 0 <= t <= 1, lower bound on C_6.6, by a parametrised family fitted by "
             "a fixed optimiser")
    base = MinAutocorrelation66()
    objective_src = OBJECTIVE
    seed_families = SEED_VARIANTS
    worst_value = 0.0                              # the base problem's grade for an invalid case (a support < 1)
    grade_noise = 0.0012                           # the rich family's grade sd over 4 seed sets (the seed's is ~0)
    certify_fn = staticmethod(certify)
    record_name = "6.6_medha_structured"
    grade_about = ("the mean of the case scores R (R is maximised, so a higher grade is a higher score); every case fits "
                   "the family from scratch with the same family-call budget")
    statement = """Find a function f that makes R(f) = min over 0 <= t <= 1 of g(t) / (integral of |f|)^2 as LARGE as \
possible, where g(t) = int f(x) f(x+t) dx is the autocorrelation. Here f is a step function on the domain [0, 1.25] \
(n steps of width 1/m, m = n / 1.25); with heights a and c_k = sum_i a_i a_{i+k}, exactly R = m * min over k = 0..m of \
c_k / sum(|a|)^2 (g is piecewise linear between the lags k/m, so the minimum is at one of them). Scale does not matter; \
a support shorter than 1 scores 0 (g(1) = 0); the arcsine density 1/sqrt(1 - 4x^2) stretched over a little more than 1 \
unit scores about 0.37. Bounds: 0.37 <= C <= 0.411 (Barnard-Steinerberger); 0.4103464 (a classical optimiser, our best, \
m = 10,000), whose function uses only about 1.01-1.03 units of the support, padded with zeros."""
    projection = ("The engine rescales your heights (the score does not depend on scale; negative heights are allowed "
                  "and count by |a| in the denominator), so only the shape matters; it must not be 0 everywhere. The "
                  "engine minimises -R.")
    extra_directions = (
        ("support length", "family",
         "how much of [0, 1.25] f uses: the optimum uses only about 1.01-1.03 units; a fitted support length L (f = 0 "
         "beyond it, e.g. a profile of u / L times a sigmoid cut-off) instead of spreading f over the whole domain"),
        ("endpoint atoms", "family",
         "the optimum has tall narrow peaks at both ends of its support, about 1 apart (so that g(1) stays large); "
         "fitted endpoint spikes of fitted width on a body that is lower in the middle"),
    )
    hints = (
        "The best functions look like a stretched arcsine density: large at both ends of a support a little longer "
        "than 1, smaller in the middle, with small oscillations that equalise g(t) over most of [0, 1].",
        "If the support is too short g(1) collapses; if it is too long mass is wasted: fit the support length.",
    )


__all__ = ["MinAutocorrelationFamily66", "certify", "SEED_VARIANTS", "OBJECTIVE"]
