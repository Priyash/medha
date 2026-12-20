"""Problem 68a (Korenblum's constant, upper bound; problems/korenblum.py) as a STRUCTURED FAMILY search
(medha/discovery/structured.py): the model writes a parametrised family of coefficient PAIRS (f, g), a fixed engine fits
its parameters, the 68a scorer scores the pair, and records are certified exactly (korenblum.certify).

The heights the engine handles are the two coefficient lists concatenated: h = [a_0..a_{n/2-1}, b_0..b_{n/2-1}],
f = sum a_k z^k, g = sum b_k z^k (degree < n/2 each). The score is the float c*(f, g) of korenblum.pair_score: the
smallest c such that |g|^2 >= (1 + 1e-8) (||g||^2 / ||f||^2) |f|^2 on every circle c <= |z| <= 1 (lower is better;
inf if the unit circle fails), an upper bound on kappa once certified. Record: 0.6778994 (Wang 2008).

The objective part (OBJECTIVE, fixed): korenblum.FLOAT_SRC verbatim (the scorer and its smooth surrogate), plus
project() (each half scaled to Bergman norm 1: c* does not depend on the scale of f or of g), objective() (the grid
c*, or 1 + the unit circle's deficit for an infeasible pair; the problem's evaluate() refines each circle's minimum between the grid angles, so it can be ~1e-6 higher),
smooth() (the root of a log-sum-exp soft minimum over both circles, with its implicit-function gradient; continuous
through the unit-circle boundary), finalize() -> {"f": [...], "g": [...]}.
Extra helpers (extra_fixed_src): half(n), pair(fc, gc, n), lacunary(c, step, shift, n), from_roots(re, im, n).

Seed families (SEED_VARIANTS): "simple" (the seed of every run: f and g dense of degree 3, 8 parameters); for
calibration only, "rich" (f and g dense of degree 31, random starts near f = 1, g = z, 64 parameters) and "rot" (the structure found by
exploration and used by the classical baseline: f = p(z^10), g = z q(z^10), deg p = deg q = 3, 8 parameters).

Calibration (20 Dec 2026, default budget 5000 family calls, n = 128, seeds 4400/4401, one core next to one other job):
simple 0.7071541, 0.7073447 (the f = 1, g = z basin; ~24 s a run); rich 0.7083953, 0.7095791 (7 s); rot 0.6798627,
0.6918141 (20 s). The classical optimiser on the rot structure with continuation in the degree reaches 0.67789949
(certified 0.6778994879, Wang 2008: 0.6778994). So the benchmark has headroom: finding the order-10 rotational
structure gains ~0.03 over the seed, and beating the record needs ~1e-7 below the family's limit (new structure).

Registered as 68as.
"""

from __future__ import annotations

from fractions import Fraction

from ..structured import HELPERS, StructuredFamily, unwrap
from .korenblum import FLOAT_SRC, Korenblum68a, certify as certify68, make_certificate

OBJECTIVE = '''"""Problem 68a, the objective part (fixed): heights = the coefficients of f then of g (two equal halves); the
score is c*(f, g), the smallest c with |g|^2 >= (1 + ETA) (||g||^2 / ||f||^2) |f|^2 on every circle c <= |z| <= 1."""

DOMAIN = (0.0, 1.0)
N_DEFAULT = 128
EVALS_DEFAULT = 5000
''' + FLOAT_SRC + '''

def halves(h):
    k = len(h) // 2
    return h[:k], h[k:2 * k]


def project(h):
    """Each half scaled to Bergman norm 1 (the score does not depend on the scale of f or of g)."""
    f, g = halves(np.asarray(h, dtype=float))
    bf, bg = bergman2(f), bergman2(g)
    if not (bf > 0 and bg > 0):
        return h
    return np.concatenate([f / math.sqrt(bf), g / math.sqrt(bg)])


def objective(h):
    """c*(f, g) on the angle grid; where the unit circle fails, 1 + its deficit (finite, so the engine can rank
    infeasible pairs; any feasible pair scores below 1)."""
    f, g = halves(h)
    v = pair_score(f, g)
    if math.isfinite(v):
        return v
    bf, bg = bergman2(f), bergman2(g)
    if not (bf > 0 and bg > 0):
        return math.inf
    d = math.log(bg / bf) + math.log1p(ETA) - float(log_ratio(f, g, [1.0], n_angles(f, g)).min())
    return 1.0 + d if math.isfinite(d) else math.inf


def smooth(h, beta):
    f, g = halves(h)
    return smooth_score(f, g, beta)


def finalize(h):
    f, g = halves(np.asarray(h, dtype=float))
    return {"f": (f / np.abs(f).max()).tolist(), "g": (g / np.abs(g).max()).tolist()}
'''

EXTRA = '''# ---------------------------------------------------------------------------------------------- 68a helpers
def half(n):
    """The number of coefficients of each polynomial (f and g have degree < half(n))."""
    return n // 2


def pair(fc, gc, n):
    """The heights of the pair: the coefficients of f, then of g, each zero-padded (or cut) to half(n)."""
    k = n // 2
    out = np.zeros(2 * k)
    fc = np.asarray(fc, dtype=float).ravel()[:k]
    gc = np.asarray(gc, dtype=float).ravel()[:k]
    out[:fc.size] = fc
    out[k:k + gc.size] = gc
    return out


def lacunary(c, step, shift, n):
    """half(n) coefficients with c[j] at the power shift + step * j (e.g. p(z^10) * z: step 10, shift 1)."""
    k = n // 2
    out = np.zeros(k)
    for j, x in enumerate(np.asarray(c, dtype=float).ravel()):
        i = int(shift) + int(step) * j
        if 0 <= i < k:
            out[i] = x
    return out


def from_roots(re, im, n):
    """half(n) real coefficients of prod_j (z - w_j)(z - conj w_j) over w_j = re[j] + i im[j] (one real factor
    z - re[j] where im[j] == 0), leading coefficient 1, zero-padded."""
    p = np.array([1.0])
    for a, b in zip(np.asarray(re, dtype=float).ravel(), np.asarray(im, dtype=float).ravel()):
        if b == 0:
            p = np.convolve(p, [-a, 1.0])
        else:
            p = np.convolve(p, [a * a + b * b, -2 * a, 1.0])
    out = np.zeros(n // 2)
    m = min(p.size, out.size)
    out[:m] = p[:m]
    return out
'''

SIMPLE = '''def family(params, n):
    # f and g dense polynomials of degree 3
    return pair(params[:4], params[4:8], n)


def init_params(rng):
    return list(rng.standard_normal(4)) + [0.3 * rng.standard_normal(), 1.0 + 0.3 * rng.standard_normal(),
                                           0.3 * rng.standard_normal(), 0.3 * rng.standard_normal()]


def describe():
    return "f, g dense of degree 3 (8 parameters)"
'''

RICH = '''K = 32


def family(params, n):
    # f and g dense polynomials of degree K - 1, all coefficients free
    return pair(params[:K], params[K:2 * K], n)


def init_params(rng):
    # near the baseline f = 1, g = z (score 0.7071), with a random spread decaying with the degree
    spread = 0.05 / (1.0 + np.arange(K))
    f = spread * rng.standard_normal(K)
    g = spread * rng.standard_normal(K)
    f[0] += 1.0
    g[1] += 1.0
    return list(f) + list(g)


def describe():
    return "f, g dense of degree 31, random starts near f = 1, g = z (64 parameters)"
'''

ROT = '''N = 10


def family(params, n):
    # rotational symmetry of order N: f = p(z^N), g = z q(z^N) with deg p = deg q = 3
    return pair(lacunary(params[:4], N, 0, n), lacunary(params[4:8], N, 1, n), n)


def init_params(rng):
    return [0.4 + 0.1 * rng.standard_normal(), 0.7 + 0.1 * rng.standard_normal(), 0.2 * rng.standard_normal(), 0.0,
            1.0, 0.9 + 0.1 * rng.standard_normal(), 0.2 * rng.standard_normal(), 0.0]


def describe():
    return "f = p(z^10), g = z q(z^10), deg p = deg q = 3 (8 parameters)"
'''

SEED_VARIANTS = {"simple": SIMPLE, "rich": RICH, "rot": ROT}


def certify(construction, c=None) -> Fraction:
    """A certified upper bound on kappa from a fitted pair (the engine's result dict, a {"f", "g"} pair, or a full
    certificate {"c", "f", "g"}): made exact by korenblum.make_certificate when it has no "c"; ValueError if it fails."""
    h = unwrap(construction)
    if isinstance(h, dict) and "c" in h:
        return certify68(h)
    return certify68(make_certificate(h["f"], h["g"], c=c))


class KorenblumFamily68a(StructuredFamily):
    key = "68as"
    title = "Korenblum's constant, upper bound (68a), by a parametrised family of polynomial pairs fitted by a fixed optimiser"
    base = Korenblum68a()
    objective_src = OBJECTIVE
    seed_families = SEED_VARIANTS
    worst_value = 0.75                             # a case that fails (f = 1, g = z scores 0.7071)
    grade_noise = 0.0
    default_budget_s = 90.0                        # a run takes ~30 s at the default budget (one core)
    certify_fn = staticmethod(certify)
    record_name = "68a_medha_structured"
    helpers = HELPERS | {"half", "pair", "lacunary", "from_roots"}
    statement = """Korenblum's constant kappa is the largest c such that for all f, g analytic in the unit disc, \
|f(z)| <= |g(z)| on the annulus c < |z| < 1 implies ||f|| <= ||g||, with the Bergman norm ||f||^2 = (1/pi) int |f|^2 dA \
= sum a_k^2 / (k + 1) for f = sum a_k z^k. A pair of polynomials (f, g) with ||f|| > ||g|| and |f| <= |g| on \
c <= |z| <= 1 (g without zeros there) proves kappa < c. The score of a pair is the smallest such c after rescaling f \
(the scales of f and g do not matter): smaller is better. f = 1, g = z scores 1/sqrt(2) = 0.70711. Records: \
0.6778994 (C. Wang 2008, numerical, untouched since); kappa > 0.4263 is proved, 0.5276 claimed."""
    projection = ("The heights are the n/2 coefficients of f followed by the n/2 coefficients of g (real numbers); the "
                  "engine rescales each half (the score does not depend on the scale of f or of g).")
    extra_directions = (
        ("symmetry", "family",
         "rotational structure: coefficients only at powers in an arithmetic progression (lacunary(c, step, shift, n)), "
         "e.g. f = p(z^N), g = z^s q(z^N); or a symmetric part plus a small free correction"),
        ("zeros of g", "family",
         "where g vanishes: g must have no zeros in the annulus, and its zeros inside |z| < c are what lets f be larger "
         "in norm; place them with from_roots(re, im, n) (fitted moduli and angles)"),
    )
    hints = ()

    def extra_fixed_src(self) -> str:
        return EXTRA

    def prompt_block(self, hints: bool = False) -> str:
        return f"""Problem {self.key}: {self.title}
{self.statement.strip()}

You do not write the optimiser. You write a PARAMETRISED FAMILY of polynomial pairs, at most 80 lines of Python \
(numpy is imported as np, and math), defining
  family(params, n) -> heights   (required) n numbers: the n/2 coefficients a_0, a_1, ... of f, then the n/2 \
coefficients of g; params is a numpy array of floats
  init_params(rng) -> list       (required) the starting values; its length is the number of parameters K \
(1 <= K <= 64); rng is a numpy Generator: use it to spread the starts
  describe() -> str              (optional) one line naming the family
A fixed engine (identical in every run) fits the parameters: {self.starts} starts, each from init_params(rng), each \
L-BFGS on a smooth surrogate of the score whose sharpness rises in 5 stages; the gradient is exact in the coefficients \
and by forward differences in the parameters, so one step costs K + 1 family calls; then the best start is polished. \
The budget is {self.evals} family calls per run, with n = {self.n} (degree < {self.n // 2}). {self.projection} The \
program's score is the score of the best pair the fit reached. So what matters is the SHAPE CLASS: a family that \
contains better pairs, with few well-scaled parameters the optimiser can fit.
Helpers you may call: half(n) (= n // 2, the coefficients per polynomial), pair(fc, gc, n) (the heights from two \
coefficient lists, zero-padded), lacunary(c, step, shift, n) (c[j] at the power shift + step * j), from_roots(re, im, n) \
(the monic real polynomial with zeros re[j] +- i im[j]), sigmoid(z), softplus(z)."""

    def certify(self, construction) -> Fraction:
        return certify(construction)


__all__ = ["KorenblumFamily68a", "certify", "SEED_VARIANTS", "OBJECTIVE", "EXTRA"]
