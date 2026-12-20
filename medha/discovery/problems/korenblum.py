"""Problem 68a of Tao's optimization-constants repository: Korenblum's constant kappa, UPPER bound.

Definition (data/constructions/optimizationproblems/constants/68a.md, quoting Chakraborty and Solynin, "Korenblum-type
extremal problems in Bergman spaces", arXiv:1507.06356, abstract): A^2(D) is the Bergman space of analytic f on the
unit disc D with ||f||_2^2 = (1/pi) int_D |f|^2 dA < infinity; A(c, 1) = {c < |z| < 1}. Korenblum's maximum principle:
there is kappa in (0, 1) such that whenever f, g are analytic in D and |f(z)| <= |g(z)| on A(kappa, 1), then
||f||_2 <= ||g||_2. C_68 = kappa is the largest constant for which this implication holds. Recorded bounds (page, 20 Dec
2026): 0.52755* <= kappa < 0.6778994; the upper bound is C. Wang, "Domination in the Bergman space and Korenblum's
constant", Integral Equations Operator Theory 61 (2008) 423-432 (a "numerical" bound; the page gives no construction).

For a polynomial f = sum a_k z^k, ||f||^2 = sum |a_k|^2 / (k + 1) (exact: (1/pi) int r^(2k) dA = 1/(k + 1)).

Certificate of an upper bound (what certify() checks, all in exact rational arithmetic): a rational c in (0, 1) and two
polynomials f, g with REAL rational coefficients such that
  (i)   ||f||^2 > ||g||^2                                   (exact rational sums);
  (ii)  T_r(theta) = |g(r e^{i theta})|^2 - |f(r e^{i theta})|^2 > 0 for every theta, for r = c and r = 1;
  (iii) g has no zeros in c < |z| < 1: the numbers of zeros of g(z) and of g(c z) in the open unit disc are equal.
Then kappa < c. Proof: by (ii) g has no zeros on the two circles, so by (iii) none on the closed annulus, f/g is
analytic on a neighbourhood of it and |f/g| < 1 on its boundary, hence (maximum principle) on the closed annulus, and by
continuity on A(c', 1) for some c' < c. So (f, g) satisfies the hypothesis on A(k, 1) for every k >= c' while
||f|| > ||g||: no constant k >= c' has the property, and kappa <= c' < c.
How each step is verified exactly:
  (ii) real coefficients make T_r even, T_r = C_0 + 2 sum_k C_k cos(k theta), so |T_r''| <= L2 = 2 sum k^2 |C_k|
       (C_k exact rationals). theta in [0, pi/2] is parametrised by rational t in [0, 1] (theta = 2 arctan t, the exact
       rational point w = (1 - t^2 + 2it) / (1 + t^2) on the circle, |d theta / dt| <= 2); theta in [pi/2, pi] by -w
       (T_r(pi - theta) = T_r(theta - pi)). On each t-interval [t_a, t_b], T_r >= min(T(t_a), T(t_b)) - L2 H^2 / 8 with
       H = 2 (t_b - t_a) (a bound on the theta-length); T at the endpoints is evaluated EXACTLY (homogeneous integer
       Horner in Gaussian integers); an interval whose bound is not positive is bisected (adaptive, dyadic t).
  (iii) the Schur-Cohn recursion in integers: for p of degree n with no zeros on |z| = 1, Tp = a_0 p - a_n p*
       (p*(z) = z^n p(1/z)) has degree < n, and #zeros(p) = #zeros(Tp) if a_0^2 > a_n^2, n - #zeros(Tp) if
       a_0^2 < a_n^2 (Rouche on |z| = 1, where |p*| = |p|); a_0^2 = a_n^2 is refused (no conclusion). Each Tp is
       divided by the gcd of its coefficients (a positive constant: zeros unchanged).

The fast float score of a pair (f, g) (pair_score, used by search): scale f so that ||f||^2 = (1 + ETA) ||g||^2
(scale does not matter otherwise: the problem is invariant under f -> s f, g -> t g separately), and return
c*(f, g) = inf{c : |g|^2 >= (1 + ETA) rho |f|^2 on every circle |z| = r, c <= r <= 1}, rho = ||g||^2 / ||f||^2,
computed on M_THETA angles by a scan of radii and bisection; inf if the unit circle already fails. Lower is better.
make_certificate turns a float pair into an exact certificate at a rational c just above c* (the relative margin ETA
leaves room for the rounding), and certify() checks it. Problem.evaluate reports the float score (a certify() call
takes seconds); records are certified.

Construction format: {"f": [a_0, ..., a_n], "g": [b_0, ..., b_m]} (numbers; for certify also "c"; numbers may be ints,
floats (taken exactly) or strings "p/q"). The engine's flat format (structured family, problems below) is the
concatenation of the two coefficient lists (equal halves).

Seed and sanity check: f = 1, g = z scores sqrt((1 + ETA) / 2) = 0.7071068 (kappa < 1/sqrt 2 for every c > 1/sqrt 2;
f = 1, g = lambda z with 1/c < lambda < sqrt 2 is an exact certificate).

Results (20 Dec 2026, scripts/eval/opt_68a.py, CPU only): dense random pairs of degree <= 31 stall near the trivial
f = g or the baseline (c* >= 0.708). The rotationally symmetric pairs f = p(z^10), g = z q(z^10) are the right
structure: c* = 0.6795018 (deg p = deg q = 1), 0.6779364 (2), 0.6779005 (3), 0.67789955 (4), 0.67789950 (5),
0.67789949 (6); certified kappa < 0.6778994879 (data/constructions/68a_medha_classical.json, deg 61). This reproduces
Wang's 0.6778994 to his seven printed digits, so his bound is very probably this family's limit; it does NOT beat it
(0.6778994879 > 0.6778994). Other orders are worse (N = 9: 0.67817, N = 11: 0.67876; g = z^2 q(z^N), N = 19, 21: no
feasible pair found), and freeing all 144 coefficients of the N = 10 optimum (degree 71; two kicked restarts, amplitudes 1e-4
and 1e-3, 5 minutes) found no symmetry-breaking gain (0.6778998 at best). Symmetry is a critical point for
non-symmetric perturbations, so a gain needs a genuinely different structure, not a local polish.
"""

from __future__ import annotations

import math
from fractions import Fraction
from math import gcd

import numpy as np

from ..problem import Problem, Score

WANG_2008 = 0.6778994

# The float scorer and its smoothed surrogate, as source text: run here (exec below) and embedded verbatim in the
# structured-family program (korenblum_family.py), which runs alone in the sandbox (numpy as np, math).
FLOAT_SRC = '''
ETA = 1e-8               # relative margin of the float score (room for the exact certificate's rounding)
M_THETA = 2048           # angles per circle (at least 2 x the degree is used)
R_MIN = 0.3              # the radius scan stops here (kappa > 0.42 is known, so nothing below matters)
DR = 0.01                # the radius scan's step (then bisection)


def bergman2(a):
    """||sum a_k z^k||^2 = sum a_k^2 / (k + 1) (the normalised Bergman norm, squared)."""
    a = np.asarray(a, dtype=float)
    return float(np.sum(a * a / np.arange(1, a.size + 1)))


def n_angles(*polys):
    m = M_THETA
    while m < 2 * max(len(p) for p in polys):
        m *= 2
    return m


def circle_values(a, radii, m):
    """a(r e^{-2 pi i j / m}) for j < m (the same point set as e^{+...}), one row per r in radii."""
    a = np.asarray(a, dtype=float)
    k = np.arange(a.size)
    rad = np.asarray(radii, dtype=float).reshape(-1, 1)
    return np.fft.fft(a[None, :] * rad ** k[None, :], m, axis=1)


def log_ratio(f, g, radii, m):
    """log |g|^2 - log |f|^2 on the circles (+inf where f = 0, -inf where g = 0)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        F = circle_values(f, radii, m)
        G = circle_values(g, radii, m)
        v = np.log(np.abs(G) ** 2) - np.log(np.abs(F) ** 2)
    return np.where(np.isnan(v), np.inf, v)


def ratio_at(f, g, theta, r):
    """log |g|^2 - log |f|^2 at the points r e^{-i theta} (direct evaluation)."""
    z = r * np.exp(-1j * np.asarray(theta, dtype=float))
    with np.errstate(divide="ignore", invalid="ignore"):
        v = np.log(np.abs(np.polyval(g[::-1], z)) ** 2) - np.log(np.abs(np.polyval(f[::-1], z)) ** 2)
    return np.where(np.isnan(v), np.inf, v)


def min_ratio_fine(f, g, r, m, cand=24, iters=40):
    """min over theta of log |g|^2 - log |f|^2 on |z| = r: the m-point grid, then golden-section refinement of the
    `cand` lowest local minima within one grid step (the grid alone misses the minimum by O(T'' / m^2))."""
    v = log_ratio(f, g, [r], m)[0]
    loc = np.nonzero((v <= np.roll(v, 1)) & (v <= np.roll(v, -1)))[0]
    if loc.size == 0:
        loc = np.array([int(np.argmin(v))])
    loc = loc[np.argsort(v[loc])[:cand]]
    h = 2 * math.pi / m
    a = loc * h - h
    b = loc * h + h
    phi = (math.sqrt(5) - 1) / 2
    x1 = b - phi * (b - a)
    x2 = a + phi * (b - a)
    v1 = ratio_at(f, g, x1, r)
    v2 = ratio_at(f, g, x2, r)
    for _ in range(iters):
        left = v1 < v2                       # minimum in [a, x2]: b <- x2, x2 <- x1, new x1; else symmetric
        a, b = np.where(left, a, x1), np.where(left, x2, b)
        x1, x2, v1, v2 = (np.where(left, b - phi * (b - a), x2), np.where(left, x1, a + phi * (b - a)),
                          np.where(left, 0.0, v2), np.where(left, v1, 0.0))
        vn = ratio_at(f, g, np.where(left, x1, x2), r)
        v1 = np.where(left, vn, v1)
        v2 = np.where(left, v2, vn)
    return float(min(v.min(), v1.min(), v2.min()))


def pair_score(f, g, eta=ETA, m=None, fine=False):
    """c*(f, g): the smallest c such that |g|^2 >= (1 + eta) rho |f|^2 on every circle c <= |z| <= 1 (rho =
    ||g||^2 / ||f||^2), by a radius scan and bisection on m angles (fine: each circle's minimum refined between the
    angles, as certification needs); inf if the unit circle fails. Lower is better."""
    f = np.asarray(f, dtype=float)
    g = np.asarray(g, dtype=float)
    bf, bg = bergman2(f), bergman2(g)
    if not (bf > 0 and bg > 0 and math.isfinite(bf) and math.isfinite(bg)):
        return math.inf
    m = m or n_angles(f, g)
    target = math.log(bg / bf) + math.log1p(eta)

    def margin(radii):
        if fine:
            return np.array([min_ratio_fine(f, g, float(r), m) for r in radii]) - target
        return log_ratio(f, g, radii, m).min(axis=1) - target

    if not margin([1.0])[0] >= 0:
        return math.inf
    radii = np.arange(1.0 - DR, R_MIN - 1e-12, -DR)
    mr = log_ratio(f, g, radii, m).min(axis=1) - target
    neg = np.nonzero(~(mr >= 0))[0]
    if neg.size == 0:
        c = R_MIN
    else:
        lo = float(radii[neg[0]])
        hi = float(radii[neg[0] - 1]) if neg[0] > 0 else 1.0
        if fine:
            while hi < 1.0 and not margin([hi])[0] >= 0:
                lo, hi = hi, min(1.0, hi + DR)
        for _ in range(48):
            mid = 0.5 * (lo + hi)
            if margin([mid])[0] >= 0:
                hi = mid
            else:
                lo = mid
        c = hi
    gt = np.trim_zeros(g, "b")
    if gt.size > 1:                          # a zero of g in the annulus that the angle grid missed
        with np.errstate(all="ignore"):
            z = np.abs(np.roots(gt[::-1]))
        inside = z[(z >= c) & (z <= 1.0 + 1e-12)]
        if inside.size:
            c = min(1.0, float(inside.max()) * (1 + 1e-9))
    return float(c)


def softmin_parts(f, g, r, beta, target, m):
    """The soft minimum Psi(r) of the log ratios on the circles |z| = r and |z| = 1, minus target, with its gradient in
    (f, g) and its derivative in r."""
    k = np.arange(f.size)
    out = {}
    vs, parts = [], []
    for rad in (r, 1.0):
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            F = np.fft.fft(f * rad ** k, m)
            G = np.fft.fft(g * rad ** k, m)
            F2 = np.abs(F) ** 2
            G2 = np.abs(G) ** 2
            v = np.log(G2) - np.log(F2)
        v = np.where(np.isnan(v), np.inf, v)
        vs.append(v)
        parts.append((rad, F, G, F2, G2))
    v = np.concatenate(vs)
    lo = v.min()
    if not math.isfinite(lo):
        return None
    e = np.exp(-beta * (v - lo))
    z = e.sum()
    w = e / z
    out["psi"] = float(lo - math.log(z) / beta - target)
    gf = np.zeros(f.size)
    gg = np.zeros(f.size)
    dr = 0.0
    for i, (rad, F, G, F2, G2) in enumerate(parts):
        ww = w[i * m:(i + 1) * m]
        with np.errstate(divide="ignore", invalid="ignore"):
            af = np.where(F2 > 0, ww * np.conj(F) / F2, 0)
            ag = np.where(G2 > 0, ww * np.conj(G) / G2, 0)
        # d/da_k of log|F|^2 at the points e^{-i theta_j}: 2 Re(conj F e^{-i k theta}) r^k / |F|^2
        gf -= 2 * np.real(np.fft.fft(af, m)[:f.size]) * rad ** k
        gg += 2 * np.real(np.fft.fft(ag, m)[:f.size]) * rad ** k
        if i == 0:
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                dF = np.fft.fft(k * f * rad ** np.maximum(k - 1, 0), m)
                dG = np.fft.fft(k * g * rad ** np.maximum(k - 1, 0), m)
                dv = 2 * np.real(np.where(G2 > 0, dG / G, 0)) - 2 * np.real(np.where(F2 > 0, dF / F, 0))
            dr = float(ww @ dv)
    out["gf"], out["gg"], out["dr"] = gf, gg, dr
    return out


def soft_scan(f, g, radii, beta, target, m):
    """Psi(r) (softmin_parts' value) for many radii at once."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        v = log_ratio(f, g, radii, m)
        v1 = log_ratio(f, g, [1.0], m)[0]
    v = np.concatenate([v, np.broadcast_to(v1, v.shape)], axis=1)
    lo = v.min(axis=1, keepdims=True)
    with np.errstate(invalid="ignore", over="ignore"):
        z = np.exp(-beta * (v - lo)).sum(axis=1)
        out = lo[:, 0] - np.log(z) / beta - target
    return np.where(np.isfinite(out), out, -np.inf)


def smooth_score(f, g, beta, eta=ETA, m=None):
    """A smooth upper surrogate of c*(f, g) (the root of the soft minimum Psi, over both circles, of the log ratios
    minus log((1 + eta) rho)) and its gradient in (f, g); 1 - Psi(1) where the unit circle fails (continuous at 1)."""
    f = np.asarray(f, dtype=float)
    g = np.asarray(g, dtype=float)
    size = max(f.size, g.size)
    f = np.concatenate([f, np.zeros(size - f.size)])
    g = np.concatenate([g, np.zeros(size - g.size)])
    bf, bg = bergman2(f), bergman2(g)
    zero = np.zeros(2 * size)
    if not (bf > 0 and bg > 0):
        return math.inf, zero
    m = m or n_angles(f, g)
    kk = np.arange(1, size + 1)
    target = math.log(bg / bf) + math.log1p(eta)
    t_f = 2 * f / (kk * bf)                  # d target / d f
    t_g = -2 * g / (kk * bg)

    def at(r):
        return softmin_parts(f, g, r, beta, target, m)

    p1 = at(1.0)
    if p1 is None:
        return math.inf, zero
    if p1["psi"] < 0:
        grad = -np.concatenate([p1["gf"] + t_f, p1["gg"] + t_g])
        return 1.0 - p1["psi"], grad
    radii = np.arange(1.0 - DR, R_MIN - 1e-12, -DR)
    psi = soft_scan(f, g, radii, beta, target, m)
    neg = np.nonzero(~(psi >= 0))[0]
    if neg.size == 0:
        return R_MIN, zero
    lo = float(radii[neg[0]])
    hi = float(radii[neg[0] - 1]) if neg[0] > 0 else 1.0
    plo = float(psi[neg[0]]) if math.isfinite(psi[neg[0]]) else -1.0
    phi = float(psi[neg[0] - 1]) if neg[0] > 0 else p1["psi"]
    for it in range(60):                     # Illinois regula falsi on the bracket [lo, hi], psi(lo) < 0 <= psi(hi)
        if hi - lo < 1e-13:
            break
        mid = hi - phi * (hi - lo) / (phi - plo) if phi - plo > 0 else 0.5 * (lo + hi)
        if not lo < mid < hi or it % 4 == 3:
            mid = 0.5 * (lo + hi)
        p = at(mid)
        pm = p["psi"] if p is not None else -1.0
        if pm >= 0:
            hi, phi = mid, pm
            plo *= 0.5
        else:
            lo, plo = mid, pm
            phi *= 0.5
    p = at(hi)
    if p is None:
        return hi, zero
    dr = max(p["dr"], 1e-6)
    grad = -np.concatenate([p["gf"] + t_f, p["gg"] + t_g]) / dr
    return hi, grad
'''

_NS: dict = {"np": np, "math": math}
exec(compile(FLOAT_SRC, "<korenblum float scorer>", "exec"), _NS)
ETA: float = _NS["ETA"]
bergman2 = _NS["bergman2"]
pair_score = _NS["pair_score"]
smooth_score = _NS["smooth_score"]
log_ratio = _NS["log_ratio"]


# ---------------------------------------------------------------------------------------------- exact arithmetic
def _q(x) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, (int, np.integer)):
        return Fraction(int(x))
    if isinstance(x, str):
        return Fraction(x.strip())
    if isinstance(x, (float, np.floating)):
        if not math.isfinite(float(x)):
            raise ValueError("non-finite coefficient")
        return Fraction(float(x))
    raise ValueError(f"not a number: {x!r}")


def _trim(a: list) -> list:
    a = list(a)
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def bergman2_exact(a) -> Fraction:
    return sum((_q(x) ** 2 / (k + 1) for k, x in enumerate(a)), Fraction(0))


def _common_int(*polys) -> tuple[int, list[list[int]]]:
    """A common denominator D and the integer polynomials D * p."""
    den = 1
    for p in polys:
        for x in p:
            den = den * x.denominator // gcd(den, x.denominator)
    return den, [[int(x * den) for x in p] for p in polys]


def zeros_in_disc(a: list[int]) -> int:
    """The number of zeros (with multiplicity) in |z| < 1 of the integer polynomial sum a_k z^k, which must have no
    zeros on |z| = 1 (the caller's guarantee; the recursion then never meets one), by the Schur-Cohn recursion.
    ValueError on the singular case a_0^2 = a_n^2 (no conclusion)."""
    p = [int(x) for x in a]
    while len(p) > 1 and p[-1] == 0:
        p.pop()
    if not any(p):
        raise ValueError("the zero polynomial")
    stack = []
    while len(p) > 1:
        n = len(p) - 1
        a0, an = p[0], p[-1]
        d = a0 * a0 - an * an
        if d == 0:
            raise ValueError("Schur-Cohn singular step (|a_0| = |a_n|): no conclusion")
        q = [a0 * p[k] - an * p[n - k] for k in range(n)]      # the z^n coefficient cancels
        while len(q) > 1 and q[-1] == 0:
            q.pop()
        h = 0
        for x in q:
            h = gcd(h, x)
        if h > 1:
            q = [x // h for x in q]
        stack.append((n, d > 0))
        p = q
        if not any(p):
            raise ValueError("Schur-Cohn: the transform vanished (zeros on the circle)")
    count = 0
    for n, keep in reversed(stack):
        count = count if keep else n - count
    return count


def _horner_gauss(coefs: list[int], ur: int, ui: int, v: int) -> tuple[int, int]:
    """sum_k coefs[k] u^k v^(n - k) for the Gaussian integer u = ur + i ui (n = len(coefs) - 1), exactly."""
    n = len(coefs) - 1
    sr, si = coefs[n], 0
    vp = 1
    for k in range(n - 1, -1, -1):
        vp *= v
        sr, si = sr * ur - si * ui + coefs[k] * vp, sr * ui + si * ur
    return sr, si


def _trig_coeffs(F: list[Fraction], G: list[Fraction], r: Fraction) -> list[Fraction]:
    """C_k (k >= 0) of T_r(theta) = |g|^2 - |f|^2 = C_0 + 2 sum C_k cos(k theta) for real f, g."""
    n = max(len(F), len(G))
    F = F + [Fraction(0)] * (n - len(F))
    G = G + [Fraction(0)] * (n - len(G))
    rp = [Fraction(1)]
    for _ in range(2 * n):
        rp.append(rp[-1] * r)
    out = []
    for k in range(n):
        s = Fraction(0)
        for j in range(n - k):
            d = G[j] * G[j + k] - F[j] * F[j + k]
            if d:
                s += d * rp[2 * j + k]
        out.append(s)
    return out


def circle_positive(F: list[Fraction], G: list[Fraction], r: Fraction, max_depth: int = 48,
                    start: int = 64) -> dict:
    """Certify T_r(theta) = |g(r e^{i theta})|^2 - |f(r e^{i theta})|^2 > 0 for all theta, exactly (module docstring).
    Returns {"ok", "min_sample" (the smallest exact sample value, float), "evals", "reason"}."""
    n = max(len(F), len(G))
    F = F + [Fraction(0)] * (n - len(F))
    G = G + [Fraction(0)] * (n - len(G))
    C = _trig_coeffs(F, G, r)
    L2 = 2 * sum((k * k * abs(ck) for k, ck in enumerate(C)), Fraction(0))
    den, (Fi, Gi) = _common_int(F, G)
    p, q = r.numerator, r.denominator
    deg = n - 1
    vden_cache: dict = {}
    evals = 0

    def T(a: int, b: int, sign: int) -> Fraction:
        # z = r * sign * w, w = (b^2 - a^2 + 2abi) / (b^2 + a^2), t = a / b
        nonlocal evals
        evals += 1
        ur, ui = sign * p * (b * b - a * a), sign * p * 2 * a * b
        v = q * (b * b + a * a)
        gr, gi = _horner_gauss(Gi, ur, ui, v)
        fr, fi = _horner_gauss(Fi, ur, ui, v)
        key = v
        if key not in vden_cache:
            vden_cache[key] = den * den * v ** (2 * deg)
        return Fraction(gr * gr + gi * gi - fr * fr - fi * fi, vden_cache[key])

    worst = None
    for sign in (1, -1):
        b0 = start
        vals = {}
        stack = [(j, j + 1, b0, 0) for j in range(start - 1, -1, -1)]    # t in [a1/b, a2/b]

        def val(a, b):
            g_ = gcd(a, b)
            key = (a // g_, b // g_)
            if key not in vals:
                vals[key] = T(key[0], key[1], sign)
            return vals[key]

        while stack:
            a1, a2, b, depth = stack.pop()
            ta, tb = val(a1, b), val(a2, b)
            for t_ in (ta, tb):
                if worst is None or t_ < worst:
                    worst = t_
            if ta <= 0 or tb <= 0:
                return {"ok": False, "min_sample": float(min(ta, tb)), "evals": evals,
                        "reason": f"T <= 0 at a sample point on |z| = {float(r):.10g}"}
            H = Fraction(2 * (a2 - a1), b)
            if min(ta, tb) > L2 * H * H / 8:
                continue
            if depth >= max_depth:
                return {"ok": False, "min_sample": float(worst), "evals": evals,
                        "reason": f"positivity not resolved at depth {max_depth} on |z| = {float(r):.10g}"}
            stack.append((2 * a1 + 1, 2 * a2, 2 * b, depth + 1))
            stack.append((2 * a1, 2 * a1 + 1, 2 * b, depth + 1))
    return {"ok": True, "min_sample": float(worst), "evals": evals, "reason": ""}


def parse(construction, need_c: bool = True):
    if not isinstance(construction, dict) or "f" not in construction or "g" not in construction:
        raise ValueError('a construction is {"c": c, "f": [coefficients], "g": [coefficients]}')
    F = _trim([_q(x) for x in construction["f"]])
    G = _trim([_q(x) for x in construction["g"]])
    if not F or not G:
        raise ValueError("empty coefficient list")
    c = _q(construction["c"]) if need_c else None
    return c, F, G


def certify(construction, verbose: bool = False) -> Fraction:
    """The certified upper bound c (kappa < c) of {"c", "f", "g"}, exactly; ValueError (with the failing check) if
    the certificate does not hold."""
    c, F, G = parse(construction)
    if not (0 < c < 1):
        raise ValueError("c must lie in (0, 1)")
    nf, ng = bergman2_exact(F), bergman2_exact(G)
    if not nf > ng:
        raise ValueError(f"(i) fails: ||f||^2 = {float(nf):.12g} <= ||g||^2 = {float(ng):.12g}")
    for r in (Fraction(1), c):
        res = circle_positive(F, G, r)
        if verbose:
            print(f"circle r = {float(r):.10g}: {res}")
        if not res["ok"]:
            raise ValueError(f"(ii) fails: {res['reason']}")
    _, (gi,) = _common_int(G)
    n = len(gi) - 1
    p, q = c.numerator, c.denominator
    gc = [gi[k] * p ** k * q ** (n - k) for k in range(n + 1)]
    z1, zc = zeros_in_disc(gi), zeros_in_disc(gc)
    if verbose:
        print(f"zeros of g in |z| < 1: {z1}; in |z| < c: {zc}")
    if z1 != zc:
        raise ValueError(f"(iii) fails: g has {z1 - zc} zero(s) in the annulus c < |z| < 1")
    return c


# ---------------------------------------------------------------------------------------------- float -> exact
def make_certificate(f, g, c=None, bits: int = 48, digits: int = 10) -> dict:
    """An exact candidate certificate from a float pair: f scaled to ||f||^2 = (1 + ETA/2) ||g||^2, both rounded to
    multiples of 2^-bits (after normalising g to max |b_k| = 1), and c = the float score c* of the rounded pair
    rounded UP to `digits` decimals (or the given c). Check it with certify()."""
    f = np.asarray(f, dtype=float)
    g = np.asarray(g, dtype=float)
    g = g / np.abs(g).max()
    f = f * math.sqrt((1 + ETA / 2) * bergman2(g) / bergman2(f))
    scale = 1 << bits
    fi = [int(round(x * scale)) for x in f]
    gi = [int(round(x * scale)) for x in g]
    F = [Fraction(x, scale) for x in fi]
    G = [Fraction(x, scale) for x in gi]
    if c is None:
        cs = pair_score([float(x) for x in F], [float(x) for x in G], eta=0.75 * ETA, fine=True)   # |g|^2 >= (1 + ETA/4) |f|^2
        if not math.isfinite(cs):
            raise ValueError("the rounded pair has no finite score")
        unit = 10 ** digits
        c = Fraction(math.ceil(cs * unit) + 1, unit)
    c = _q(c)
    return {"c": f"{c.numerator}/{c.denominator}", "f": [str(x) for x in F], "g": [str(x) for x in G]}


def rotational(p, q, N: int, s: int = 1) -> tuple[list[float], list[float]]:
    """The dense coefficients of f = p(z^N), g = z^s q(z^N)."""
    n = max(N * (len(p) - 1), s + N * (len(q) - 1)) + 1
    f = [0.0] * n
    g = [0.0] * n
    for j, x in enumerate(p):
        f[N * j] = float(x)
    for j, x in enumerate(q):
        g[s + N * j] = float(x)
    return f, g


# ---------------------------------------------------------------------------------------------- the problem
class Korenblum68a(Problem):
    key = "68a"
    title = "Korenblum's constant, upper bound (Tao's optimization-constants 68a)"
    direction = "min"
    prior_best = WANG_2008
    best_known = WANG_2008
    source = ("teorth/optimizationproblems constants/68a.md: kappa < 0.6778994 (C. Wang, Integral Equations Operator "
              "Theory 61 (2008) 423-432), the only non-trivial upper bound")

    def describe(self) -> str:
        return """Korenblum's constant kappa: the largest c such that for all f, g analytic in the unit disc, \
|f(z)| <= |g(z)| on the annulus c < |z| < 1 implies ||f|| <= ||g||, where ||f||^2 = (1/pi) int_D |f|^2 dA \
(= sum a_k^2 / (k + 1) for f = sum a_k z^k). A pair of polynomials with |f| <= |g| on c <= |z| <= 1 (g without zeros \
there) and ||f|| > ||g|| proves kappa < c. Construction: {"f": [a_0, ..., a_n], "g": [b_0, ..., b_m]} (real \
coefficients). Score (smaller is better): the smallest c for which the pair, with f rescaled so that \
||f||^2 = (1 + 1e-8) ||g||^2, satisfies |f| <= |g| on every circle c <= |z| <= 1 (inf if |z| = 1 already fails; the \
scale of f and of g does not matter). f = 1, g = z scores 1/sqrt(2) = 0.70711."""

    def baseline(self):
        return {"f": [1.0], "g": [0.0, 1.0]}

    def evaluate(self, construction) -> Score:
        try:
            _, F, G = parse(construction, need_c=False)
        except (ValueError, ZeroDivisionError, TypeError) as e:
            return Score.invalid(str(e))
        if max(len(F), len(G)) > 4096:
            return Score.invalid("degree above 4095")
        f = [float(x) for x in F]
        g = [float(x) for x in G]
        if not all(math.isfinite(x) for x in f + g):
            return Score.invalid("non-finite coefficients")
        v = pair_score(f, g)
        if not math.isfinite(v):
            return Score.invalid("|f| <= |g| fails on the unit circle at every scale with ||f|| > ||g||")
        return Score(True, v, "", {"deg_f": len(F) - 1, "deg_g": len(G) - 1})


__all__ = ["Korenblum68a", "certify", "make_certificate", "pair_score", "smooth_score", "bergman2", "zeros_in_disc",
           "circle_positive", "rotational", "FLOAT_SRC", "ETA", "WANG_2008"]
