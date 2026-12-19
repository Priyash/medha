# ruff: noqa: F821  -- the fixed part of a composed program: family/priority/init_params/... are supplied by the editable block at compose time
"""The FIXED engine of a structured-family problem (medha/discovery/structured.py): fits a model-written parametrised
family of step functions with a strong classical optimiser and returns the best heights it reached.

This text is never imported by the loop. structured.StructuredFamily composes the program a run evaluates as

    <the problem's objective part>       DOMAIN, N_DEFAULT, EVALS_DEFAULT, project(h), objective(h), smooth(h, beta),
                                         finalize(h): the score, its smoothed surrogate with an analytic gradient in the
                                         heights, and the map to the problem's exact construction format
    <this engine>                        helpers the family may call, the optimiser, search()
    (start marker of the editable block)
    <the family>                         family(params, n) -> heights, init_params(rng) -> list [, describe() -> str]
    (end marker)

so it must run alone inside medha.core.runner (numpy, math and time only). The optimiser, per run:
- STARTS starts, each from init_params(rng) (an exact repeat of an earlier start is jittered);
- each start: L-BFGS (Armijo backtracking) on smooth(project(family(params, n)), beta / scale) with the sharpness beta
  raised through BETAS (continuation); the gradient in the parameters is the analytic gradient in the heights times
  the Jacobian of params -> project(family(params, n)), by forward differences (K + 1 family calls for K parameters);
- then the best start is polished: L-BFGS at the two sharpest stages, then Nelder-Mead on the EXACT score when K <= 12;
- the budget is a number of family calls (deterministic for a seed: it does not depend on the machine's load); the time
  budget is only a safety cap (stats["time_capped"] says it cut the run short);
- every base point's exact score is kept: the run returns the best heights it ever evaluated (finalize()d).
If family reads more parameters than init_params returned (IndexError, or `a, b, c = params` with more names), the
missing ones are added, starting at 0; if it unpacks fewer, only the first ones are kept.
"""

import math
import time

import numpy as np

MAX_PARAMS = 64
STARTS = 4
POLISH_SHARE = 0.25
BETAS = (1e2, 1e3, 1e4, 1e5, 1e6)       # sharpness relative to the start's score (the scores are O(1))
NM_MAX_PARAMS = 12
FD_REL = 1e-7
BASES = {}                                # cached cos/sin bases: (kind, K, u) -> matrix
TIME_SHARE = 0.9


# ---------------------------------------------------------------------------------------------- helpers for families
def grid(n):
    """The midpoints of n equal intervals of DOMAIN."""
    lo, hi = DOMAIN
    return lo + (hi - lo) * (np.arange(n) + 0.5) / n


def unit(n):
    """The midpoints of n equal intervals of [0, 1] (u = 0 and u = 1 are the ends of the domain)."""
    return (np.arange(n) + 0.5) / n


def pw_linear(u, values):
    """The piecewise-linear function through values[j] at K equally spaced knots on [0, 1], at the points u."""
    v = np.asarray(values, dtype=float).ravel()
    if v.size == 1:
        return np.full(np.shape(u), float(v[0]))
    return np.interp(u, np.linspace(0.0, 1.0, v.size), v)


def basis(kind, u, k):
    """The matrix of cos(j pi u), j = 0..k-1 ("cos"), or sin(j pi u), j = 1..k ("sin"), cached (families call it with
    the same u every time)."""
    u = np.asarray(u, dtype=float)
    key = (kind, k, u.shape, u.tobytes())
    m = BASES.get(key)
    if m is None:
        if len(BASES) > 64:
            BASES.clear()
        j = np.arange(k) if kind == "cos" else np.arange(1, k + 1)
        m = BASES[key] = (np.cos if kind == "cos" else np.sin)(np.pi * np.multiply.outer(u, j))
    return m


def cos_series(u, coeffs):
    """sum_k coeffs[k] * cos(k pi u), k = 0, 1, ... (symmetric about u = 1/2 for even k only)."""
    c = np.asarray(coeffs, dtype=float).ravel()
    return basis("cos", u, c.size) @ c


def sin_series(u, coeffs):
    """sum_k coeffs[k] * sin((k + 1) pi u), k = 0, 1, ..."""
    c = np.asarray(coeffs, dtype=float).ravel()
    return basis("sin", u, c.size) @ c


def bump(u, center, width):
    """A Gaussian bump exp(-((u - center) / width)^2)."""
    return np.exp(-((u - center) / (abs(width) + 1e-9)) ** 2)


def edge(u, alpha):
    """(4 u (1 - u))^alpha: 1 in the middle, a spike at both ends for alpha < 0, a soft zero for alpha > 0."""
    return (4.0 * u * (1.0 - u)) ** alpha


def sigmoid(z):
    return 0.5 * (1.0 + np.tanh(0.5 * np.asarray(z, dtype=float)))


def softplus(z):
    return np.logaddexp(0.0, z)


# ---------------------------------------------------------------------------------------------- the optimiser
class FamilyError(Exception):
    def __init__(self, msg, kind=""):
        super().__init__(msg)
        self.kind = kind


class StopRun(Exception):
    pass


class Fit:
    """The shared run state: the family-call budget, the safety clock, the best exact score seen."""

    def __init__(self, n, evals, t_end):
        self.n, self.evals, self.t_end = n, evals, t_end
        self.calls, self.capped = 0, False
        self.best_v, self.best_theta, self.best_h = math.inf, None, None
        self.steps = self.nm_evals = self.failures = 0
        self.scale, self.cur_v = 1.0, math.inf

    def heights(self, theta, strict=False):
        """project(family(theta, n)), or None at a point where the family fails (strict: raise instead)."""
        if self.calls >= self.evals:
            raise StopRun()
        if time.time() > self.t_end:
            self.capped = True
            raise StopRun()
        self.calls += 1
        try:
            with np.errstate(all="ignore"):
                raw = family(theta.copy(), self.n)
                h = np.asarray(raw, dtype=float)
        except Exception as e:                     # the family's own failure: fatal at a start, a bad point elsewhere
            if strict:
                raise FamilyError(f"family(params, n) raised {type(e).__name__}: {str(e)[:160]}",
                                  type(e).__name__) from None
            self.failures += 1
            return None
        if h.shape != (self.n,):
            raise FamilyError(f"family(params, n) must return n = {self.n} heights, got shape {h.shape}", "shape")
        if not np.all(np.isfinite(h)):
            if strict:
                raise FamilyError("family(params, n) returned non-finite heights at the starting parameters", "finite")
            self.failures += 1
            return None
        with np.errstate(all="ignore"):
            h = project(h)
        return h if np.all(np.isfinite(h)) else None

    def offer(self, v, theta, h):
        self.cur_v = min(self.cur_v, v)            # the current start's best
        if v < self.best_v:
            self.best_v, self.best_theta, self.best_h = v, theta.copy(), h.copy()

    def value(self, theta, beta):
        """The smoothed score at theta (inf where the family fails); its exact score is offered."""
        h = self.heights(theta)
        if h is None:
            return math.inf
        with np.errstate(all="ignore"):
            f, _ = smooth(h, beta / self.scale)
            v = objective(h)
        if math.isfinite(v):
            self.offer(v, theta, h)
        return f if math.isfinite(f) else math.inf

    def value_grad(self, theta, beta):
        h = self.heights(theta)
        if h is None:
            return math.inf, None
        with np.errstate(all="ignore"):
            f, gh = smooth(h, beta / self.scale)
            v = objective(h)
        if math.isfinite(v):
            self.offer(v, theta, h)
        if not math.isfinite(f):
            return math.inf, None
        g = np.zeros(len(theta))
        for i in range(len(theta)):                # forward differences: K + 1 family calls a gradient
            e = FD_REL * max(1.0, abs(theta[i]))
            tp = theta.copy()
            tp[i] += e
            hp = self.heights(tp)
            if hp is None:
                tp[i] -= 2 * e
                hp, e = self.heights(tp), -e
            if hp is not None:
                g[i] = gh @ (hp - h) / e
        return f, g


def lbfgs(fit, theta, beta, until, memory=10):
    """Minimise the smoothed score from theta until fit.calls reaches `until` or progress stops."""
    f, g = fit.value_grad(theta, beta)
    if g is None or not np.all(np.isfinite(g)):
        return theta
    S, Y, flat, resets = [], [], 0, 0
    while fit.calls < until:
        q = g.copy()
        hist = []
        for s_, y_ in reversed(list(zip(S, Y))):
            rho = 1.0 / (y_ @ s_)
            al = rho * (s_ @ q)
            hist.append((al, rho, s_, y_))
            q -= al * y_
        gn = math.sqrt(g @ g)
        if gn == 0:
            break
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        else:
            q *= min(1.0, 0.05 * max(1.0, math.sqrt(theta @ theta)) / gn)
        for al, rho, s_, y_ in reversed(hist):
            q += s_ * (al - rho * (y_ @ q))
        d = -q
        gd = g @ d
        if not gd < 0:
            S, Y = [], []
            d = -g * min(1.0, 0.05 * max(1.0, math.sqrt(theta @ theta)) / gn)
            gd = g @ d
        t, ok = 1.0, False
        for _ in range(25):
            xn = theta + t * d
            fn = fit.value(xn, beta)
            if fn <= f + 1e-4 * t * gd:
                ok = True
                break
            t *= 0.5
        if not ok:
            if S and resets < 2:
                S, Y, resets = [], [], resets + 1
                continue
            break
        fn2, gn_ = fit.value_grad(xn, beta)
        if gn_ is None or not np.all(np.isfinite(gn_)):
            break
        fit.steps += 1
        s_, y_ = xn - theta, gn_ - g
        if s_ @ y_ > 1e-12 * math.sqrt((s_ @ s_) * (y_ @ y_)):
            S.append(s_)
            Y.append(y_)
            if len(S) > memory:
                S.pop(0)
                Y.pop(0)
        flat = flat + 1 if f - fn2 <= 1e-13 * max(1.0, abs(f)) else 0
        theta, f, g = xn, fn2, gn_
        if flat >= 3:
            break
    return theta


def nelder_mead(fit, theta, until):
    """Nelder-Mead on the EXACT score (the max itself, not its smoothing), from theta."""
    def val(x):
        h = fit.heights(x)
        fit.nm_evals += 1
        if h is None:
            return math.inf
        with np.errstate(all="ignore"):
            v = objective(h)
        if not math.isfinite(v):
            return math.inf
        fit.offer(v, x, h)
        return v

    k = len(theta)
    pts = [theta.copy()]
    for i in range(k):
        x = theta.copy()
        x[i] += 0.02 * max(1.0, abs(x[i]))
        pts.append(x)
    vals = [val(x) for x in pts]
    while fit.calls < until:
        order = np.argsort(vals)
        pts, vals = [pts[i] for i in order], [vals[i] for i in order]
        if vals[-1] - vals[0] <= 1e-15 * max(1.0, abs(vals[0])):
            break
        c = np.mean(pts[:-1], axis=0)
        xr = c + (c - pts[-1])
        vr = val(xr)
        if vr < vals[0]:
            xe = c + 2 * (c - pts[-1])
            ve = val(xe)
            pts[-1], vals[-1] = (xe, ve) if ve < vr else (xr, vr)
        elif vr < vals[-2]:
            pts[-1], vals[-1] = xr, vr
        else:
            xc = c + 0.5 * (pts[-1] - c) if vr >= vals[-1] else c + 0.5 * (xr - c)
            vc = val(xc)
            if vc < min(vr, vals[-1]):
                pts[-1], vals[-1] = xc, vc
            else:
                for i in range(1, len(pts)):
                    pts[i] = pts[0] + 0.5 * (pts[i] - pts[0])
                    vals[i] = val(pts[i])
    return pts[int(np.argmin(vals))]


def start_params(fit, rng, k, earlier):
    try:
        raw = init_params(rng)
    except Exception as e:
        raise FamilyError(f"init_params(rng) raised {type(e).__name__}: {str(e)[:160]}") from None
    theta = np.asarray(raw, dtype=float).ravel()
    if theta.size == 0 or not np.all(np.isfinite(theta)):
        raise FamilyError("init_params(rng) must return a non-empty list of finite numbers")
    if theta.size > MAX_PARAMS:
        raise FamilyError(f"init_params(rng) returned {theta.size} parameters; at most {MAX_PARAMS} are allowed")
    if k:                                          # later starts: the parameter count of the first start
        theta = np.concatenate([theta, np.zeros(max(0, k - theta.size))])[:k]
    if any(np.array_equal(theta, e) for e in earlier):
        theta = theta + 0.1 * (np.abs(theta) + 0.1) * rng.standard_normal(theta.size)
    return theta


def unpacked(msg):
    """The count a failed unpacking of params expected ("not enough / too many values to unpack (expected 7...")."""
    i = msg.find("values to unpack (expected ")
    if i < 0:
        return 0
    digits = msg[i + len("values to unpack (expected "):].split(",")[0].split(")")[0]
    return int(digits) if digits.isdigit() else 0


def first_heights(fit, theta):
    """The first start's heights. A family that reads more params than init_params gives (IndexError, or unpacking
    more names) gets the missing ones, at 0; one that unpacks fewer gets the first ones only."""
    while True:
        try:
            return theta, fit.heights(theta, strict=True)
        except FamilyError as e:
            want = unpacked(str(e)) if e.kind == "ValueError" else 0
            if 0 < want <= MAX_PARAMS and want != theta.size:
                theta = np.concatenate([theta, np.zeros(max(0, want - theta.size))])[:want]
            elif e.kind == "IndexError" and theta.size < MAX_PARAMS:
                theta = np.concatenate([theta, [0.0]])
            else:
                raise


def search(best, budget_s, seed):
    t0 = time.time()
    opts = best if isinstance(best, dict) else {}
    n = int(opts.get("n", N_DEFAULT))
    evals = int(opts.get("evals", EVALS_DEFAULT))
    starts = max(1, int(opts.get("starts", STARTS)))
    fit = Fit(n, evals, t0 + TIME_SHARE * budget_s)
    rng = np.random.default_rng(seed)
    per_start = (1 - POLISH_SHARE) * evals / starts
    inits, ends, k, extended = [], [], 0, 0
    for s in range(starts):
        fit.cur_v = math.inf
        try:
            theta = start_params(fit, rng, k, inits)
            if s == 0:
                n0 = theta.size
                theta, h = first_heights(fit, theta)
                k, extended = theta.size, theta.size - n0
                with np.errstate(all="ignore"):
                    v = objective(h)
                fit.scale = v if math.isfinite(v) and v > 0 else 1.0
                if math.isfinite(v):
                    fit.offer(v, theta, h)
            inits.append(theta.copy())
            start_until = fit.calls + per_start
            for i, beta in enumerate(BETAS):
                until = fit.calls + (start_until - fit.calls) / (len(BETAS) - i)
                theta = lbfgs(fit, theta, beta, until)
        except StopRun:
            ends.append(fit.cur_v)
            break
        ends.append(fit.cur_v)
    if fit.best_h is None:
        raise FamilyError("the family never produced finite heights with a finite score")
    best_start = int(np.argmin(ends)) if ends else 0
    polished = False
    try:
        theta = fit.best_theta.copy()
        left = fit.evals - fit.calls
        for beta in BETAS[-2:]:
            theta = lbfgs(fit, theta, beta, fit.calls + left / 4)
        theta = fit.best_theta.copy()
        if theta.size <= NM_MAX_PARAMS:
            nelder_mead(fit, theta, fit.evals)
        else:
            lbfgs(fit, theta, BETAS[-1], fit.evals)
        polished = True
    except StopRun:
        pass
    desc = ""
    try:
        if "describe" in globals():
            desc = str(describe())[:200]
    except Exception:
        desc = ""
    stats = {"evals": fit.calls, "eval_budget": evals, "n": n, "n_params": int(fit.best_theta.size),
             "params_added": int(extended), "starts": len(ends), "best_start": best_start,
             "start_values": [float(v) if math.isfinite(v) else None for v in ends],
             "lbfgs_steps": fit.steps, "nm_evals": fit.nm_evals, "family_failures": fit.failures,
             "polished": polished, "time_capped": fit.capped, "seconds": round(time.time() - t0, 3),
             "value": float(fit.best_v)}
    return {"construction": finalize(fit.best_h), "params": [float(x) for x in fit.best_theta], "stats": stats,
            "describe": desc}
