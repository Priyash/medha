"""Problem 6.4 (b) (and (a)) at high resolution (n = 10^4 .. 10^6+): lbfgs_6_4.py's method, engineered for large n.

    python scripts/eval/hires_64b.py --init data/constructions/6.4b_medha_search_R_s21_n1200.json --mult 2 \
        --bmin 300 --seconds 600 --cycles 1000 --out results/hires64b/n2400.json
    python scripts/eval/hires_64b.py --init results/hires64b/n2400.json --mult 40 --bmin 1e8 --bmax 1e10 --nb 5 \
        --iters 3000 --polish-bmax 0 --seconds 36000 --checkpoint-min 10 --out results/hires64b/n96000.json
    python scripts/eval/certify_64b_fast.py results/hires64b/n96000.json        # the exact certificate

Warm starts on a finer grid (--mult/--resample of a converged construction) should start SHARP (--bmin 1e7..1e8, and
--cbeta near --bmax for cycles): the low-beta stages pull a converged point away from the sharp optimum (measured at
n = 96000 from our n = 2400 optimum, 1.4519049388: --bmin 1e5 climbs to 1.45192 and needs ~60 s of stages just to come
back, and 3 kick cycles from cbeta 1e6 in 3 min found nothing; --bmin 1e8 --bmax 1e10 --nb 5 --iters 3000 reached
1.4519049305 in 142 s).

The objective and the method are lbfgs_6_4.py's: minimise R_b = 2n max_k c_k / S^2 (c = a (*) a, S = sum a, any sign)
through the log-sum-exp soft maximum f = m + log(sum_k exp(beta (r_k - m))) / beta of r = 2n c / S^2 (variant a: of
(r, -r)), L-BFGS (memory 30, Armijo backtracking, at most --iters steps per stage) with beta rising geometrically from
--bmin to --bmax over --nb stages; then restart cycles: an additive Gaussian kick of --kick x RMS height, rerun from
beta >= --cbeta, keep improvements. --mult K repeats every height K times (the same step function, so the same R);
--resample N takes cell averages of the step function on N equal cells (applied after --mult).

What is different (speed and robustness only):
- Real FFTs at a fast length >= 2n - 1 (not the next power of two above 2n): numpy.fft into preallocated buffers at
  the 5-smooth length (default; numpy 2's pocketfft is the faster one here), or --fft scipy at scipy.fft.next_fast_len
  with --workers threads. 4 real FFTs per evaluation instead of 5: the gradient's correlation sum_k w_k a_{k-j} is
  irfft(rfft(w) conj(rfft(a))), reusing rfft(a) from the convolution (no wrap-around since the length is >= 2n - 1).
- L-BFGS history in preallocated (mem, n) ring buffers, the two-loop recursion on BLAS ddot/daxpy in place, cached
  rho = 1/(s.y); the same recursion, scaling, reset and curvature rules as lbfgs_6_4.lbfgs.
- The best construction is tracked over every iterate (lbfgs_6_4 keeps, per kick cycle, only the last stage's best):
  any iterate with a smaller true max is a better construction, so this can only help. --checkpoint-min M writes it to
  --out atomically (tmp file + rename) every M minutes, so a long run can be stopped at any time; --log-sec S prints a
  progress line (stage or cycle, R, best, elapsed) at least every S seconds, and on every improvement found by a cycle.

Sharpness: lbfgs_6_4's schedule (bmax 1e8) for the search, plus a final POLISH up to --polish-bmax 1e10. For any a,
    max_k r_k <= f_beta(a) <= max_k r_k + log(2n - 1) / beta,
so the minimiser of f_beta has a true max within log(2n - 1)/beta of the minimax value (1.5e-7 at beta = 1e8,
n = 10^6; 7.8e-8 at n = 2400), and the soft max cannot see differences below ~1/beta: at our n = 2400 optimum (from
beta = 1e8) 929 of the 4799 lags are within 1e-8 of the max and 2310 within 1e-7, a band 1/beta thick. To resolve the
~1e-9 differences between good constructions we need beta ~ log(2n)/1e-9 ~ 1e10. Measured (n = 2400, 120 s from the
same start, 21 Dec 2026 on the Mac, results/hires64b/cont_b*.log): kick cycles with bmax = 1e8 / 1e9 / 1e10 / 1e11 gained
1.46e-6 / 1.30e-6 / 1.18e-6 / 1.05e-6: per second of search the sharper schedules lose (more stages per cycle, worse
conditioning), and the cycle gains (~2e-8 each) are far above 1/beta. But a polish of the final best, beta = 1e8 ->
1e11 with 2000 steps per stage (4 s), gained a further 1.9e-8 (7e-9, 2e-9, 7e-10, 2e-10, 1e-10, 0 per half-decade:
saturated by 1e10, as the 1/beta argument predicts). Hence the defaults: search at bmax = 1e8 (nb = 16), then polish
with --polish-nb stages geometric from bmax to --polish-bmax = 1e10 (--polish-iters 2000 each), in the last
--polish-frac = 10% of --seconds (or whatever is left when the cycles end early). At large n the needed beta grows only
like log(2n). Much higher beta is pointless and eventually unsafe in float64: the FFT error on c is ~1e-15 of max c
(measured against the exact integer c at n = 10^4, 10^5, 10^6: 1.0e-15, 1.1e-15, 1.4e-15), and beta times the error in
r must stay << 1 for the weights to mean anything (1e10: ~1.5e-5; 1e13: ~1e-2). The same FFT noise is why two FFT
implementations' gradients agree only to ~beta * 1e-15 relative near an optimum (3.5e-6 at beta = 1e8): neither is
"right"; f and the max agree to 1e-14.

Output: {"heights": [...], "n", "R_b_float", "R_a_float", "settings": {...}, ...}; heights scaled to max |a| = 1 and the
floats re-scored after scaling (by signed_autocorrelation.ratios). Certify with scripts/eval/certify_64b_fast.py.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
try:                                   # BLAS daxpy (y += a x in place) when scipy is installed (the path every result used)
    from scipy.linalg import blas
except ImportError:                    # numpy fallback, so the module (and its tests) import without scipy; it can differ
    class blas:                        # from BLAS in the last bit (no fused multiply-add)
        @staticmethod
        def daxpy(x, y, a=1.0):
            y += a * x
            return y

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.problems.signed_autocorrelation import ratios  # noqa: E402
from medha.discovery.problems.signed_refine import resample  # noqa: E402


def load_heights(path: str) -> np.ndarray:
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence", d.get("construction")))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        d = d[0]["list"]
    return np.asarray(d, dtype=np.float64)


def fast_len_235(m: int) -> int:
    """The smallest 5-smooth integer (2^a 3^b 5^c) >= m: numpy's pocketfft is fastest on these."""
    best = 1 << max(0, (m - 1).bit_length())
    p5 = 1
    while p5 < 2 * m:
        p35 = p5
        while p35 < 2 * m:
            v = p35
            while v < m:
                v *= 2
            best = min(best, v)
            p35 *= 3
        p5 *= 5
    return best


class Objective:
    """The soft max of r = 2n (a (*) a) / S^2 (or of (r, -r)), its gradient, and the true max; work arrays reused.

    fft="numpy" (default): numpy.fft (pocketfft C++, with out= buffers) at the 5-smooth length >= 2n - 1;
    fft="scipy": scipy.fft at scipy.fft.next_fast_len(2n - 1), with `workers` threads (pocketfft parallelises only
    batched transforms, so workers > 1 does not speed up these single 1-D transforms; measured 21 Dec 2026 on the Mac:
    numpy 12 ms vs scipy 15 ms per real FFT of length 2e6)."""

    def __init__(self, n: int, absolute: bool = False, workers: int = 1, fft: str = "numpy"):
        self.n, self.m = n, 2 * n - 1
        self.absolute, self.workers, self.backend = absolute, workers, fft
        self.sfft = None
        if fft != "numpy":                               # scipy only for --fft scipy (numpy is the default)
            import scipy.fft as sfft
            self.sfft = sfft
        self.L = fast_len_235(self.m) if fft == "numpy" else self.sfft.next_fast_len(self.m, real=True)
        L = self.L
        self.xa = np.zeros(L)                          # a, zero-padded (the tail stays zero)
        self.wp = np.zeros(L)                          # w, zero-padded (the tail stays zero)
        self.F = np.empty(L // 2 + 1, dtype=complex)
        self.G = np.empty(L // 2 + 1, dtype=complex)
        self.cb = np.empty(L)
        self.gb = np.empty(L)
        self.r = np.empty(self.m)
        self.e2 = np.empty(self.m) if absolute else None
        self.evals = 0

    def _rfft(self, x, out):
        if self.backend == "numpy":
            return np.fft.rfft(x, out=out)
        out[:] = self.sfft.rfft(x, workers=self.workers)
        return out

    def _irfft(self, X, out):
        if self.backend == "numpy":
            return np.fft.irfft(X, self.L, out=out)
        out[:] = self.sfft.irfft(X, self.L, workers=self.workers)
        return out

    def conv(self, a):
        """a (*) a in float (a view into a work array: copy it to keep it)."""
        self.xa[: self.n] = a
        F = self._rfft(self.xa, self.F)
        np.multiply(F, F, out=self.G)
        return self._irfft(self.G, self.cb)[: self.m]

    def rmax(self, a) -> float:
        """The true max of r (variant b) or of |r| (variant a), in float."""
        c = self.conv(a)
        top = max(c.max(), -c.min()) if self.absolute else c.max()
        return float(2 * self.n * top / a.sum() ** 2)

    def fg(self, a, beta):
        self.evals += 1
        n = self.n
        S = a.sum()
        c = self.conv(a)                               # self.F holds rfft(a)
        sc = 2 * n / S ** 2
        r = np.multiply(c, sc, out=self.r)
        e = self.wp[: self.m]
        if self.absolute:
            mx = max(r.max(), -r.min())
            np.subtract(r, mx, out=e)
            e *= beta
            np.exp(e, out=e)
            e2 = self.e2
            np.add(r, mx, out=e2)
            e2 *= -beta
            np.exp(e2, out=e2)
            Z = e.sum() + e2.sum()
            e -= e2
        else:
            mx = r.max()
            np.subtract(r, mx, out=e)
            e *= beta
            np.exp(e, out=e)
            Z = e.sum()
        f = mx + math.log(Z) / beta
        e /= Z                                         # the weights w (in place, in the zero-padded buffer)
        G = self._rfft(self.wp, self.G)
        np.conjugate(self.F, out=self.F)
        G *= self.F
        corr = self._irfft(G, self.gb)[:n]             # sum_k w_k a_{k-j}: no wrap-around since L >= 2n - 1
        ga = corr * (2 * sc)
        ga -= 2 * sc * (e @ c) / S
        return f, ga, float(mx)


class Runner:
    """lbfgs_6_4's continuation + kick cycles, with global best tracking, checkpoints and progress lines."""

    def __init__(self, n, absolute, workers=1, mem=30, out=None, checkpoint_min=0.0, log_sec=60.0, settings=None,
                 log=print, deadline=math.inf, fft="numpy"):
        self.obj = Objective(n, absolute, workers, fft)
        self.n, self.mem, self.absolute = n, mem, absolute
        self.Sb = np.empty((mem + 1, n))                 # untouched pages cost no memory until used
        self.Yb = np.empty((mem + 1, n))
        self.rho = np.empty(mem + 1)
        self.out, self.settings, self.log = out, settings or {}, log
        self.ckpt_s = checkpoint_min * 60.0
        self.log_s = log_sec
        self.deadline = deadline
        self.t0 = time.time()
        self.last_ckpt = self.last_log = self.t0
        self.best_r, self.best_x = math.inf, None
        self.where = "start"
        self.cycles_done = 0
        self.steps = 0

    # -- bookkeeping --
    def consider(self, x, r):
        if r < self.best_r:
            self.best_r = r
            if self.best_x is None:
                self.best_x = x.copy()
            else:
                np.copyto(self.best_x, x)

    def elapsed(self):
        return time.time() - self.t0

    def tick(self):
        now = time.time()
        if self.ckpt_s > 0 and self.out and now - self.last_ckpt >= self.ckpt_s:
            self.write(checkpoint=True)
            self.last_ckpt = time.time()
        if self.log_s > 0 and now - self.last_log >= self.log_s:
            self.log(f"  [{self.where}] best R={self.best_r:.10f} steps={self.steps} evals={self.obj.evals} "
                     f"t={self.elapsed():.0f}s")
            self.last_log = now

    def result(self):
        a = self.best_x / np.abs(self.best_x).max()
        ra, rb = ratios(a)
        return a, ra, rb

    def write(self, checkpoint=False, path=None):
        a, ra, rb = self.result()
        d = {"problem": "6.4" + ("a" if self.absolute else "b"), "n": int(len(a)), "R_b_float": rb, "R_a_float": ra,
             "checkpoint": checkpoint, "elapsed_s": round(self.elapsed(), 1), "cycles_done": self.cycles_done,
             "lbfgs_steps": self.steps, "settings": self.settings, "heights": a.tolist()}
        path = Path(path or self.out)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(d))
        os.replace(tmp, path)
        if checkpoint:
            self.log(f"  checkpoint -> {path} (R_b={rb:.10f}, R_a={ra:.10f}, t={self.elapsed():.0f}s)")
        return d

    # -- L-BFGS (lbfgs_6_4.lbfgs, same rules) --
    def lbfgs(self, x, beta, iters):
        fg = self.obj.fg
        Sb, Yb, rho = self.Sb, self.Yb, self.rho
        f, g, rm = fg(x, beta)
        self.consider(x, rm)
        order = []                                       # slots, oldest -> newest
        best_r = rm                                      # this stage's best true max (the best x is global)
        al = np.empty(self.mem + 1)
        for _ in range(iters):
            if time.time() > self.deadline:
                break
            self.tick()
            p = g.copy()
            for i in reversed(order):
                al[i] = rho[i] * (Sb[i] @ p)
                blas.daxpy(Yb[i], p, a=-al[i])
            if order:
                j = order[-1]
                p *= (Sb[j] @ Yb[j]) / (Yb[j] @ Yb[j])
            else:
                p *= 1e-3 / max(1e-30, np.abs(g).max())
            for i in order:
                blas.daxpy(Sb[i], p, a=al[i] - rho[i] * (Yb[i] @ p))
            d = p
            d *= -1.0
            gd = g @ d
            if gd >= 0:
                order = []
                d = -g * (1e-3 / max(1e-30, np.abs(g).max()))
                gd = g @ d
            t = 1.0
            for _ in range(30):
                xn = x + t * d
                fn, gn, rn = fg(xn, beta)
                if fn <= f + 1e-4 * t * gd:
                    break
                t *= 0.5
            else:
                if not order:
                    break
                order = []
                continue
            self.steps += 1
            slot = next(k for k in range(self.mem + 1) if k not in order)     # mem + 1 rows: always one free
            s_, y_ = Sb[slot], Yb[slot]
            np.subtract(xn, x, out=s_)
            np.subtract(gn, g, out=y_)
            sy = s_ @ y_
            if sy > 1e-12 * math.sqrt((s_ @ s_) * (y_ @ y_)):
                rho[slot] = 1.0 / sy
                order.append(slot)
                if len(order) > self.mem:
                    order.pop(0)
            x, f, g = xn, fn, gn
            if rn < best_r:
                best_r = rn
                self.consider(x, rn)
        return x, best_r

    def polish(self, betas, iters):
        """Sharpen the best construction (no kick): L-BFGS at each beta in turn, from the global best."""
        r_in = self.best_r
        x = self.best_x / self.best_x.sum() * self.n
        for beta in betas:
            if time.time() > self.deadline:
                break
            self.where = f"polish beta={beta:.3g}"
            x, br = self.lbfgs(x, beta, iters)
            self.log(f"  polish beta={beta:10.4g} R_stage={br:.10f} best={self.best_r:.10f} t={self.elapsed():.0f}s")
        self.log(f" polish: {r_in:.10f} -> {self.best_r:.10f} (-{r_in - self.best_r:.2e})")

    # -- lbfgs_6_4.run --
    def run(self, a0, betas, iters, seed, cycles, kick, cbeta):
        rng = np.random.default_rng(seed)
        a = np.asarray(a0, float)
        a = a / a.sum() * len(a)
        n = len(a)
        r0 = self.obj.rmax(a)
        self.consider(a, r0)
        self.log(f"start n={n} R={r0:.10f} (FFT length {self.obj.L})")
        x = a.copy()
        for beta in betas:
            self.where = f"beta={beta:.3g}"
            x, br = self.lbfgs(x, beta, iters)
            self.log(f"  beta={beta:10.4g} R_stage={br:.10f} best={self.best_r:.10f} steps={self.steps} "
                     f"t={self.elapsed():.0f}s")
            if time.time() > self.deadline:
                return
        last = self.best_r
        for cyc in range(cycles):
            if time.time() > self.deadline:
                break
            self.where = f"cycle {cyc}"
            a = self.best_x / self.best_x.sum() * n
            x = a + kick * math.sqrt(a @ a / n) * rng.standard_normal(n)
            for beta in betas[betas >= cbeta]:
                x, _ = self.lbfgs(x, beta, iters)
            if time.time() <= self.deadline:
                self.cycles_done = cyc + 1
            if self.best_r < last:
                self.log(f" cycle {cyc} R={self.best_r:.10f} (-{last - self.best_r:.2e}) t={self.elapsed():.0f}s")
                last = self.best_r
                self.last_log = time.time()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--variant", choices=("a", "b"), default="b")
    ap.add_argument("--init", default=None, help="a JSON list of heights or {'heights': [...]} (data/constructions)")
    ap.add_argument("--n", type=int, default=400, help="steps of the random start (no --init)")
    ap.add_argument("--mult", type=int, default=1, help="repeat every height of the start this many times")
    ap.add_argument("--resample", type=int, default=0, help="cell averages to this many steps (after --mult)")
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--bmin", type=float, default=30)
    ap.add_argument("--bmax", type=float, default=1e8)
    ap.add_argument("--nb", type=int, default=16)
    ap.add_argument("--cycles", type=int, default=0)
    ap.add_argument("--kick", type=float, default=0.01)
    ap.add_argument("--cbeta", type=float, default=3e3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--polish-bmax", type=float, default=1e10, help="final polish up to this beta (<= bmax: none)")
    ap.add_argument("--polish-nb", type=int, default=4, help="polish stages after bmax")
    ap.add_argument("--polish-iters", type=int, default=2000)
    ap.add_argument("--polish-frac", type=float, default=0.1, help="share of --seconds reserved for the polish")
    ap.add_argument("--mem", type=int, default=30, help="L-BFGS memory (2 x mem x n doubles)")
    ap.add_argument("--fft", choices=("numpy", "scipy"), default="numpy", help="FFT backend (numpy is faster here)")
    ap.add_argument("--workers", type=int, default=1, help="threads for scipy.fft (--fft scipy only)")
    ap.add_argument("--checkpoint-min", type=float, default=0.0, help="write the best to --out every this many minutes")
    ap.add_argument("--log-sec", type=float, default=60.0, help="a progress line at least this often")
    ap.add_argument("--out", required=True)
    A = ap.parse_args(argv)
    rng = np.random.default_rng(A.seed)
    a0 = load_heights(A.init) if A.init else rng.uniform(0.5, 1.0, A.n)
    a0 = np.repeat(a0, A.mult)
    if A.resample:
        a0 = resample(a0, A.resample)
    betas = np.geomspace(A.bmin, A.bmax, A.nb)
    log = lambda s: print(s, flush=True)  # noqa: E731
    polish = A.polish_bmax > A.bmax and A.polish_nb > 0
    t_end = time.time() + A.seconds
    R = Runner(len(a0), A.variant == "a", A.workers, A.mem, A.out, A.checkpoint_min, A.log_sec, vars(A), log,
               deadline=t_end - (A.polish_frac * A.seconds if polish else 0.0), fft=A.fft)
    R.run(a0, betas, A.iters, A.seed, A.cycles, A.kick, A.cbeta)
    if polish:
        R.deadline = t_end
        R.polish(np.geomspace(A.bmax, A.polish_bmax, A.polish_nb + 1)[1:], A.polish_iters)
    d = R.write()
    log(f"final n={d['n']} R_a={d['R_a_float']:.10f} R_b={d['R_b_float']:.10f} cycles={R.cycles_done} "
        f"steps={R.steps} evals={R.obj.evals} t={R.elapsed():.0f}s (float; certify with certify_64b_fast.py)")
    return d


if __name__ == "__main__":
    main()
