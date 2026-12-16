"""Problem 6.2, the strongest no-LLM optimiser so far: L-BFGS on a smoothed maximum, with zero heights refilled.

    python scripts/eval/lbfgs_6_2.py --init data/constructions/6.2_matolcsi_vinuesa_n208.json --n 3328 --seconds 240 \
        --fill 0.02 --kick 0.02 --cycles 1000 --iters 1000 --out /tmp/r.json

Written by a parallel optimiser agent (16 Dec 2026; research/DISCOVERY_PLAN.md):
- L-BFGS (memory 30, backtracking) on a log-sum-exp of the normalised autoconvolution, with a = x^2 and an FFT gradient;
  beta rises geometrically from 3e2 to 1e6.
- The step that matters is refilling zero heights before optimising: with a = x^2 a zero height has zero gradient and
  can never come back. Refilling to about 2% of the mean took 1.51154 to 1.50739 in about a second.
- Restart cycles: refill, a 1-2% multiplicative kick, rerun from beta = 3e3, keep if better. Then double n (np.repeat).

Results: 1.50701 (n = 800), 1.50658 (1600), 1.50637 (3200), 1.50629 (6400), 1.50622 (12800), 1.50620 (25600; certified
1.5061953 with integer heights). Matolcsi-Vinuesa 1.50972; AlphaEvolve 1.5032.
"""
import argparse, json, sys, time
import numpy as np

sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(__import__('pathlib').Path(__file__).resolve().parent))
from medha.discovery.problems import get
from optimise_6_2 import polish

P = get("6.2")


def exact(a):
    return P.evaluate(np.asarray(a).tolist()).value


class Conv:
    def __init__(self, n):
        self.n = n
        self.size = 1 << (3 * n).bit_length()

    def conv(self, a):
        F = np.fft.rfft(a, self.size)
        return np.fft.irfft(F * F, self.size)[: 2 * self.n - 1]

    def corr(self, w, a):  # g_j = sum_k w_k a_{k-j}
        n = self.n
        out = np.fft.irfft(np.fft.rfft(w, self.size) * np.fft.rfft(a[::-1], self.size), self.size)
        return out[n - 1: 2 * n - 1]


def fg(x, beta, C):
    n = len(x)
    a = x * x
    S = a.sum()
    c = C.conv(a)
    R = 2 * n * c / S ** 2
    m = R.max()
    e = np.exp(beta * (R - m))
    Z = e.sum()
    f = m + np.log(Z) / beta
    w = e / Z
    ga = (2 * n / S ** 2) * (2 * C.corr(w, a) - 2 * (w @ c) / S)
    return f, ga * 2 * x, m


def lbfgs(x, beta, C, iters, mem=30, log=None, deadline=None):
    f, g, rmax = fg(x, beta, C)
    S, Y = [], []
    best_r, best_x = rmax, x.copy()
    for it in range(iters):
        if deadline and time.time() > deadline:
            break
        q = g.copy()
        al = []
        for s, y in reversed(list(zip(S, Y))):
            rho = 1 / (y @ s)
            a_ = rho * (s @ q)
            al.append((a_, rho, s, y))
            q -= a_ * y
        if S:
            q *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
        else:
            q *= 1e-3 / max(1e-30, np.abs(g).max())
        for a_, rho, s, y in reversed(al):
            b = rho * (y @ q)
            q += s * (a_ - b)
        d = -q
        gd = g @ d
        if gd >= 0:
            S, Y = [], []
            d = -g * 1e-3 / max(1e-30, np.abs(g).max())
            gd = g @ d
        t = 1.0
        ok = False
        for _ in range(30):
            xn = x + t * d
            fn, gn, rn = fg(xn, beta, C)
            if fn <= f + 1e-4 * t * gd:
                ok = True
                break
            t *= 0.5
        if not ok:
            if not S:
                break
            S, Y = [], []
            continue
        s, y = xn - x, gn - g
        if s @ y > 1e-12 * np.sqrt((s @ s) * (y @ y)):
            S.append(s); Y.append(y)
            if len(S) > mem:
                S.pop(0); Y.pop(0)
        x, f, g = xn, fn, gn
        if rn < best_r:
            best_r, best_x = rn, x.copy()
    lbfgs.last_it = it
    return x, best_x, best_r


def run(a0, n, seconds, betas, iters, seed, fill, cycles=0, kick=0.0, cbeta=3e3, log=lambda m: print(m, flush=True)):
    rng = np.random.default_rng(seed)
    a = np.asarray(a0, float)
    if n != len(a):
        a = np.repeat(a, n // len(a))
    n = len(a)
    a = a / a.sum() * n
    if fill > 0:
        z = a < fill
        a[z] = fill * (0.5 + rng.random(z.sum()))
    C = Conv(n)
    x = np.sqrt(a)
    x /= np.sqrt((x * x).sum())
    t0 = time.time()
    deadline = t0 + seconds
    best_r, best_x = exact(x * x), x.copy()
    log(f"start n={n} R={best_r:.6f}")
    for beta in betas:
        x, bx, br = lbfgs(x, beta, C, iters, deadline=deadline)
        r = exact(bx * bx)
        log(f"  beta={beta:9.0f} R_best={r:.6f} R_cur={exact(x*x):.6f} it={lbfgs.last_it} t={time.time()-t0:.0f}s")
        if r < best_r:
            best_r, best_x = r, bx.copy()
        if time.time() > deadline:
            break
    for cyc in range(cycles):
        if time.time() > deadline:
            break
        a = best_x * best_x
        a = a / a.mean()
        z = a < fill
        a[z] = fill * (0.5 + rng.random(z.sum()))
        a = a * np.exp(kick * rng.standard_normal(n))
        x = np.sqrt(a); x /= np.sqrt((x * x).sum())
        for beta in betas[betas >= cbeta]:
            x, bx, br = lbfgs(x, beta, C, iters, deadline=deadline)
        r = exact(bx * bx)
        log(f" cycle {cyc} R={r:.6f} best={min(r, best_r):.6f} t={time.time()-t0:.0f}s", )
        if r < best_r:
            best_r, best_x = r, bx.copy()
    return best_x * best_x, best_r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", default="data/constructions/6.2_matolcsi_vinuesa_n208.json")
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--seconds", type=float, default=120)
    ap.add_argument("--polish", type=float, default=60)
    ap.add_argument("--iters", type=int, default=400)
    ap.add_argument("--bmin", type=float, default=3e2)
    ap.add_argument("--bmax", type=float, default=1e8)   # 1e6 leaves a smoothing bias (16 Dec: 1e8 gained 2e-6 at n=42208)
    ap.add_argument("--nb", type=int, default=16)
    ap.add_argument("--fill", type=float, default=0.0)
    ap.add_argument("--cycles", type=int, default=0)
    ap.add_argument("--kick", type=float, default=0.0)
    ap.add_argument("--cbeta", type=float, default=3e3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()
    betas = np.geomspace(A.bmin, A.bmax, A.nb)
    a, r = run(json.load(open(A.init)), A.n, A.seconds, betas, A.iters, A.seed, A.fill, A.cycles, A.kick, A.cbeta)
    json.dump((a / a.max()).tolist(), open(A.out, "w"))
    print(f"after lbfgs R={exact(a):.6f}", flush=True)
    if A.polish > 0:
        ap_ = polish(a, A.polish)
        rp = exact(ap_)
        print(f"after polish R={rp:.6f}", flush=True)
        if rp < r:
            json.dump((ap_ / ap_.max()).tolist(), open(A.out, "w"))
    print(f"final {A.out} R={exact(json.load(open(A.out))):.6f}")
