"""Exact certificate for problem 6.4 (a) and (b) at large n (10^4 .. 10^6+ heights), by number-theoretic transforms.

    python scripts/eval/certify_64b_fast.py data/constructions/6.4b_medha_search_R_s21_n1200.json [more.json ...]
    python scripts/eval/certify_64b_fast.py big.json --cross primes      # a second, disjoint prime set as well
    python scripts/eval/certify_64b_fast.py big.json --json out.json     # also write the certificate as JSON

Same exact semantics as scripts/eval/verify_6_4.py and signed_autocorrelation.exact_ratios: every float height is its
exact dyadic rational m 2^e; one common power of two makes them integers q_i (R is scale-invariant, so which power does
not matter); c = q (*) q exactly; and

    R_a = 2n max_k |c_k| / S^2,    R_b = 2n max_k c_k / S^2,    S = sum q_i,

as exact Fractions, printed rounded UP to 10 places (an upper bound must never be rounded down). JSON integer heights
(all of them ints) are taken as they are, like verify_6_4.py.

Method (exact throughout, numpy only):
  1. q_i = M_i 2^{s_i} with |M_i| < 2^63 (the float mantissa, trailing zeros stripped) and s_i >= 0.
  2. For each prime p = c 2^k + 1 < 2^31 with 2^k >= N >= 2n - 1: q mod p (vectorised: (|M| mod p) (2^s mod p) mod p,
     products < 2^62 fit in uint64), a radix-2 NTT of length N (DIF forward, pointwise square, DIT inverse: no
     bit-reversal pass needed), giving c_k mod p for every lag. N >= 2n - 1, so the cyclic convolution is the linear
     one.
  3. Exactness bound (asserted): for every lag k, by Cauchy-Schwarz,
         |c_k| = |sum_i q_i q_{k-i}| <= (sum_i q_i^2)^{1/2} (sum_i q_{k-i}^2)^{1/2} <= Q2 := sum_i q_i^2,
     so c_k + Q2 lies in [0, 2 Q2]. With P = prod p > 2 Q2 (the number of primes is chosen so; asserted), the CRT gives
     the unique V_k in [0, P) with V_k = c_k + Q2 mod every p, hence V_k = c_k + Q2 exactly.
  4. Garner's algorithm (vectorised over all lags) gives V_k in mixed radix, V_k = sum_j v_jk prod_{l<j} p_l with
     0 <= v_jk < p_j. Mixed-radix order is lexicographic from the most significant digit, so argmax_k c_k and
     argmin_k c_k are found exactly by filtering candidates digit by digit, with no big integers.
  5. Checks: sum_k c_k = S^2 modulo every prime; the maximising and minimising lags are recomputed by the direct sum
     sum_i q_i q_{k-i} in Python integers (an independent exact computation of the values R uses); for n <= --all-max
     (default 200000) every c_k is reconstructed as a Python integer, and max, min and sum_k c_k = S^2 are checked
     exactly.
  Cross-check (--cross): "bigint" recomputes (R_a, R_b) with signed_autocorrelation.exact_ratios (Kronecker substitution
  in Python big integers; the default for n <= 20000), "primes" repeats steps 2-4 with a disjoint prime set, "none".
"""

from __future__ import annotations

import argparse
import json
import operator
import sys
import time
from fractions import Fraction
from pathlib import Path

import numpy as np

P_MAX = 1 << 31          # primes below this: residues < 2^31, so every product of two fits in uint64 (< 2^62)


def _check(cond, msg):
    """An assertion that python -O does not strip (this is a certificate)."""
    if not cond:
        raise AssertionError(msg)


# ----------------------------------------------------------------------------------------------------------- input --

def load(path):
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence", d.get("construction")))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        d = d[0]["list"]
    if not isinstance(d, list) or not d:
        raise ValueError(f"{path}: no list of heights")
    return d


class Ints:
    """The exact integers q_i = sign_i M_i 2^{s_i} (M_i >= 0), vectorised; `big` holds Python ints if |q| >= 2^62."""

    def __init__(self, heights):
        self.n = len(heights)
        self.big = None
        if all(isinstance(h, int) and not isinstance(h, bool) for h in heights):
            if max(abs(h) for h in heights) < (1 << 62):
                M = np.array(heights, dtype=np.int64)
                self._from_mantissas(M, np.zeros(self.n, dtype=np.int64))
            else:                                   # huge JSON integers: Python ints, residues by a Python loop
                self.big = list(heights)
                self.neg = np.array([h < 0 for h in heights])
                self.bits = max(abs(h).bit_length() for h in heights)
            return
        a = np.asarray([float(h) for h in heights], dtype=np.float64)
        if not np.all(np.isfinite(a)):
            raise ValueError("the heights must be finite")
        mant, e = np.frexp(a)                       # a = mant 2^e, 0.5 <= |mant| < 1 (or 0)
        M = np.ldexp(mant, 53).astype(np.int64)     # exact: |M| < 2^53
        self._from_mantissas(M, e.astype(np.int64) - 53)

    def _from_mantissas(self, M, E):
        """q_i proportional to M_i 2^{E_i}: strip trailing zeros, then shift by the smallest exponent."""
        self.neg = M < 0
        A = np.abs(M).astype(np.uint64)
        nz = A != 0
        low = A & (~A + np.uint64(1))               # the lowest set bit (0 for 0)
        t = np.where(nz, np.frexp(low.astype(np.float64))[1] - 1, 0).astype(np.int64)
        A = A >> t.astype(np.uint64)
        E = E + t
        if not nz.any():
            raise ValueError("the heights are all zero")
        emin = E[nz].min()
        self.s = np.where(nz, E - emin, 0).astype(np.int64)
        self.A = A
        blen = np.where(nz, np.frexp(A.astype(np.float64))[1], 0)   # exact enough: A < 2^63, only used as a bound below
        blen = np.maximum(blen, 0) + 1                               # +1: guards float rounding of A near 2^k
        self.bits = int((blen + self.s).max())                       # |q_i| < 2^bits for every i

    def python_ints(self) -> list[int]:
        if self.big is not None:
            return self.big
        A, S, G = self.A.tolist(), self.s.tolist(), self.neg.tolist()
        return [(-(m << s) if ng else (m << s)) for m, s, ng in zip(A, S, G)]

    def _grouped(self, f):
        """sum over the distinct shifts s of f(mask of the indices with s_i = s, s): exact Python-int sums."""
        tot = 0
        for s in np.unique(self.s).tolist():
            idx = self.s == s
            tot += f(idx, s)
        return tot

    def exact_sum(self) -> int:
        if self.big is not None:
            return sum(self.big)
        return self._grouped(lambda idx, s: (sum(self.A[idx & ~self.neg].tolist())
                                             - sum(self.A[idx & self.neg].tolist())) << s)

    def exact_sum_sq(self) -> int:
        if self.big is not None:
            return sum(x * x for x in self.big)
        return self._grouped(lambda idx, s: sum(x * x for x in self.A[idx].tolist()) << (2 * s))

    def residues(self, p: int) -> np.ndarray:
        """q mod p as uint64 in [0, p)."""
        if self.big is not None:
            return np.array([x % p for x in self.big], dtype=np.uint64)
        smax = int(self.s.max())
        pw = np.empty(smax + 1, dtype=np.uint64)
        v = 1
        for i in range(smax + 1):
            pw[i] = v
            v = (v * 2) % p
        P = np.uint64(p)
        r = (self.A % P) * pw[self.s] % P
        return np.where(self.neg & (r != 0), P - r, r)


# ----------------------------------------------------------------------------------------------------------- NTT --

def _is_prime(m: int) -> bool:
    """Deterministic Miller-Rabin for m < 3,215,031,751 (bases 2, 3, 5, 7)."""
    if m < 2:
        return False
    for q in (2, 3, 5, 7):
        if m % q == 0:
            return m == q
    d, r = m - 1, 0
    while d % 2 == 0:
        d //= 2
        r += 1
    for b in (2, 3, 5, 7):
        x = pow(b, d, m)
        if x in (1, m - 1):
            continue
        for _ in range(r - 1):
            x = x * x % m
            if x == m - 1:
                break
        else:
            return False
    return True


def _prime_factors(m: int) -> list[int]:
    out, f = [], 2
    while f * f <= m:
        if m % f == 0:
            out.append(f)
            while m % f == 0:
                m //= f
        f += 1
    if m > 1:
        out.append(m)
    return out


def ntt_primes(logN: int):
    """The primes p = c 2^k + 1 < 2^31 with k >= logN, largest first (lazily), each with a primitive root g."""
    step = 1 << logN
    for p in range(((P_MAX - 2) // step) * step + 1, step, -step):
        if _is_prime(p):
            fs = _prime_factors(p - 1)
            yield p, next(g for g in range(2, p) if all(pow(g, (p - 1) // f, p) != 1 for f in fs))


class NTT:
    """Length-N (a power of two) NTT modulo p; forward: natural -> bit-reversed (DIF); inverse: the reverse (DIT)."""

    def __init__(self, p: int, g: int, N: int):
        _check(p < P_MAX and (p - 1) % N == 0, f"{p} is not an NTT prime for length {N}")
        self.p, self.N = p, N
        P = np.uint64(p)
        w = pow(g, (p - 1) // N, p)
        _check(pow(w, N // 2, p) == p - 1, f"no primitive {N}-th root of unity modulo {p}")
        self.fw = self._table(w, N // 2, P)          # w^j, j < N/2
        self.bw = self._table(pow(w, p - 2, p), N // 2, P)
        self.ninv = np.uint64(pow(N, p - 2, p))

    @staticmethod
    def _table(w, half, P):
        t = np.ones(max(half, 1), dtype=np.uint64)
        k, wk = 1, w
        p = int(P)
        while k < half:
            t[k:2 * k] = t[:k] * np.uint64(wk) % P
            wk = wk * wk % p
            k *= 2
        return t

    def forward(self, x):
        P, N = np.uint64(self.p), self.N
        h = N // 2
        while h >= 1:
            X = x.reshape(-1, 2, h)
            u, v = X[:, 0, :], X[:, 1, :]
            w = self.fw[:: N // (2 * h)][:h]
            s = u + v
            d = u + P - v
            d *= w
            np.remainder(s, P, out=X[:, 0, :])
            np.remainder(d, P, out=X[:, 1, :])
            h //= 2
        return x

    def inverse(self, x):
        P, N = np.uint64(self.p), self.N
        h = 1
        while h < N:
            X = x.reshape(-1, 2, h)
            u = X[:, 0, :]
            v = X[:, 1, :] * self.bw[:: N // (2 * h)][:h] % P
            s = u + v
            d = u + P - v
            np.remainder(s, P, out=X[:, 0, :])
            np.remainder(d, P, out=X[:, 1, :])
            h *= 2
        x *= self.ninv
        x %= P
        return x


def autoconv_mod(res: np.ndarray, p: int, g: int, N: int, m: int) -> np.ndarray:
    """(q (*) q)_k mod p for k < m = 2n - 1, from q mod p."""
    x = np.zeros(N, dtype=np.uint64)
    x[: len(res)] = res
    T = NTT(p, g, N)
    T.forward(x)
    x *= x
    x %= np.uint64(p)
    T.inverse(x)
    return x[:m].copy()


# --------------------------------------------------------------------------------------------------- certificate --

def _lex_extreme(digits: list[np.ndarray], largest: bool) -> np.ndarray:
    """The indices whose mixed-radix value (digits[-1] most significant) is the max (or min): exact, no big ints."""
    cand = np.arange(len(digits[0]))
    for d in reversed(digits):
        vals = d[cand]
        cand = cand[vals == (vals.max() if largest else vals.min())]
    return cand


def _mixed_to_int(digits, primes, k) -> int:
    v = 0
    for d, p in zip(reversed(digits), reversed(primes)):
        v = v * p + int(d[k])
    return v


def _direct(q: list[int], k: int) -> int:
    n = len(q)
    lo, hi = max(0, k - n + 1), min(k, n - 1)
    return sum(map(operator.mul, q[lo:hi + 1], reversed(q[k - hi:k - lo + 1])))


def crt_certificate(I: Ints, prime_offset: int = 0, all_max: int = 200_000, log=None) -> dict:
    """The exact (R_a, R_b) and the extreme lags, by NTTs modulo primes; prime_offset skips that many primes."""
    t0 = time.time()
    n, m = I.n, 2 * I.n - 1
    S = I.exact_sum()
    if S == 0:
        raise ValueError("the heights sum to zero")
    Q2 = I.exact_sum_sq()                          # |c_k| <= Q2 for every k (Cauchy-Schwarz; module docstring, step 3)
    logN = max(1, (m - 1).bit_length())
    N = 1 << logN                                  # N >= m = 2n - 1: no wrap-around
    pool = ntt_primes(logN)
    for _ in range(prime_offset):
        next(pool, None)
    primes, P = [], 1
    while P <= 2 * Q2:
        nxt = next(pool, None)
        if nxt is None:
            raise ValueError(f"not enough NTT primes below 2^31 with 2^{logN} | p - 1 for {Q2.bit_length()}-bit "
                             f"values (heights span too many binades); use verify_6_4.py / exact_ratios")
        primes.append(nxt)
        P *= primes[-1][0]
    _check(P > 2 * Q2 and len({p for p, _ in primes}) == len(primes), "the CRT modulus does not exceed 2 Q2")
    t_setup = time.time() - t0
    # residues of c_k + Q2 modulo each prime, then Garner's mixed-radix digits (in place)
    digits, plist = [], [p for p, _ in primes]
    S2 = S * S
    for i, (p, g) in enumerate(primes):
        c = autoconv_mod(I.residues(p), p, g, N, m)
        _check(int(c.sum()) % p == S2 % p, f"sum_k c_k != S^2 modulo {p}")   # c < 2^31, m < 2^32: no overflow
        P_ = np.uint64(p)
        x = (c + np.uint64(Q2 % p)) % P_
        for j in range(i):                       # x = (x - v_j) / p_j mod p
            x = (x + P_ - digits[j] % P_) * np.uint64(pow(plist[j], p - 2, p)) % P_
        digits.append(x)
        if log:
            log(f"  prime {i + 1}/{len(primes)} p={p} t={time.time() - t0:.1f}s")
    t_ntt = time.time() - t0 - t_setup
    kmax = _lex_extreme(digits, True)
    kmin = _lex_extreme(digits, False)
    cmax = _mixed_to_int(digits, plist, int(kmax[0])) - Q2
    cmin = _mixed_to_int(digits, plist, int(kmin[0])) - Q2
    q = I.python_ints()
    # independent exact values at the extreme lags (direct sums in Python ints)
    for k, v in ((int(kmax[0]), cmax), (int(kmin[0]), cmin)):
        _check(_direct(q, k) == v, f"the NTT value and the direct sum disagree at lag {k}")
    all_checked = False
    if n <= all_max:                              # every lag as a Python int: max, min, sum checked exactly
        V = np.zeros(m, dtype=object)
        for d, p in zip(reversed(digits), reversed(plist)):
            V = V * p + d.astype(object)
        c_all = V - Q2
        _check(max(c_all) == cmax and min(c_all) == cmin and sum(c_all) == S2,
               "the full exact reconstruction disagrees")
        all_checked = True
    _check(cmax > 0, "max c <= 0, impossible since sum c = S^2 > 0")
    ra = Fraction(2 * n * max(cmax, -cmin), S2)
    rb = Fraction(2 * n * cmax, S2)
    return {"n": n, "R_a": ra, "R_b": rb, "argmax": kmax.tolist()[:8], "argmin": kmin.tolist()[:8],
            "n_argmax": len(kmax), "c_max": cmax, "c_min": cmin, "S": S, "bits": I.bits, "Q2_bits": Q2.bit_length(),
            "primes": plist, "N": N, "all_lags_checked": all_checked,
            "seconds": {"setup": t_setup, "ntt_crt": t_ntt, "total": time.time() - t0}}


def certify(heights, prime_offset=0, all_max=200_000, log=None) -> dict:
    return crt_certificate(Ints(list(heights)), prime_offset, all_max, log)


def exact_ratios_fast(heights) -> tuple[Fraction, Fraction]:
    """(R_a, R_b) exactly: a drop-in for signed_autocorrelation.exact_ratios."""
    r = certify(heights)
    return r["R_a"], r["R_b"]


def decimal_up(r: Fraction, digits: int) -> str:
    """The smallest decimal with `digits` places that is >= r (as signed_autocorrelation.decimal_up)."""
    q = -((-r.numerator * 10**digits) // r.denominator)
    return f"{q // 10**digits}.{q % 10**digits:0{digits}d}"


def _float_sanity(heights, rb: Fraction):
    """A non-rigorous float cross-check (FFT): the float R_b should agree with the exact one to ~1e-12 relative."""
    a = np.asarray([float(h) for h in heights])          # numpy's FFT: no scipy needed (the check is not rigorous)
    a = a / np.abs(a).max()
    L = 1 << (2 * len(a) - 1).bit_length()
    F = np.fft.rfft(a, L)
    c = np.fft.irfft(F * F, L)[: 2 * len(a) - 1]
    return float(2 * len(a) * c.max() / a.sum() ** 2), abs(float(2 * len(a) * c.max() / a.sum() ** 2) / float(rb) - 1)


def _describe(r: Fraction) -> str:
    d = len(str(r.denominator))
    return f"{r.numerator} / {r.denominator}" if d <= 60 else f"a rational with a {d}-digit denominator"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--cross", choices=("auto", "bigint", "primes", "none"), default="auto",
                    help="second, independent method (auto: bigint for n <= 20000, else none)")
    ap.add_argument("--all-max", type=int, default=200_000, help="reconstruct every lag exactly for n <= this")
    ap.add_argument("--json", default=None, help="write the certificate(s) to this JSON file")
    ap.add_argument("--quiet", action="store_true")
    A = ap.parse_args(argv)
    log = None if A.quiet else (lambda s: print(s, flush=True))
    out = []
    for path in A.paths:
        heights = load(path)
        print(f"== {path}", flush=True)
        r = certify(heights, all_max=A.all_max, log=log)
        n = r["n"]
        print(f"n = {n}, negative heights: {sum(1 for h in heights if h < 0)}, |q| < 2^{r['bits']}, "
              f"{len(r['primes'])} primes, NTT length {r['N']}")
        print(f"(a) C_6.4  <= {decimal_up(r['R_a'], 10)}")
        print(f"(b) C'_6.4 <= {decimal_up(r['R_b'], 10)}")
        for name in ("R_a", "R_b"):
            print(f"{name} exactly " + _describe(r[name]))
        print(f"argmax c at lag {r['argmax'][0]} ({r['n_argmax']} tied), argmin at lag {r['argmin'][0]}; "
              f"all lags reconstructed exactly: {r['all_lags_checked']}")
        fl, rel = _float_sanity(heights, r["R_b"])
        print(f"float FFT R_b = {fl:.12f} (relative difference {rel:.1e}, non-rigorous sanity check)")
        cross = A.cross if A.cross != "auto" else ("bigint" if n <= 20_000 else "none")
        res = {"path": path, "n": n, "R_a_up10": decimal_up(r["R_a"], 10), "R_b_up10": decimal_up(r["R_b"], 10),
               "R_a": f"{r['R_a'].numerator}/{r['R_a'].denominator}",
               "R_b": f"{r['R_b'].numerator}/{r['R_b'].denominator}", "argmax": r["argmax"], "argmin": r["argmin"],
               "primes": r["primes"], "seconds": r["seconds"], "cross": cross}
        if cross == "bigint":
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from medha.discovery.problems.signed_autocorrelation import exact_ratios
            t = time.time()
            ra, rb = exact_ratios(heights)
            ok = (ra, rb) == (r["R_a"], r["R_b"])
            print(f"cross-check (Kronecker big-int, exact_ratios): {'IDENTICAL' if ok else 'MISMATCH'} "
                  f"({time.time() - t:.1f}s)")
            res["cross_ok"] = ok
        elif cross == "primes":
            t = time.time()
            r2 = certify(heights, prime_offset=len(r["primes"]), all_max=0)
            _check(not set(r2["primes"]) & set(r["primes"]), "the two prime sets overlap")
            ok = (r2["R_a"], r2["R_b"]) == (r["R_a"], r["R_b"])
            print(f"cross-check (disjoint primes {r2['primes'][0]}..): {'IDENTICAL' if ok else 'MISMATCH'} "
                  f"({time.time() - t:.1f}s)")
            res["cross_ok"] = ok
        print(f"time: {r['seconds']['total']:.1f}s (NTT+CRT {r['seconds']['ntt_crt']:.1f}s)", flush=True)
        if res.get("cross_ok") is False:
            sys.exit("MISMATCH between the two exact methods")
        out.append(res)
    if A.json:
        Path(A.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
