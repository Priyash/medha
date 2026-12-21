"""Second-generation basin hunt for problem 6.4(b): minimise R_b = 2n max(a (*) a) / (sum a)^2 over step heights.

    python scripts/eval/basin_hunt2_64b.py run --id t1 --n 600 --start rand48 --seed 1 --units 4e6 --params '{}'
    python scripts/eval/basin_hunt2_64b.py drive --jobs 3          # run the specs in results/basins64b2/queue.jsonl
    python scripts/eval/basin_hunt2_64b.py report                  # reflection-aware de-duplicated table -> NOTES.md
    python scripts/eval/basin_hunt2_64b.py bench                   # FastEngine vs the fixed engine (speed, agreement)

Builds on scripts/eval/basin_hunt_64b.py (first generation, n = 600 only; imported, not modified):
- FastEngine: the fixed 6.4bp engine (medha/discovery/seeds/signed_search_engine.py) with its L-BFGS two-loop recursion
  (60 small numpy calls a step: the cost at n = 300..600 was almost all Python overhead) replaced by the equivalent
  compact representation (Byrd, Nocedal & Schnabel 1994: H g from 4 mat-vecs and two 30 x 30 triangular solves), with
  S^T Y and Y^T Y updated incrementally. Same objective, same units accounting, same Armijo / reset / curvature rules;
  identical directions up to rounding (checked by `bench`).
- Any n (600, 1200, 2400): explore at n / DIV, re-polish from BETA_MIN, then the fine phase at n.
- New moves: spike (rescale / shift the end or centre spikes), halfswap (swap a segment with its partner in the other
  half or its mirror position), cross (graft a segment of another basin's profile from POOL), lowfreq (low-frequency
  multiplicative modulation), shrink (cut an end region and stretch the rest), zero (zero an end region), segscale.
- Every run's result is converged at n and also scored after one cheap resolution doubling ("dbl": a fixed-budget
  polish + kick cycles at 2n), so basins can be ranked by what they are worth after a push.
- Basins are de-duplicated by 48-block profile correlation > 0.95, taking the max over the two orientations (R_b is
  reflection-invariant: the first generation's families A and B are mirror images of one family).

Everything goes under results/basins64b2/ (gitignored): runs/<id>.json, queue.jsonl, drive.log, NOTES.md STATUS block.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import dtrtrs

sys.path.insert(0, str(Path(__file__).resolve().parent))
from basin_hunt_64b import heights_of, load_engine, profile  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "basins64b2"
RUNS = OUT / "runs"
QUEUE = OUT / "queue.jsonl"
NOTES = OUT / "NOTES.md"
CASES = ROOT / "data" / "benchmarks" / "6.4bp_cases.json"

DEFAULTS = {   # r0071's config (the first generation's winner, also batch2's)
    "POP": 2, "BETA_MIN": 30.0, "STAGES": 6, "ITERS": 800, "TEMP": 3e-05, "REFRESH": 5, "COARSE_LEFT": 0.274,
    "FRAC": 0.3, "FRAC_JIT": 0.5, "DIV": 2, "FINE_BETA": 3000.0, "FINE_STAGES": 9,
    "MOVES": {"orig": 0.5, "mirror": 0.5}, "POOL": [], "FINE_DIV": 1,
}


# ------------------------------------------------------------------------------------------------------- engine
def make_fast_engine(ns):
    Base = ns["Engine"]

    class FastEngine(Base):
        _fl = {}

        def _fg(self, a, beta):
            """The fixed engine's _fg (same f, g, max up to rounding, same charge) with 4 real FFTs at a 5-smooth
            length >= 2n - 1 instead of 5 at the next power of two above 2n."""
            self._charge(a.size, 1.0)
            self._counts["evals"] += 1
            n = a.size
            L = self._fl.get(n)
            if L is None:
                L = self._fl[n] = fast_len_235(2 * n - 1)
            S = a.sum()
            F = np.fft.rfft(a, L)
            c = np.fft.irfft(F * F, L)[: 2 * n - 1]
            sc = 2 * n / S ** 2
            r = sc * c
            m = r.max()
            e = np.exp(beta * (r - m))
            Z = e.sum()
            f = m + math.log(Z) / beta
            w = e / Z
            corr = np.fft.irfft(np.fft.rfft(w, L) * np.conj(F), L)[:n]
            g = sc * (2 * corr - 2 * (w @ c) / S)
            return f, g, m

        def _lbfgs(self, x, beta, iters, mem=30):
            f, g, rm = self._fg(x, beta)
            self._offer(x, rm)
            n = x.size
            Sb, Yb = np.empty((mem, n)), np.empty((mem, n))
            SY, YY = np.empty((mem, mem)), np.empty((mem, mem))
            k = 0
            best_r, best_x = rm, x.copy()
            for _ in range(iters):
                if k:
                    S, Y = Sb[:k], Yb[:k]
                    gam = SY[k - 1, k - 1] / YY[k - 1, k - 1]
                    u = S @ g
                    w = gam * (Y @ g)
                    R = np.triu(SY[:k, :k])
                    q = dtrtrs(R, u)[0]
                    t = dtrtrs(R, np.diag(SY[:k, :k]) * q + gam * (YY[:k, :k] @ q) - w, trans=1)[0]
                    p = gam * g + t @ S - gam * (q @ Y)
                else:
                    p = g * (1e-3 / max(1e-30, np.abs(g).max()))
                d, gd = -p, -(g @ p)
                if gd >= 0:
                    k = 0
                    d = -g * 1e-3 / max(1e-30, np.abs(g).max())
                    gd = g @ d
                t_ = 1.0
                for _ in range(30):
                    xn = x + t_ * d
                    fn, gn, rn = self._fg(xn, beta)
                    if fn <= f + 1e-4 * t_ * gd:
                        break
                    t_ *= 0.5
                else:
                    if not k:
                        break
                    k = 0
                    continue
                s_, y_ = xn - x, gn - g
                sy = s_ @ y_
                if sy > 1e-12 * math.sqrt((s_ @ s_) * (y_ @ y_)):
                    if k == mem:     # drop the oldest pair
                        Sb[:-1], Yb[:-1] = Sb[1:].copy(), Yb[1:].copy()
                        SY[:-1, :-1], YY[:-1, :-1] = SY[1:, 1:].copy(), YY[1:, 1:].copy()
                        k -= 1
                    Sb[k], Yb[k] = s_, y_
                    S, Y = Sb[:k + 1], Yb[:k + 1]
                    SY[:k + 1, k] = S @ y_        # s_i . y_new
                    SY[k, :k + 1] = Y @ s_        # s_new . y_j
                    YY[:k + 1, k] = Y @ y_
                    YY[k, :k + 1] = YY[:k + 1, k]
                    k += 1
                x, f, g = xn, fn, gn
                if rn < best_r:
                    best_r, best_x = rn, x.copy()
                    self._offer(x, rn)
            return x, best_x, best_r

    return FastEngine


def two_loop_direction(S, Y, g):
    """The fixed engine's two-loop H g (for the bench check)."""
    p = g.copy()
    hist = []
    for s_, y_ in reversed(list(zip(S, Y))):
        rho = 1.0 / (y_ @ s_)
        al = rho * (s_ @ p)
        hist.append((al, rho, s_, y_))
        p -= al * y_
    p *= (S[-1] @ Y[-1]) / (Y[-1] @ Y[-1])
    for al, rho, s_, y_ in reversed(hist):
        p += s_ * (al - rho * (y_ @ p))
    return p


def compact_direction(S, Y, g):
    S, Y = np.array(S), np.array(Y)
    SY, YY = S @ Y.T, Y @ Y.T
    k = len(S)
    gam = SY[k - 1, k - 1] / YY[k - 1, k - 1]
    R = np.triu(SY)
    q = solve_triangular(R, S @ g)
    t = solve_triangular(R, np.diag(SY) * q + gam * (YY @ q) - gam * (Y @ g), trans="T")
    return gam * g + t @ S - gam * (q @ Y)


# ------------------------------------------------------------------------------------------------------- helpers
def fast_len_235(m):
    """The smallest 5-smooth integer >= m (as hires_64b.fast_len_235)."""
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


def rb(a):
    a = np.asarray(a, dtype=np.float64)
    return float(2 * a.size * np.convolve(a, a).max() / a.sum() ** 2)


def corr2(a, b):
    """Profile correlation, max over the two orientations (R_b is reflection-invariant)."""
    pa, pb = profile(a), profile(b)
    return float(max(np.corrcoef(pa, pb)[0, 1], np.corrcoef(pa[::-1], pb)[0, 1]))


def cell_resample(x, m):
    x = np.asarray(x, dtype=np.float64)
    k = x.size
    if m == k:
        return x.copy()
    if m % k == 0:
        return np.repeat(x, m // k)
    cum = np.concatenate(([0.0], np.cumsum(x))) / k
    return np.diff(np.interp(np.linspace(0.0, 1.0, m + 1), np.linspace(0.0, 1.0, k + 1), cum)) * m


def start_heights(name, seed, n):
    """rand<K> (random K-knot piecewise-linear, as generation 1), file:<path> (resampled to n), or a 6.4bp case."""
    if name.startswith("file:"):
        return cell_resample(heights_of(ROOT / name[5:]), n)
    if name.startswith("rand"):
        k = int(name[4:] or 48)
        rng = np.random.default_rng(10_000 + seed)
        knots = rng.uniform(-0.4, 1.6, k)
        knots[0], knots[-1] = rng.uniform(1.5, 4.0, 2)
        x = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, k), knots)
        return x + 0.05 * rng.standard_normal(n)
    for c in json.loads(CASES.read_text())["cases"]:
        if c["name"] == name:
            return cell_resample(np.asarray(c["heights"], dtype=np.float64), n)
    raise SystemExit(f"unknown start {name!r}")


# ------------------------------------------------------------------------------------------------------- moves
def make_move(P):
    moves = P["MOVES"]
    names = list(moves)
    probs = np.array([moves[k] for k in names], dtype=float)
    probs /= probs.sum()
    pool_raw = [heights_of(ROOT / p) for p in P.get("POOL", [])]
    pool_cache = {}

    def pool_at(m):
        if m not in pool_cache:
            pool_cache[m] = [cell_resample(q, m) for q in pool_raw]
        return pool_cache[m]

    def seglen(y, rng, f=None):
        f = P["FRAC"] if f is None else f
        if P["FRAC_JIT"]:
            f *= math.exp(P["FRAC_JIT"] * rng.standard_normal())
        return int(min(y.size - 1, max(2, f * y.size)))

    def splice(y, pop, rng):
        if len(pop) > 1:
            q = pop[int(rng.integers(0, len(pop)))][0]
            if q.size == y.size:
                cut = int(rng.integers(1, y.size))
                y = np.concatenate([y[:cut], q[cut:]])
        return y

    def reverse(y, rng):
        L = seglen(y, rng)
        i = int(rng.integers(0, y.size - L + 1))
        y[i:i + L] = y[i:i + L][::-1].copy()
        return y

    def spike_region(y, rng):
        m = y.size
        w = max(2, int(m * rng.uniform(0.02, 0.08)))
        kind = int(rng.integers(0, 3))
        if kind == 0:
            return 0, w
        if kind == 1:
            return m - w, m
        lo, hi = int(0.3 * m), int(0.7 * m)
        c = lo + int(np.argmin(y[lo:hi]))           # the central negative dip
        return max(0, c - w // 2), min(m, c + w // 2 + 1)

    def move(y, pop, rng):
        kind = names[0] if len(names) == 1 else names[int(rng.choice(len(names), p=probs))]
        m = y.size
        if kind == "orig":
            return reverse(splice(y, pop, rng), rng)
        if kind == "mirror":
            return reverse(y[::-1].copy(), rng)
        if kind == "reverse":
            return reverse(y, rng)
        if kind == "spike":
            i, j = spike_region(y, rng)
            if rng.random() < 0.5:
                y[i:j] *= math.exp(0.3 * rng.standard_normal())
            else:
                sh = int(rng.integers(1, max(2, (j - i) // 2) + 1)) * (1 if rng.random() < 0.5 else -1)
                lo, hi = max(0, i - abs(sh)), min(m, j + abs(sh))
                y[lo:hi] = np.roll(y[lo:hi], sh)
            return reverse(y, rng) if rng.random() < 0.5 else y
        if kind == "halfswap":
            L = max(2, seglen(y, rng) // 2)
            i = int(rng.integers(0, m // 2 - L + 1)) if m // 2 > L else 0
            j = i + m // 2 if rng.random() < 0.5 else m - i - L
            j = min(max(0, j), m - L)
            if abs(i - j) >= L:
                a, b = y[i:i + L].copy(), y[j:j + L].copy()
                y[i:i + L], y[j:j + L] = b, a
                return y
            return reverse(y, rng)
        if kind == "cross":
            qs = pool_at(m)
            if not qs:
                return reverse(y, rng)
            q = qs[int(rng.integers(0, len(qs)))]
            q = q[::-1] if rng.random() < 0.5 else q
            q = q * (np.abs(y).mean() / np.abs(q).mean())
            L = seglen(y, rng)
            i = int(rng.integers(0, m - L + 1))
            y[i:i + L] = q[i:i + L]
            return y
        if kind == "lowfreq":
            t = np.linspace(0, 1, m)
            K = int(rng.integers(1, 5))
            mod = sum(rng.standard_normal() * np.cos(math.pi * (kk + 1) * t + rng.uniform(0, 2 * math.pi))
                      for kk in range(K)) / math.sqrt(K)
            amp = 0.15 * math.exp(0.5 * rng.standard_normal())
            return y * (1 + amp * mod)
        if kind == "shrink":    # cut an end region and stretch the rest back to m cells (support shrinks)
            c = max(1, int(m * rng.uniform(0.005, 0.04)))
            rest = y[c:] if rng.random() < 0.5 else y[:-c]
            return cell_resample(rest, m)
        if kind == "zero":
            c = max(1, int(m * rng.uniform(0.005, 0.04)))
            if rng.random() < 0.5:
                y[:c] = 0.0
            else:
                y[-c:] = 0.0
            return y
        if kind == "segscale":
            L = seglen(y, rng)
            i = int(rng.integers(0, m - L + 1))
            y[i:i + L] *= math.exp(0.25 * rng.standard_normal())
            return y
        raise ValueError(kind)

    return move


def strategy_factory(P):
    """Generation 1's strategy (explore at n / DIV, low-sharpness re-polish, Metropolis, population, refresh, fine
    phase at n), with the new moves."""
    move = make_move(P)

    def strategy(eng, rng):
        x, v = eng.best()
        units_fine = P["COARSE_LEFT"] * eng.units_left()
        div = int(P["DIV"])
        x = eng.resample(x, max(2, eng.n // div))
        x, v = eng.polish(x, beta_min=P["BETA_MIN"], stages=P["STAGES"], iters=P["ITERS"])
        fine = div == 1
        pop = [(x, v)]
        rounds = 0
        while True:
            rounds += 1
            if not fine and eng.units_left() < units_fine:
                b = min(pop, key=lambda t: t[1])[0]
                fx, fv = eng.polish(eng.resample(b, eng.n), beta_min=P["FINE_BETA"], stages=P["FINE_STAGES"],
                                    iters=400)
                pop = [(fx, fv)]
                fine = True
            par, v_par = (min(pop, key=lambda t: t[1]) if rng.random() < 0.5 else pop[int(rng.integers(0, len(pop)))])
            y = move(par.copy(), pop, rng)
            if not np.all(np.isfinite(y)) or abs(float(y.sum())) < 1e-9 * y.size:
                continue
            y, w = eng.polish(y, beta_min=P["BETA_MIN"], stages=P["STAGES"], iters=P["ITERS"])
            if w < v_par or rng.random() < math.exp(-(w - v_par) / P["TEMP"]):
                pop.append((y, w))
                pop.sort(key=lambda t: t[1])
                pop = pop[:int(P["POP"])]
            if P["REFRESH"] and rounds % int(P["REFRESH"]) == 0:
                b, bv = pop[0]
                b, bv = eng.polish(b, beta_min=P["FINE_BETA"], stages=P["FINE_STAGES"], iters=400)
                pop[0] = (b, bv)

    return strategy


def converge(E, x, n, tol=1e-9, max_rounds=8):
    eng = E(x, 1e12, float("inf"))
    x, v = eng.polish(eng.resample(eng.start, n))
    for _ in range(max_rounds):
        y, w = eng.polish(x)
        if v - w < tol:
            break
        x, v = y, w
    x, v = eng.best()
    if x.size != n:
        x = eng.resample(x, n)
        v = eng.score(x)
    return x / np.abs(x).max(), float(v), eng._used


def doubled(E, x, units=3e5, seed=0):
    """A cheap, fixed-budget push to 2n: full polish from beta 300 + kick cycles (0.01 RMS, from beta 3e3)."""
    rng = np.random.default_rng(seed)
    eng = E(np.repeat(x, 2), units, float("inf"))
    try:
        b, bv = eng.polish(eng.start, beta_min=300.0, beta_max=1e8, stages=16, iters=400)
        while True:
            y = b + 0.01 * math.sqrt(float(np.mean(b * b))) * rng.standard_normal(b.size)
            y, w = eng.polish(y, beta_min=3e3, beta_max=1e8, stages=12, iters=400)
            if w < bv:
                b, bv = y, w
    except BaseException as e:  # noqa: BLE001  BudgetSpent
        if type(e).__name__ != "BudgetSpent":
            raise
    x2, v2 = eng.best()
    return x2, float(v2)


def cmd_run(args):
    P = json.loads(json.dumps(DEFAULTS))
    P.update(json.loads(args.params))
    ns = load_engine()
    E = make_fast_engine(ns)
    t0 = time.time()
    a0 = start_heights(args.start, args.seed, args.n)
    eng = E(a0, float(args.units), t0 + args.max_seconds)
    start_v = eng._start_v
    rng = np.random.default_rng(args.seed)
    error = ""
    try:
        strategy_factory(P)(eng, rng)
    except ns["BudgetSpent"]:
        pass
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"[:300]
    x, v_search = eng.best()
    t_search = time.time() - t0
    x, v, u_conv = converge(E, x, args.n)
    v2 = None
    if args.dbl_units > 0:
        _, v2 = doubled(E, x, args.dbl_units, args.seed)
    rec = {"id": args.id, "n": args.n, "start": args.start, "seed": args.seed, "units_budget": float(args.units),
           "units_used": round(eng._used, 1), "units_converge": round(u_conv, 1), "params": P, "arm": args.arm,
           "start_value": start_v, "search_value": v_search, "value": v, "dbl_value": v2,
           "dbl_units": args.dbl_units, "seconds_search": round(t_search, 1), "seconds": round(time.time() - t0, 1),
           "time_capped": eng._capped, "error": error, "heights": [float(t) for t in x]}
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = RUNS / f".{args.id}.tmp"
    tmp.write_text(json.dumps(rec))
    tmp.rename(RUNS / f"{args.id}.json")
    print(f"{args.id} [{args.arm}] n={args.n} {args.start} s{args.seed}: {start_v:.6f} -> {v:.10f} "
          f"(dbl {v2}) {rec['seconds']} s")


# ------------------------------------------------------------------------------------------------------- analysis
def load_runs(dirs=(RUNS,)):
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            try:
                r = json.loads(p.read_text())
                r.setdefault("n", len(r["heights"]))
                r.setdefault("arm", "gen1" if "basins64b/" in str(p) else "?")
                out.append(r)
            except Exception:  # noqa: BLE001
                pass
    return out


def basins(runs, thr=0.95):
    runs = sorted(runs, key=lambda r: (r["value"] - (0.0 if r["n"] == 600 else 0.0), r["id"]))
    reps = []
    for r in runs:
        p = profile(r["heights"])
        for rep in reps:
            c = max(np.corrcoef(p, rep[1])[0, 1], np.corrcoef(p[::-1], rep[1])[0, 1])
            if c > thr:
                rep[2].append(r)
                break
        else:
            reps.append((r, p, [r]))
    return reps


def cmd_report(args=None, quiet=False):
    mine = load_runs()
    gen1b2 = [r for r in load_runs([ROOT / "results" / "basins64b" / "runs"]) if r["id"].startswith("b2_")]
    for r in gen1b2:
        r["arm"] = "batch2"
    runs = mine + gen1b2
    lines = ["<!-- STATUS -->", f"### STATUS ({time.strftime('%Y-%m-%d %H:%M')}, auto)", ""]
    units = sum(r.get("units_used", 0) + r.get("units_converge", 0) for r in mine)
    secs = sum(r.get("seconds", 0) for r in mine)
    lines.append(f"{len(mine)} runs of mine ({units / 1e6:.0f} M units, {secs / 3600:.1f} CPU-h) + {len(gen1b2)} batch2 "
                 f"runs. Basins: reflection-aware 48-block profile corr > 0.95, per n.")
    lines.append("")
    # per-arm summary
    arms = {}
    for r in runs:
        arms.setdefault((r["arm"], r["n"]), []).append(r)
    lines += ["| arm | n | runs | best | median | < 1.4505 | < 1.4510 | best dbl (2n) | mean s |", "|---|---|---|---|---|---|---|---|---|"]
    for (arm, n), rs in sorted(arms.items(), key=lambda t: min(r["value"] for r in t[1])):
        vals = np.array([r["value"] for r in rs])
        dbl = [r["dbl_value"] for r in rs if r.get("dbl_value")]
        lines.append(f"| {arm} | {n} | {len(rs)} | {vals.min():.7f} | {np.median(vals):.7f} | {(vals < 1.4505).sum()} | "
                     f"{(vals < 1.4510).sum()} | {min(dbl):.7f} | {np.mean([r.get('seconds', 0) for r in rs]):.0f} |"
                     if dbl else
                     f"| {arm} | {n} | {len(rs)} | {vals.min():.7f} | {np.median(vals):.7f} | {(vals < 1.4505).sum()} | "
                     f"{(vals < 1.4510).sum()} | - | {np.mean([r.get('seconds', 0) for r in rs]):.0f} |")
    lines += ["", "| # | n | R_b | dbl (2n) | runs in basin | id | arm | start | units |", "|---|---|---|---|---|---|---|---|---|"]
    for n in sorted({r["n"] for r in runs}):
        reps = basins([r for r in runs if r["n"] == n])
        for k, (r, _, mem) in enumerate(reps[:12]):
            d = f"{r['dbl_value']:.7f}" if r.get("dbl_value") else "-"
            lines.append(f"| {k + 1} | {n} | {r['value']:.10f} | {d} | {len(mem)} | {r['id']} | {r['arm']} | "
                         f"{r['start'][:40]} | {r['units_budget'] / 1e6:g}M |")
    lines.append("<!-- /STATUS -->")
    block = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    txt = NOTES.read_text() if NOTES.exists() else "# Basin hunt 2 for 6.4(b) -- notes\n\n<!-- STATUS -->\n<!-- /STATUS -->\n"
    if "<!-- STATUS -->" in txt:
        a, rest = txt.split("<!-- STATUS -->", 1)
        b = rest.split("<!-- /STATUS -->", 1)[1] if "<!-- /STATUS -->" in rest else ""
        txt = a + block + b
    else:
        txt += "\n" + block + "\n"
    NOTES.write_text(txt)
    if not quiet:
        print(block)


def cmd_bench(args):
    ns = load_engine()
    E = make_fast_engine(ns)
    rng = np.random.default_rng(0)
    for k in (1, 5, 30):
        S = [rng.standard_normal(300) for _ in range(k)]
        Y = [s + 0.3 * rng.standard_normal(300) for s in S]
        g = rng.standard_normal(300)
        a, b = two_loop_direction(S, Y, g), compact_direction(S, Y, g)
        print(f"k={k}: |two-loop - compact| / |two-loop| = {np.linalg.norm(a - b) / np.linalg.norm(a):.2e}")
    for m in (300, 600):
        x = rng.standard_normal(m) + 1.0
        f1, g1, m1 = ns["Engine"](x, 1e9, 1e18)._fg(x / np.abs(x).max(), 1e4)
        f2, g2, m2 = E(x, 1e9, 1e18)._fg(x / np.abs(x).max(), 1e4)
        print(f"_fg n={m}: df {abs(f1 - f2):.1e} dm {abs(m1 - m2):.1e} |dg|/|g| {np.linalg.norm(g1 - g2) / np.linalg.norm(g1):.1e}")
    b0 = heights_of(ROOT / "results" / "basins64b" / "runs" / "r0071.json")
    for m in (300, 600, 1200):
        for name, Cls in (("fixed", ns["Engine"]), ("fast", E)):
            x = cell_resample(b0, m) + 0.02 * np.random.default_rng(1).standard_normal(m)
            e = Cls(x, 1e12, float("inf"))
            t = time.time()
            _, v = e.polish(x, beta_min=30, stages=6, iters=800)
            dt = time.time() - t
            print(f"n={m} {name}: R {v:.10f}  evals {e._counts['evals']}  {dt / e._used * 1e3:.4f} ms/unit "
                  f"{dt / e._counts['evals'] * 1e3:.4f} ms/eval")


# ------------------------------------------------------------------------------------------------------- driver
def cmd_drive(args):
    """Run the specs of queue.jsonl ({"id","n","start","seed","units","params","arm"} per line) not yet started,
    at most --jobs at a time; the queue may be appended to while this runs. Stops when the queue is exhausted and
    --linger seconds have passed with nothing new, or at --hours."""
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    log = (OUT / "drive.log").open("a")
    env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    started = {ln.split()[2] for ln in (OUT / "drive.log").read_text().splitlines() if " start " in ln}
    procs = {}
    t_end = time.time() + 3600 * args.hours
    idle_since, last_report = time.time(), 0.0
    while True:
        for rid, p in list(procs.items()):
            if p.poll() is not None:
                del procs[rid]
                log.write(f"{time.strftime('%H:%M:%S')} done {rid} rc={p.returncode}\n")
                log.flush()
                last_report = 0.0
        if (OUT / "STOP").exists():
            break
        specs = [json.loads(ln) for ln in QUEUE.read_text().splitlines() if ln.strip()] if QUEUE.exists() else []
        todo = [s for s in specs if s["id"] not in started]
        live = len(subprocess.run(["pgrep", "-f", "basin_hunt2_64b.py run"], capture_output=True,
                                  text=True).stdout.split())
        if todo and max(len(procs), live) < args.jobs and time.time() < t_end:
            s = dict(todo[0])
            if s["start"].startswith("best"):    # best<n>: the best run at that n so far (mine + batch2), at launch
                nb = int(s["start"][4:] or 600)
                pool = [r for r in load_runs([RUNS, ROOT / "results" / "basins64b" / "runs"]) if r["n"] == nb]
                b = min(pool, key=lambda r: r["value"])
                src = RUNS if (RUNS / f"{b['id']}.json").exists() else ROOT / "results" / "basins64b" / "runs"
                s["start"] = f"file:{(src / (b['id'] + '.json')).relative_to(ROOT)}"
            cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--id", s["id"], "--n", str(s.get("n", 600)),
                   "--start", s["start"], "--seed", str(s["seed"]), "--units", str(s["units"]),
                   "--params", json.dumps(s.get("params", {})), "--arm", s.get("arm", "?"),
                   "--dbl-units", str(s.get("dbl_units", 3e5)), "--max-seconds", str(s.get("max_seconds", 10800))]
            procs[s["id"]] = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
            started.add(s["id"])
            log.write(f"{time.strftime('%H:%M:%S')} start {s['id']} {json.dumps(s)}\n")
            log.flush()
            idle_since = time.time()
            continue
        if procs or todo or live:
            idle_since = time.time()
        if not procs and (time.time() - idle_since > args.linger or time.time() >= t_end):
            break
        if time.time() - last_report > 300:
            try:
                cmd_report(quiet=True)
            except Exception as e:  # noqa: BLE001
                log.write(f"report failed: {e}\n")
            last_report = time.time()
        time.sleep(5)
    cmd_report(quiet=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--id", default=f"x{int(time.time())}")
    r.add_argument("--n", type=int, default=600)
    r.add_argument("--start", default="rand48")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--units", type=float, default=4e6)
    r.add_argument("--params", default="{}")
    r.add_argument("--arm", default="?")
    r.add_argument("--dbl-units", type=float, default=3e5)
    r.add_argument("--max-seconds", type=float, default=10800.0)
    d = sub.add_parser("drive")
    d.add_argument("--jobs", type=int, default=3)
    d.add_argument("--hours", type=float, default=4.0)
    d.add_argument("--linger", type=float, default=600.0)
    sub.add_parser("report")
    sub.add_parser("bench")
    a = ap.parse_args()
    {"run": cmd_run, "drive": cmd_drive, "report": cmd_report, "bench": cmd_bench}[a.cmd](a)


if __name__ == "__main__":
    main()
