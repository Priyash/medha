"""Basin hunt for problem 6.4(b) at n = 600: run many budgeted basin searches (variations of the strategy that found the
1.45296 basin, data/constructions/6.4b_medha_search_R_s21_n600.json) from many starts and seeds, de-duplicate the basins
by their 48-block mean profiles, and certify the best ones.

    python scripts/eval/basin_hunt_64b.py run --start llm32b_s12 --seed 1 --units 1e6 --params '{"BETA_MIN": 30}'
    python scripts/eval/basin_hunt_64b.py hunt --hours 2.5 --jobs 5        # adaptive driver (single-threaded workers)
    python scripts/eval/basin_hunt_64b.py report                           # de-duplicated basin table -> STATUS.md
    python scripts/eval/basin_hunt_64b.py certify --top 3                  # exact certificates -> best_<k>_n600.json

Everything is written under results/basins64b/ (gitignored): runs/<id>.json per run (heights at n = 600, R_b, params,
start, seed, units), STATUS.md (auto table), best_<k>_n600.json. The engine is the fixed 6.4bp engine
(medha/discovery/seeds/signed_search_engine.py), exec'd as in scripts/eval/make_cases_64bp.py; the strategy below is a
parameterised generalisation of the winning control-arm strategy (explore at n / DIV with splice + segment-reverse moves,
low-sharpness re-polish, Metropolis acceptance, a population, periodic full polish, then resample to n and continue).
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

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "basins64b"
RUNS = OUT / "runs"
ENGINE_PATH = ROOT / "medha" / "discovery" / "seeds" / "signed_search_engine.py"
CASES = ROOT / "data" / "benchmarks" / "6.4bp_cases.json"
BEST = ROOT / "data" / "constructions" / "6.4b_medha_search_R_s21_n600.json"
N = 600
REF_VALUE = 1.4529596991

DEFAULTS = {   # the winning strategy's constants (s21) plus the knobs of the variations
    "POP": 2, "BETA_MIN": 30.0, "STAGES": 4, "ITERS": 400, "TEMP": 9.28e-05, "REFRESH": 5, "COARSE_LEFT": 0.274,
    "FRAC": 0.21, "FRAC_JIT": 0.0, "DIV": 2, "FINE_BETA": 3000.0, "FINE_STAGES": 9,
    "MOVES": {"orig": 1.0},   # orig = splice (if pop > 1) + segment reverse, the winning move
}
GRID = {
    "POP": [1, 2, 2, 3, 4], "BETA_MIN": [10.0, 30.0, 30.0, 100.0, 300.0], "STAGES": [3, 4, 4, 5, 6, 8],
    "ITERS": [200, 400, 400, 800], "TEMP": [1e-5, 3e-5, 9.28e-5, 9.28e-5, 3e-4, 1e-3], "REFRESH": [0, 3, 5, 5, 10],
    "COARSE_LEFT": [0.1, 0.2, 0.274, 0.4, 0.6], "FRAC": [0.05, 0.1, 0.15, 0.21, 0.3, 0.4], "FRAC_JIT": [0.0, 0.0, 0.5],
    "DIV": [1, 2, 2, 3],
}
MOVE_SETS = [
    {"orig": 1.0}, {"orig": 1.0}, {"reverse": 1.0}, {"orig": 0.5, "swap": 0.5}, {"orig": 0.5, "shift": 0.5},
    {"orig": 0.6, "noise": 0.4}, {"orig": 0.5, "stretch": 0.5}, {"orig": 0.7, "flip": 0.3},
    {"orig": 0.4, "swap": 0.2, "shift": 0.2, "noise": 0.2}, {"reverse": 0.5, "splice": 0.5},
    {"orig": 0.5, "mirror": 0.5},
]


# ------------------------------------------------------------------------------------------------------- helpers
def load_engine():
    ns = {"__name__": "engine"}
    exec(compile(ENGINE_PATH.read_text(), str(ENGINE_PATH), "exec"), ns)
    return ns


def heights_of(path):
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("construction"))
    return np.asarray(d, dtype=np.float64)


def profile(a, blocks=48):
    a = np.asarray(a, dtype=np.float64)
    a = a / a.mean()
    idx = (np.arange(a.size) * blocks) // a.size
    return np.array([a[idx == b].mean() for b in range(blocks)])


def corr(a, b):
    return float(np.corrcoef(profile(a), profile(b))[0, 1])


def rb(a):
    a = np.asarray(a, dtype=np.float64)
    return float(2 * a.size * np.convolve(a, a).max() / a.sum() ** 2)


def start_heights(name, seed):
    """Named starts: the 6.4bp cases, best_s21, rand<K> (a random K-knot piecewise-linear profile), or file:<path>."""
    if name == "best_s21":
        return heights_of(BEST)
    if name.startswith("file:"):
        return heights_of(ROOT / name[5:])
    if name.startswith("rand"):
        k = int(name[4:] or 48)
        rng = np.random.default_rng(10_000 + seed)
        knots = rng.uniform(-0.4, 1.6, k)
        knots[0], knots[-1] = rng.uniform(1.5, 4.0, 2)          # the good optima have tall ends
        x = np.interp(np.linspace(0, 1, N), np.linspace(0, 1, k), knots)
        return x + 0.05 * rng.standard_normal(N)
    for c in json.loads(CASES.read_text())["cases"]:
        if c["name"] == name:
            return np.asarray(c["heights"], dtype=np.float64)
    raise SystemExit(f"unknown start {name!r}")


# ------------------------------------------------------------------------------------------------------- strategy
def make_move(P):
    moves = P["MOVES"]
    names = list(moves)
    probs = np.array([moves[k] for k in names], dtype=float)
    probs /= probs.sum()

    def seglen(y, rng):
        f = P["FRAC"]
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

    def move(y, pop, rng):
        kind = names[0] if len(names) == 1 else names[int(rng.choice(len(names), p=probs))]
        if kind == "orig":
            return reverse(splice(y, pop, rng), rng)
        if kind == "splice":
            return splice(y, pop, rng) if len(pop) > 1 else reverse(y, rng)
        if kind == "reverse":
            return reverse(y, rng)
        L = seglen(y, rng)
        i = int(rng.integers(0, y.size - L + 1))
        if kind == "swap":      # swap two disjoint segments of length L/2
            h = max(1, L // 2)
            j = int(rng.integers(0, y.size - h + 1))
            if abs(i - j) >= h and i + h <= y.size:
                a, b = y[i:i + h].copy(), y[j:j + h].copy()
                y[i:i + h], y[j:j + h] = b, a
            else:
                y = reverse(y, rng)
        elif kind == "shift":   # cyclic roll of a segment
            y[i:i + L] = np.roll(y[i:i + L], int(rng.integers(1, L)))
        elif kind == "noise":   # multiplicative noise on a segment
            s = np.abs(y).mean()
            y[i:i + L] = y[i:i + L] + 0.3 * s * rng.standard_normal(L)
        elif kind == "stretch":  # resample a segment to a different width, keep the total length
            L2 = int(min(y.size - i, max(2, L * math.exp(0.3 * rng.standard_normal()))))
            seg = y[i:i + L]
            new = np.interp(np.linspace(0, 1, L2), np.linspace(0, 1, L), seg)
            rest = np.concatenate([y[:i], new, y[i + L:]])
            cum = np.concatenate(([0.0], np.cumsum(rest)))
            y = np.diff(np.interp(np.linspace(0, rest.size, y.size + 1), np.arange(rest.size + 1), cum)) \
                * (rest.size / y.size)
        elif kind == "flip":    # negate a short segment
            h = max(1, L // 4)
            y[i:i + h] = -y[i:i + h]
        elif kind == "mirror":  # reflect the whole profile (R_b is reflection-invariant) then reverse a segment
            y = reverse(y[::-1].copy(), rng)
        return y

    return move


def strategy_factory(P):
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
                fx, fv = eng.polish(eng.resample(b, eng.n), beta_min=P["FINE_BETA"], stages=P["FINE_STAGES"], iters=400)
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


def converge(ns, x, tol=1e-9, max_rounds=8):
    """Full-continuation polish at n until a further polish gains < tol (as make_cases_64bp does)."""
    eng = ns["Engine"](x, 1e12, float("inf"))
    x, v = eng.polish(eng.resample(eng.start, N))
    for _ in range(max_rounds):
        y, w = eng.polish(x)
        if v - w < tol:
            break
        x, v = y, w
    x, v = eng.best()
    if x.size != N:
        x = eng.resample(x, N)
        v = eng.score(x)
    return x / np.abs(x).max(), float(v), eng._used


def cmd_run(args):
    P = dict(DEFAULTS)
    P.update(json.loads(args.params))
    ns = load_engine()
    t0 = time.time()
    a0 = start_heights(args.start, args.seed)
    eng = ns["Engine"](a0, float(args.units), t0 + args.max_seconds)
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
    x, v, u_conv = converge(ns, x)
    rec = {"id": args.id, "start": args.start, "seed": args.seed, "units_budget": float(args.units),
           "units_used": round(eng._used, 1), "units_converge": round(u_conv, 1), "params": P,
           "start_value": start_v, "search_value": v_search, "value": v, "seconds": round(time.time() - t0, 1),
           "time_capped": eng._capped, "error": error, "corr_best": corr(x, heights_of(BEST)),
           "heights": [float(t) for t in x]}
    RUNS.mkdir(parents=True, exist_ok=True)
    tmp = RUNS / f".{args.id}.tmp"
    tmp.write_text(json.dumps(rec))
    tmp.rename(RUNS / f"{args.id}.json")
    print(f"{args.id}: {args.start} seed {args.seed}: {start_v:.7f} -> {v:.10f} ({rec['seconds']} s)")


# ------------------------------------------------------------------------------------------------------- analysis
def load_runs():
    out = []
    for p in sorted(RUNS.glob("*.json")):
        try:
            out.append(json.loads(p.read_text()))
        except Exception:  # noqa: BLE001
            pass
    return out


def basins(runs, thr=0.95):
    """Greedy clustering of the runs (lowest R_b first) by 48-block profile correlation > thr."""
    runs = sorted(runs, key=lambda r: (round(r["value"], 11), r["start"].startswith("file:"), r["id"]))
    reps = []   # (rep run, profile, members)
    for r in runs:
        p = profile(r["heights"])
        for rep in reps:
            if np.corrcoef(p, rep[1])[0, 1] > thr:
                rep[2].append(r)
                break
        else:
            reps.append((r, p, [r]))
    return reps


def short_params(P):
    keys = ["DIV", "POP", "BETA_MIN", "STAGES", "ITERS", "TEMP", "REFRESH", "COARSE_LEFT", "FRAC", "FRAC_JIT"]
    s = " ".join(f"{k}={P[k]:g}" if isinstance(P[k], float) else f"{k}={P[k]}" for k in keys)
    return s + " MOVES=" + ",".join(f"{k}:{v:g}" for k, v in P["MOVES"].items())


def cmd_report(args=None, quiet=False):
    runs = load_runs()
    reps = basins(runs)
    units = sum(r["units_used"] + r["units_converge"] for r in runs)
    lines = [f"# Basin hunt status ({time.strftime('%Y-%m-%d %H:%M')})", "",
             f"{len(runs)} runs, {units / 1e6:.1f} M units, {len(reps)} distinct basins (profile corr > 0.95). "
             f"Reference (best_s21 at n = 600): {REF_VALUE}.", "",
             "| # | R_b (n=600) | runs in basin | corr vs best_s21 | found by (start, seed, units) | params |",
             "|---|---|---|---|---|---|"]
    for k, (r, _, mem) in enumerate(reps[:20]):
        lines.append(f"| {k + 1} | {r['value']:.10f} | {len(mem)} | {r['corr_best']:.3f} | {r['start']} s{r['seed']} "
                     f"{r['units_budget'] / 1e6:g}M ({r['id']}) | {short_params(r['params'])} |")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "STATUS.md").write_text("\n".join(lines) + "\n")
    if not quiet:
        print("\n".join(lines))
    return reps


def cmd_certify(args):
    reps = basins(load_runs())
    for k, (r, _, mem) in enumerate(reps[:args.top], 1):
        path = OUT / f"best_{k}_n600.json"
        path.write_text(json.dumps({"heights": r["heights"], "value": r["value"], "certified": "", "params": r["params"]}))
        res = subprocess.run([sys.executable, str(ROOT / "scripts" / "eval" / "verify_6_4.py"), str(path)],
                             capture_output=True, text=True)
        cert = next((ln.strip() for ln in res.stdout.splitlines() if "(b)" in ln), res.stdout.strip()[-200:])
        d = {"heights": r["heights"], "value": r["value"], "certified": cert, "params": r["params"],
             "start": r["start"], "seed": r["seed"], "units_budget": r["units_budget"], "run_id": r["id"],
             "corr_best_s21": r["corr_best"], "basin_runs": len(mem)}
        path.write_text(json.dumps(d))
        print(f"best_{k}: {r['value']:.10f}  {cert}  ({r['id']})")


# ------------------------------------------------------------------------------------------------------- driver
def random_params(rng):
    P = {k: v[int(rng.integers(0, len(v)))] for k, v in GRID.items()}
    P["MOVES"] = MOVE_SETS[int(rng.integers(0, len(MOVE_SETS)))]
    return P


def mutate(P, rng, k=None):
    P = json.loads(json.dumps(P))
    for _ in range(k or int(rng.integers(1, 3))):
        key = list(GRID) + ["MOVES"]
        key = key[int(rng.integers(0, len(key)))]
        if key == "MOVES":
            P["MOVES"] = MOVE_SETS[int(rng.integers(0, len(MOVE_SETS)))]
        else:
            P[key] = GRID[key][int(rng.integers(0, len(GRID[key])))]
    return P


START_POOL = ["llm32b_s12", "llm32b_s12", "llm32b_s11", "ctrl_s11", "ctrl_s11", "hyb14b_s1", "scratch800",
              "scratch800", "best_s21", "rand48", "rand48", "rand64", "rand32"]


def propose(rng, runs, n_done):
    """An adaptive proposal: random configs early; later mostly mutations of the configs (and starts) behind the best
    basins, some continuations from the best basins' heights, some fresh random configs."""
    units = float([5e5, 1e6, 1e6, 2e6][int(rng.integers(0, 4))])
    if n_done < 20 or not runs:
        if n_done < 4:   # the winning settings first, as a calibration
            return {"start": ["llm32b_s12", "best_s21", "llm32b_s11", "ctrl_s11"][n_done], "params": {}, "units": 1e6}
        return {"start": START_POOL[int(rng.integers(0, len(START_POOL)))], "params": random_params(rng),
                "units": units}
    reps = basins(runs)
    u = rng.random()
    top = [r for r, _, _ in reps[:6]]
    if u < 0.55:     # exploit: mutate a top config, same or another start
        r = top[min(int(rng.exponential(1.5)), len(top) - 1)]
        P = mutate(r["params"], rng) if rng.random() < 0.8 else r["params"]
        start = r["start"] if rng.random() < 0.6 else START_POOL[int(rng.integers(0, len(START_POOL)))]
        if start.startswith("file:"):   # exploration, not refinement: never re-explore from a found basin here
            start = START_POOL[int(rng.integers(0, len(START_POOL)))]
        return {"start": start, "params": P, "units": float([1e6, 2e6, 3e6][int(rng.integers(0, 3))])}
    if u < 0.65:     # continue from a top basin's heights
        r = top[min(int(rng.exponential(1.0)), len(top) - 1)]
        P = mutate(r["params"], rng) if rng.random() < 0.5 else dict(r["params"])
        if rng.random() < 0.7:   # refine the basin in place: a coarse restart discards its converged detail
            P["DIV"] = 1
            P["FRAC"] = [0.02, 0.05, 0.1, 0.21][int(rng.integers(0, 4))]
            P["TEMP"] = [1e-6, 1e-5, 3e-5, 9.28e-5][int(rng.integers(0, 4))]
        return {"start": f"file:results/basins64b/runs/{r['id']}.json", "params": P,
                "units": float([1e6, 2e6][int(rng.integers(0, 2))])}
    return {"start": START_POOL[int(rng.integers(0, len(START_POOL)))], "params": random_params(rng), "units": units}


def live_workers():
    """Worker processes running now (including ones left by an earlier driver)."""
    res = subprocess.run(["pgrep", "-f", "basin_hunt_64b.py run"], capture_output=True, text=True)
    return len(res.stdout.split())


def cmd_hunt(args):
    RUNS.mkdir(parents=True, exist_ok=True)
    log = (OUT / "hunt.log").open("a")
    env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    rng = np.random.default_rng(args.seed)
    t_end = time.time() + 3600 * args.hours
    procs = {}
    n = len(load_runs()) if args.resume else 0
    nid = max([int(p.stem[1:]) for p in RUNS.glob("r*.json")] +
              [int(ln.split()[2][1:]) for ln in (OUT / "hunt.log").read_text().splitlines() if " start r" in ln] + [0])
    last_report = 0.0
    while True:
        for rid, (p, spec) in list(procs.items()):
            if p.poll() is not None:
                del procs[rid]
                log.write(f"{time.strftime('%H:%M:%S')} done {rid} rc={p.returncode}\n")
                log.flush()
        busy = max(len(procs), live_workers())
        if time.time() < t_end - args.tail and busy < args.jobs:
            runs = load_runs()
            spec = propose(rng, runs, n)
            n += 1
            nid += 1
            rid = f"r{nid:04d}"
            cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--id", rid, "--start", spec["start"],
                   "--seed", str(int(rng.integers(1, 10**6))), "--units", str(spec["units"]),
                   "--params", json.dumps(spec["params"])]
            procs[rid] = (subprocess.Popen(cmd, env=env, stdout=log, stderr=log), spec)
            log.write(f"{time.strftime('%H:%M:%S')} start {rid} {spec['start']} {spec['units']:g} "
                      f"{json.dumps(spec['params'])}\n")
            log.flush()
            continue
        if not procs and time.time() >= t_end - args.tail and not live_workers():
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
    r.add_argument("--start", default="llm32b_s12")
    r.add_argument("--seed", type=int, default=1)
    r.add_argument("--units", type=float, default=1e6)
    r.add_argument("--params", default="{}")
    r.add_argument("--max-seconds", type=float, default=1800.0)
    h = sub.add_parser("hunt")
    h.add_argument("--hours", type=float, default=2.5)
    h.add_argument("--jobs", type=int, default=5)
    h.add_argument("--seed", type=int, default=0)
    h.add_argument("--tail", type=float, default=0.0, help="stop launching this many seconds before the end")
    h.add_argument("--resume", action="store_true")
    sub.add_parser("report")
    c = sub.add_parser("certify")
    c.add_argument("--top", type=int, default=3)
    a = ap.parse_args()
    {"run": cmd_run, "hunt": cmd_hunt, "report": cmd_report, "certify": cmd_certify}[a.cmd](a)


if __name__ == "__main__":
    main()
