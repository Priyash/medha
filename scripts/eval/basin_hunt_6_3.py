"""Basin hunt for problem 6.3 (second autocorrelation inequality, LOWER bound): maximise
Q(a) = (2 sum c_k^2 + sum c_k c_{k+1}) / (3 sum c max c), c = a (*) a, over non-negative step heights a.

    python scripts/eval/basin_hunt_6_3.py run --id t1 --n 600 --start rand48 --seed 1 --units 3e6 --params '{}'
    python scripts/eval/basin_hunt_6_3.py drive --jobs 2          # run the specs in results/hunt63/queue.jsonl
    python scripts/eval/basin_hunt_6_3.py report                  # reflection-aware de-duplicated table -> NOTES.md
    python scripts/eval/basin_hunt_6_3.py push --in F.json --mult 2 --seconds 900 --out G.json   # one ladder rung

The 6.4(b) basin-hopping strategy (scripts/eval/basin_hunt2_64b.py) ported to a >= 0 and maximisation, on the budgeted
engine of scripts/eval/hunt63_engine.py (L-BFGS on log LSE_beta(r) - log N with a = x^2; units = evaluations x n / 600):
explore at n / DIV, re-polish every move from a LOW sharpness BETA_MIN over STAGES stages of ITERS iterations, refilling
cells below FILL x mean first; Metropolis acceptance at temperature TEMP on Q; population POP; every REFRESH rounds a full
polish of the best from FINE_BETA; the last COARSE_LEFT share of the units is a fine phase at n. Moves: orig (splice a
population member, reverse a FRAC-long segment with log-normal FRAC_JIT jitter), mirror (reverse the whole profile, then
a segment), gap (zero a segment), segscale (rescale a segment), roll (cyclic shift: move an end region to the other end).
Each run is converged at n and scored after one cheap doubling ("dbl"). Basins: 48-block profile correlation > 0.95, max
over both orientations (Q is reflection-invariant). Everything goes under results/hunt63/ (gitignored).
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hunt63_engine import BudgetSpent, Engine63, cell_resample, q_of  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "hunt63"
RUNS = OUT / "runs"
QUEUE = OUT / "queue.jsonl"
NOTES = OUT / "NOTES.md"
RECORD = ROOT / "data" / "constructions" / "6.3_medha_lbfgs_n126980_int.json"

DEFAULTS = {
    "POP": 2, "BETA_MIN": 30.0, "STAGES": 6, "ITERS": 800, "TEMP": 3e-5, "REFRESH": 5, "COARSE_LEFT": 0.274,
    "FRAC": 0.3, "FRAC_JIT": 0.5, "DIV": 2, "FINE_BETA": 3000.0, "FINE_STAGES": 9, "FILL": 0.01,
    "MOVES": {"orig": 0.5, "mirror": 0.5},
}


def heights_of(path):
    d = json.loads(Path(path).read_text())
    if isinstance(d, dict):
        d = d.get("heights", d.get("sequence"))
    if isinstance(d, list) and d and isinstance(d[0], dict):
        d = d[0]["list"]
    return np.asarray(d, dtype=np.float64)


def profile(a, k=48):
    a = np.asarray(a, dtype=np.float64)
    b = cell_resample(a / a.max(), k * max(1, -(-a.size // k)))
    return b.reshape(k, -1).mean(1)


def corr2(a, b):
    pa, pb = profile(a), profile(b)
    return float(max(np.corrcoef(pa, pb)[0, 1], np.corrcoef(pa[::-1], pb)[0, 1]))


def start_heights(name, seed, n):
    """rand<K>: random non-negative K-knot piecewise-linear; randsp<K>: the same plus an end spike; file:<path>
    (resampled to n); record (our certified n = 126,980 construction, resampled to n)."""
    if name == "record":
        return cell_resample(heights_of(RECORD), n)
    if name.startswith("file:"):
        return cell_resample(heights_of(ROOT / name[5:]), n)
    rng = np.random.default_rng(10_000 + seed)
    sp = name.startswith("randsp")
    k = int(name[6 if sp else 4:] or 48)
    knots = rng.uniform(0.0, 1.0, k)
    if sp:
        knots[-1] = rng.uniform(2.0, 5.0)
    x = np.interp(np.linspace(0, 1, n), np.linspace(0, 1, k), knots)
    return np.maximum(x + 0.05 * rng.standard_normal(n), 0.0) + 1e-3


# ----------------------------------------------------------------------------------------------------------- moves
def make_move(P):
    moves = P["MOVES"]
    names = list(moves)
    probs = np.array([moves[k] for k in names], dtype=float)
    probs /= probs.sum()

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
                y = np.concatenate([y[:cut], q[cut:] * (y[:cut].mean() / max(1e-30, q[:cut].mean()))])
        return y

    def reverse(y, rng):
        L = seglen(y, rng)
        i = int(rng.integers(0, y.size - L + 1))
        y[i:i + L] = y[i:i + L][::-1].copy()
        return y

    def move(y, pop, rng):
        kind = names[0] if len(names) == 1 else names[int(rng.choice(len(names), p=probs))]
        m = y.size
        if kind == "orig":
            return reverse(splice(y, pop, rng), rng)
        if kind == "mirror":
            return reverse(y[::-1].copy(), rng)
        if kind == "reverse":
            return reverse(y, rng)
        if kind == "gap":
            L = max(1, seglen(y, rng) // 3)
            i = int(rng.integers(0, m - L + 1))
            y[i:i + L] = 0.0
            return y
        if kind == "segscale":
            L = seglen(y, rng)
            i = int(rng.integers(0, m - L + 1))
            y[i:i + L] *= math.exp(0.4 * rng.standard_normal())
            return y
        if kind == "roll":
            sh = max(1, int(m * rng.uniform(0.02, 0.2))) * (1 if rng.random() < 0.5 else -1)
            return np.roll(y, sh)
        if kind == "noise":
            return y * np.exp(0.3 * rng.standard_normal(m))
        raise ValueError(kind)

    return move


def strategy(eng, rng, P):
    move = make_move(P)
    x, v = eng.best()
    units_fine = P["COARSE_LEFT"] * eng.units_left()
    div = int(P["DIV"])
    nexp = max(2, eng.n // div)
    x = cell_resample(x, nexp)
    x, v = eng.polish(x, beta_min=P["BETA_MIN"], stages=P["STAGES"], iters=P["ITERS"], fill=P["FILL"])
    fine = div == 1
    pop = [(x, v)]
    rounds = 0
    while True:
        rounds += 1
        if not fine and eng.units_left() < units_fine:
            b = max(pop, key=lambda t: t[1])[0]
            fx, fv = eng.polish(cell_resample(b, eng.n), beta_min=P["FINE_BETA"], stages=P["FINE_STAGES"], iters=400)
            pop = [(fx, fv)]
            fine = True
        par, v_par = (max(pop, key=lambda t: t[1]) if rng.random() < 0.5 else pop[int(rng.integers(0, len(pop)))])
        y = move(par.copy(), pop, rng)
        if not np.all(np.isfinite(y)) or not y.max() > 0:
            continue
        y, w = eng.polish(y, beta_min=P["BETA_MIN"], stages=P["STAGES"], iters=P["ITERS"], fill=P["FILL"])
        if w > v_par or rng.random() < math.exp(-(v_par - w) / P["TEMP"]):
            pop.append((y, w))
            pop.sort(key=lambda t: -t[1])
            pop = pop[:int(P["POP"])]
        if P["REFRESH"] and rounds % int(P["REFRESH"]) == 0:
            b, bv = pop[0]
            b, bv = eng.polish(b, beta_min=P["FINE_BETA"], stages=P["FINE_STAGES"], iters=400)
            pop[0] = (b, bv)


def converge(a, n, tol=1e-9, max_rounds=6, seed=0):
    eng = Engine63(cell_resample(a, n), seed=seed)
    x, v = eng.polish(eng.start, beta_min=3e3, beta_max=1e9, stages=14, iters=600)
    for _ in range(max_rounds):
        y, w = eng.polish(x, beta_min=1e5, beta_max=1e9, stages=6, iters=800)
        if w - v < tol:
            break
        x, v = y, w
    x, v = eng.best()
    return x, float(v), eng._used


def push(a, mult, units=float("inf"), seconds=float("inf"), bmin=3e3, cbeta=3e4, fill=0.002, kick=0.0, seed=0,
         log=None):
    """One ladder rung: repeat every height `mult` times, polish from bmin, then refill+kick restarts from cbeta (each
    kept only if it improves; the engine keeps the best point met)."""
    rng = np.random.default_rng(seed)
    eng = Engine63(np.repeat(a, mult), units, time.time() + seconds, seed=seed)
    t0 = time.time()
    try:
        b, bv = eng.polish(eng.start, beta_min=bmin, beta_max=1e9, stages=16, iters=500, fill=fill)
        if log:
            log(f"  rung polish Q={bv:.10f} t={time.time() - t0:.0f}s")
        cyc = 0
        while True:
            y = b * np.exp(kick * rng.standard_normal(b.size)) if kick else b
            y, w = eng.polish(y, beta_min=cbeta, beta_max=1e9, stages=10, iters=500, fill=fill)
            cyc += 1
            if log:
                log(f"  cycle {cyc} Q={w:.10f} best={max(w, bv):.10f} t={time.time() - t0:.0f}s")
            if w > bv:
                b, bv = y, w
    except BudgetSpent:
        pass
    x, v = eng.best()
    return x, float(v)


def cmd_run(args):
    P = json.loads(json.dumps(DEFAULTS))
    P.update(json.loads(args.params))
    t0 = time.time()
    a0 = start_heights(args.start, args.seed, args.n)
    eng = Engine63(a0, float(args.units), t0 + args.max_seconds, seed=args.seed)
    start_v = eng._start_q
    rng = np.random.default_rng(args.seed)
    error = ""
    try:
        strategy(eng, rng, P)
    except BudgetSpent:
        pass
    except Exception as e:  # noqa: BLE001
        error = f"{type(e).__name__}: {e}"[:300]
    x, v_search = eng.best()
    t_search = time.time() - t0
    if x.size != args.n:
        x = cell_resample(x, args.n)
    x, v, u_conv = converge(x, args.n, seed=args.seed)
    v2 = None
    if args.dbl_units > 0:
        _, v2 = push(x, 2, units=args.dbl_units, bmin=30.0, cbeta=3e3, seed=args.seed)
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
          f"(dbl {v2}) {rec['seconds']} s {error}", flush=True)


def cmd_push(args):
    a = heights_of(args.inp)
    if args.crop:
        nz = np.flatnonzero(a > 0)
        a = a[nz[0]: nz[-1] + 1]
    print(f"push {args.inp} n={a.size} Q={q_of(a):.10f} -> n={a.size * args.mult}", flush=True)
    x, v = push(a, args.mult, seconds=args.seconds, bmin=args.bmin, cbeta=args.cbeta, fill=args.fill,
                kick=args.kick, seed=args.seed, log=lambda s: print(s, flush=True))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"problem": "6.3", "heights": [float(t) for t in x], "score_float": v,
                                          "method": "basin_hunt_6_3 push " + json.dumps(vars(args))}))
    print(f"final n={x.size} Q={v:.10f} (float) -> {args.out}", flush=True)


# ----------------------------------------------------------------------------------------------------------- analysis
def load_runs(dirs=(RUNS,)):
    out = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            try:
                r = json.loads(p.read_text())
                out.append(r)
            except Exception:  # noqa: BLE001
                pass
    return out


def basins(runs, thr=0.95):
    runs = sorted(runs, key=lambda r: (-r["value"], r["id"]))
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
    runs = load_runs()
    rec = heights_of(RECORD)
    lines = ["<!-- STATUS -->", f"### STATUS ({time.strftime('%Y-%m-%d %H:%M')}, auto)", ""]
    units = sum(r.get("units_used", 0) + r.get("units_converge", 0) for r in runs)
    secs = sum(r.get("seconds", 0) for r in runs)
    lines.append(f"{len(runs)} runs ({units / 1e6:.0f} M units, {secs / 3600:.1f} CPU-h). Basins: reflection-aware "
                 f"48-block profile corr > 0.95, per n. 'corr rec' = that correlation with the n = 126,980 record.")
    lines.append("")
    arms = {}
    for r in runs:
        arms.setdefault((r["arm"], r["n"]), []).append(r)
    lines += ["| arm | n | runs | best | median | best dbl (2n) | mean s |", "|---|---|---|---|---|---|---|"]
    for (arm, n), rs in sorted(arms.items(), key=lambda t: -max(r["value"] for r in t[1])):
        vals = np.array([r["value"] for r in rs])
        dbl = [r["dbl_value"] for r in rs if r.get("dbl_value")]
        d = f"{max(dbl):.7f}" if dbl else "-"
        lines.append(f"| {arm} | {n} | {len(rs)} | {vals.max():.7f} | {np.median(vals):.7f} | {d} | "
                     f"{np.mean([r.get('seconds', 0) for r in rs]):.0f} |")
    lines += ["", "| # | n | Q | dbl (2n) | runs in basin | corr rec | id | arm | start | units |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for n in sorted({r["n"] for r in runs}):
        reps = basins([r for r in runs if r["n"] == n])
        for k, (r, _, mem) in enumerate(reps[:10]):
            d = f"{r['dbl_value']:.7f}" if r.get("dbl_value") else "-"
            lines.append(f"| {k + 1} | {n} | {r['value']:.10f} | {d} | {len(mem)} | {corr2(r['heights'], rec):.2f} | "
                         f"{r['id']} | {r['arm']} | {r['start'][:40]} | {r['units_budget'] / 1e6:g}M |")
    lines.append("<!-- /STATUS -->")
    block = "\n".join(lines)
    OUT.mkdir(parents=True, exist_ok=True)
    txt = NOTES.read_text() if NOTES.exists() else "# Basin hunt 6.3 -- notes\n\n<!-- STATUS -->\n<!-- /STATUS -->\n"
    if "<!-- STATUS -->" in txt:
        a, rest = txt.split("<!-- STATUS -->", 1)
        b = rest.split("<!-- /STATUS -->", 1)[1] if "<!-- /STATUS -->" in rest else ""
        txt = a + block + b
    else:
        txt += "\n" + block + "\n"
    NOTES.write_text(txt)
    if not quiet:
        print(block)


# ----------------------------------------------------------------------------------------------------------- driver
def cmd_drive(args):
    """Run the specs of queue.jsonl not yet started, at most --jobs at a time (1 while the 1-minute load is above
    --load); the queue may be appended to while this runs. 'best<n>' starts resolve at launch to the best run at n."""
    OUT.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    logp = OUT / "drive.log"
    logp.touch()
    log = logp.open("a")
    env = dict(os.environ, OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    started = {ln.split()[2] for ln in logp.read_text().splitlines() if " start " in ln}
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
        jobs = args.jobs
        if (OUT / "JOBS").exists():
            jobs = int((OUT / "JOBS").read_text().strip() or jobs)
        if os.getloadavg()[0] > args.load:
            jobs = min(jobs, 1)
        if todo and len(procs) < jobs and time.time() < t_end:
            s = dict(todo[0])
            if s["start"].startswith("best"):
                nb = int(s["start"][4:] or 600)
                pool = [r for r in load_runs() if r["n"] == nb]
                b = max(pool, key=lambda r: r["value"])
                s["start"] = f"file:{(RUNS / (b['id'] + '.json')).relative_to(ROOT)}"
            cmd = [sys.executable, str(Path(__file__).resolve()), "run", "--id", s["id"], "--n", str(s.get("n", 600)),
                   "--start", s["start"], "--seed", str(s["seed"]), "--units", str(s["units"]),
                   "--params", json.dumps(s.get("params", {})), "--arm", s.get("arm", "?"),
                   "--dbl-units", str(s.get("dbl_units", 3e5)), "--max-seconds", str(s.get("max_seconds", 7200))]
            procs[s["id"]] = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
            started.add(s["id"])
            log.write(f"{time.strftime('%H:%M:%S')} start {s['id']} {json.dumps(s)}\n")
            log.flush()
            idle_since = time.time()
            time.sleep(60)            # let the load average see the new process before launching another
            continue
        if procs or todo:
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
    r.add_argument("--units", type=float, default=3e6)
    r.add_argument("--params", default="{}")
    r.add_argument("--arm", default="?")
    r.add_argument("--dbl-units", type=float, default=3e5)
    r.add_argument("--max-seconds", type=float, default=7200.0)
    p = sub.add_parser("push")
    p.add_argument("--in", dest="inp", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--mult", type=int, default=2)
    p.add_argument("--seconds", type=float, default=900)
    p.add_argument("--bmin", type=float, default=3e3)
    p.add_argument("--cbeta", type=float, default=3e4)
    p.add_argument("--fill", type=float, default=0.002)
    p.add_argument("--kick", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--crop", action="store_true")
    d = sub.add_parser("drive")
    d.add_argument("--jobs", type=int, default=2)
    d.add_argument("--hours", type=float, default=4.0)
    d.add_argument("--linger", type=float, default=900.0)
    d.add_argument("--load", type=float, default=11.0)
    sub.add_parser("report")
    a = ap.parse_args()
    {"run": cmd_run, "drive": cmd_drive, "report": cmd_report, "push": cmd_push}[a.cmd](a)


if __name__ == "__main__":
    main()
