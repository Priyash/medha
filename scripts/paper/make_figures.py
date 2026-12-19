"""Figures, tables and statistics for Paper B ("Sketch and Fit"), rebuilt from the saved run outputs only.

    /tmp/medha-venv/bin/python scripts/paper/make_figures.py

Reads (read-only): results/{struct2,struct3,ablate64,pair14,small14,pilot2,proposal_study,headroom,failure_decomp,gaps}
and data/constructions/6.4b_*.json. Writes research/paper/figures/fig*.png (+ one .csv of the plotted data per
figure), research/paper/figures/stats.json, and research/paper/tables.md. No model calls; one CPU process; a few
seconds. Deterministic (the bootstrap uses a fixed generator seed).

Definitions used throughout (they are the loop's own, medha/discovery/grading.py):
- grade (6.4bs, structured mode) = minus the mean certified-score of the family fitted from scratch on 3 fixed seeds
  (bases 4400-4402, n = 600); higher is better. The seed family's grade is -1.4991747542.
- a child "beats the seed" when grade - seed_grade > noise floor (0.004 for 6.4bs); this reproduces the loop's own
  per-generation beat_seed counts (19 for struct2/L, 9 for struct3/L).
- gain over parent = grade(child) - grade(parent), valid children only (invalid children have grade -inf).
"""
from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import beta, fisher_exact  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
FIG = ROOT / "research" / "paper" / "figures"
TABLES = ROOT / "research" / "paper" / "tables.md"

NOISE_64 = 0.004          # 6.4bs structured benchmark noise floor (signed_autocorrelation_family.grade_noise)
NOISE_660 = 1.2           # 6.60 deterministic 800-step benchmark noise floor (grading.py)
BEST_PUBLISHED_64B = 1.4557
PRIOR_BEST_64B = 1.4581   # best bound before LLM-based search, as recorded in the run reports (prior_best)

# Categorical slots (validated reference palette, first three slots pass all-pairs CVD checks).
C_LLM, C_RANDOM, C_CONTROL = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"

STRUCT_RUNS = [  # label, arm, seed, run dir
    ("Qwen3-14B, seed 1", "llm", 1, "struct2/L"),
    ("Qwen3-14B, seed 2", "llm", 2, "struct3/L"),
    ("seed-only control, seed 1", "control", 1, "struct2/S"),
    ("seed-only control, seed 2", "control", 2, "struct3/S"),
    ("random families (no LLM)", "random", 1, "ablate64/R"),
]


# ---------------------------------------------------------------- helpers
def jload(p: Path):
    with open(p) as f:
        return json.load(f)


def jsonl(p: Path) -> list[dict]:
    with open(p) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(name: str, header: list[str], rows: list) -> None:
    with open(FIG / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def style() -> None:
    plt.rcParams.update({
        "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
        "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 2.0,
        "savefig.dpi": 200, "savefig.bbox": "tight", "figure.facecolor": "white",
    })


def finite(x) -> bool:
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def children(state: dict) -> list[dict]:
    """Proposals of the run (LLM edits, control reruns, random families): everything but seeds and migrants."""
    return [p for p in state["programs"] if p["patch"] in ("full", "diff")]


def clopper_pearson(k: int, n: int, a: float = 0.05) -> tuple[float, float]:
    lo = 0.0 if k == 0 else beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def boot_ci(x, stat=np.mean, n=10000, seed=0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    x = np.asarray(x, float)
    s = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


# ---------------------------------------------------------------- 6.4b structured runs
def load_struct() -> list[dict]:
    runs = []
    for label, arm, seed, d in STRUCT_RUNS:
        st = jload(RES / d / "state.json")
        rep = jload(RES / d / "report.json")
        byid = {p["id"]: p for p in st["programs"]}
        kids = children(st)
        sg = st["seed_grade"]
        rows = []
        for p in kids:
            par = byid.get(p["parent"])
            ok = finite(p["fitness"])
            gp = p["fitness"] - par["fitness"] if ok and par is not None and finite(par["fitness"]) else None
            rows.append(dict(id=p["id"], parent=p["parent"], generation=p["generation"] + 1, valid=ok,
                             grade=p["fitness"] if ok else None, gain_parent=gp,
                             gain_seed=p["fitness"] - sg if ok else None))
        runs.append(dict(label=label, arm=arm, seed=seed, dir=d, state=st, report=rep, byid=byid, kids=rows,
                         seed_grade=sg, seconds=rep["seconds"], G=st["generation"]))
    return runs


def lineage_root(run: dict, pid) -> object:
    """The first-generation ancestor (a direct child of a seed program) of a program."""
    byid = run["byid"]
    p = byid[pid]
    while p["parent"] is not None and byid[p["parent"]]["patch"] not in ("seed",):
        p = byid[p["parent"]]
    return p["id"]


def fig1_trajectories(runs: list[dict]) -> dict:
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.2, 3.5))
    rows = []
    finals = {}
    for r in runs:
        G, secs = r["G"], r["seconds"]
        allp = r["state"]["programs"]
        xs, gains, vals = [], [], []
        for h in r["state"]["history"]:
            g = h["generation"]
            best = max(p["fitness"] for p in allp if p["generation"] + 1 <= g and finite(p["fitness"]))
            minutes = g / G * secs / 60.0
            xs.append(minutes)
            gains.append(best - r["seed_grade"])
            vals.append(h["best"])
            rows.append([r["label"], r["arm"], r["seed"], g, round(minutes, 2), h["llm_calls"], best,
                         best - r["seed_grade"], h["best"]])
        xs, gains, vals = [0.0] + xs, [0.0] + gains, [None] + vals
        finals[r["label"]] = dict(gain=gains[-1], value=vals[-1], generations=G, minutes=secs / 60)
        col = {"llm": C_LLM, "control": C_CONTROL, "random": C_RANDOM}[r["arm"]]
        ls = "--" if r["seed"] == 2 else "-"
        a.step(xs, gains, where="post", color=col, ls=ls, label=r["label"])
        b.step(xs[1:], vals[1:], where="post", color=col, ls=ls, label=r["label"])
    a.axhspan(-NOISE_64, NOISE_64, color=GRID, alpha=0.9, lw=0)
    a.axhline(NOISE_64, color=MUTED, lw=0.8, ls=":")
    a.text(1, NOISE_64 + 0.0004, "noise floor 0.004", color=MUTED, fontsize=7.5, va="bottom")
    a.set_xlabel("wall-clock (minutes, approx.)")
    a.set_ylabel("best grade − seed-family grade")
    a.set_title("(a) best family grade (3 fixed seeds, n = 600)")
    a.set_ylim(-0.002, 0.014)
    a.text(45, 0.0007, "control (both seeds) and random families: no family beats the seed", fontsize=7.5,
           color=MUTED, ha="center")
    b.text(45, 1.4950, "control and random families: 1.495733 (identical)", fontsize=7.5, color=MUTED,
           ha="center", va="top")
    b.set_xlabel("wall-clock (minutes, approx.)")
    b.set_ylabel("best fitted value (lower is better)")
    b.set_title("(b) best construction found by the run")
    b.legend(loc="center right", frameon=False)
    fig.suptitle("6.4(b), structured families from the 64-knot seed family (grade −1.4992), 90 min per arm",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(FIG / "fig1_trajectories_64b.png")
    plt.close(fig)
    write_csv("fig1_trajectories_64b.csv", ["run", "arm", "seed", "generation", "minutes_approx", "proposals",
                                             "best_grade", "best_gain_over_seed", "best_value"], rows)
    return finals


def fig2_gains(runs: list[dict]) -> dict:
    groups = {"Qwen3-14B (seeds 1+2)": [r for r in runs if r["arm"] == "llm"],
              "random families": [r for r in runs if r["arm"] == "random"],
              "seed-only control (seeds 1+2)": [r for r in runs if r["arm"] == "control"]}
    cols = [C_LLM, C_RANDOM, C_CONTROL]
    lo, hi, bw = -0.10, 0.04, 0.0025
    bins = np.arange(lo - bw / 2, hi + bw, bw)  # 0 sits mid-bin
    fig, axes = plt.subplots(3, 1, figsize=(6.4, 5.0), sharex=True)
    rows, summary = [], {}
    for ax, (name, rs), col in zip(axes, groups.items(), cols):
        g = []
        for r in rs:
            for k in r["kids"]:
                rows.append([name, r["dir"], k["id"], k["parent"], k["valid"], k["grade"], k["gain_parent"],
                             k["gain_seed"]])
                if k["gain_parent"] is not None:
                    g.append(k["gain_parent"])
        g = np.array(g)
        n_all = sum(len(r["kids"]) for r in rs)
        below = int((g < lo).sum())
        ax.hist(np.clip(g, lo + 1e-9, hi - 1e-9), bins=bins, color=col, edgecolor="white", linewidth=0.6)
        ax.axvline(0, color=MUTED, lw=0.8)
        ax.axvline(NOISE_64, color=INK, lw=1.0, ls=":")
        beat = int((g > NOISE_64).sum())
        ax.set_title(f"{name}: {len(g)} valid of {n_all} children; {beat} beat their parent by > 0.004;"
                     f" {below} below {lo} (piled at left edge)", fontsize=8.5, loc="left")
        ax.set_ylabel("children")
        summary[name] = dict(valid=len(g), children=n_all, beat_parent_noise=beat,
                             beat_parent_strict=int((g > 0).sum()), mean_gain=float(g.mean()),
                             median_gain=float(np.median(g)))
    axes[0].text(NOISE_64 + 0.001, axes[0].get_ylim()[1] * 0.85, "noise floor", fontsize=7.5, color=INK)
    axes[-1].set_xlabel("grade(child) − grade(parent)")
    fig.suptitle("6.4(b): children's grade change over their parent", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig2_gain_over_parent_64b.png")
    plt.close(fig)
    write_csv("fig2_gain_over_parent_64b.csv", ["group", "run", "program", "parent", "valid", "grade",
                                                 "gain_over_parent", "gain_over_seed"], rows)
    return summary


def parse_polish_log(p: Path) -> list[tuple[int, float]]:
    out = []
    for line in open(p):
        m = re.match(r"\s*cycle (\d+) R=([0-9.]+)", line)
        if m:
            out.append((int(m.group(1)), float(m.group(2))))
    return out


def fig3_gap() -> dict:
    cert = {s: jload(ROOT / "data" / "constructions" / f"6.4b_medha_llm_hybrid{s}_n1200.json")
            for s in ("", "_s2")}
    entries = [  # label, value, kind, source
        ("classical L-BFGS from scratch (n = 800)", jload(RES / "gaps/64b_scratch.json")["R_b_float"], "float",
         "results/gaps/64b_scratch.json"),
        ("polish from control's structure (both seeds)", jload(RES / "struct2/hybrid_control_64b.json")["R_b_float"],
         "float", "results/struct2/hybrid_control_64b.json"),
        ("polish from 14B structure, seed 1", float(cert[""]["certified_upper_bound_b"]), "certified",
         "data/constructions/6.4b_medha_llm_hybrid_n1200.json"),
        ("polish from 14B structure, seed 2", float(cert["_s2"]["certified_upper_bound_b"]), "certified",
         "data/constructions/6.4b_medha_llm_hybrid_s2_n1200.json"),
        ("best published [1]", BEST_PUBLISHED_64B, "literature", "[1]"),
    ]
    ctrl2 = jload(RES / "struct3/hybrid_S.json")["R_b_float"]
    assert abs(ctrl2 - entries[1][1]) < 1e-12, "control polish differs between seeds"
    scratch = entries[0][1]
    gap0 = scratch - BEST_PUBLISHED_64B
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.6, 3.4), gridspec_kw=dict(width_ratios=[1.15, 1]))
    cols = [MUTED, C_CONTROL, C_LLM, C_LLM, INK]
    ys = np.arange(len(entries))[::-1]
    rows = []
    for y, (lab, v, kind, src), col in zip(ys, entries, cols):
        a.plot([BEST_PUBLISHED_64B, v], [y, y], color=GRID, lw=6, solid_capstyle="round")
        a.plot(v, y, "o", ms=8, color=col, mec="white", mew=1.5)
        closed = (scratch - v) / gap0 if lab != entries[0][0] else 0.0
        txt = f"{v:.6f}" + ("" if kind == "literature" else f"  ({100 * closed:+.0f}% of gap)")
        a.text(v + 0.00008, y + 0.22, txt, fontsize=7.5, color=INK)
        rows.append([lab, f"{v:.10f}", kind, f"{100 * closed:.1f}", src])
    a.axvline(PRIOR_BEST_64B, color=MUTED, lw=0.8, ls=":")
    a.text(PRIOR_BEST_64B, len(entries) - 0.45, "best before LLM search 1.4581", fontsize=7, color=MUTED,
           ha="center")
    a.set_yticks(ys, [e[0] for e in entries], fontsize=8)
    a.set_xlim(1.4552, 1.4612)
    a.set_ylim(-0.6, len(entries) - 0.2)
    a.set_xlabel("upper bound on C′ (lower is better)")
    a.set_title("(a) final values; % = share of the scratch-to-published gap closed", fontsize=9)
    a.grid(axis="y", visible=False)
    logs = [("from scratch (n = 800)", "gaps/64b.log", MUTED, "-"),
            ("from control structure", "struct2/hybrid_control.log", C_CONTROL, "-"),
            ("from 14B structure, seed 1", "struct2/hybrid.log", C_LLM, "-"),
            ("from 14B structure, seed 2", "struct3/hybrid_L.log", C_LLM, "--")]
    for lab, f, col, ls in logs:
        tr = parse_polish_log(RES / f)
        b.plot([c for c, _ in tr], [v for _, v in tr], color=col, ls=ls, label=lab)
        rows += [[f"trajectory: {lab}", f"{v:.10f}", "float", "", f"results/{f} cycle {c}"] for c, v in tr]
    b.axhline(BEST_PUBLISHED_64B, color=INK, lw=0.8, ls=":")
    b.text(5, BEST_PUBLISHED_64B + 0.00005, "best published 1.4557", fontsize=7.5)
    b.set_ylim(1.4552, 1.4635)
    b.set_xlabel("restart cycle (identical optimiser settings, 400 cycles)")
    b.set_ylabel("best value so far")
    b.set_title("(b) the same classical polish from each starting structure", fontsize=9)
    b.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIG / "fig3_gap_closure_64b.png")
    plt.close(fig)
    write_csv("fig3_gap_closure_64b.csv", ["entry", "value", "kind", "pct_gap_closed_vs_scratch", "source"], rows)
    return {e[0]: dict(value=e[1], kind=e[2], gap_to_published=e[1] - BEST_PUBLISHED_64B,
                       pct_gap_closed_vs_scratch=100 * (scratch - e[1]) / gap0) for e in entries}


# ---------------------------------------------------------------- 6.60 headroom
STRUCT_NAMES = {"conflict2": "steepest tabu", "tabu": "penalty tabu", "mb": "ruin-and-recreate",
                "multistart": "multistart", "sa": "simulated annealing", "ils": "iterated local search",
                "osc": "strategic oscillation", "plateau": "plateau LS (old seed)"}


def fig4_headroom() -> dict:
    H = RES / "headroom"
    paired = jload(H / "paired.json")
    sgr = {int(k): v for k, v in paired["seed_grades"].items()}
    official = sgr[6600]
    muts = jsonl(H / "mutations.jsonl")
    grid = jsonl(H / "grid.jsonl")
    sel = [m["grade"] - official for m in muts] + [g["grade"] - official for g in grid]
    # fresh-seed paired gains (seed sets 11600, 15600, 19600; 6600 is the official/selection set)
    by = {}
    for f in ("top5_b11600", "top5_b15600", "confirm_b19600", "structural_b11600", "structural_b15600",
              "structural_official"):
        for r in jsonl(H / f"{f}.jsonl"):
            if r["pid"] != "seed_tabu":
                by.setdefault(r["pid"], {})[r["base"]] = r["grade"] - sgr[r["base"]]
    step0 = jload(RES / "failure_decomp/step0.json")
    hand = {k: v["gain"] for k, v in step0.items() if isinstance(v, dict) and "gain" in v}
    groups = []
    for pid in sorted([p for p in by if p.startswith("mut")]):
        groups.append(("retuning " + pid.replace("mut0_", "#"), "retune", by[pid]))
    for pid in ("conflict2", "tabu", "mb", "multistart", "ils", "osc", "sa", "plateau"):
        groups.append((STRUCT_NAMES[pid], "method", by[pid]))
    for pid, d in paired.items():
        if pid.startswith("mut") and pid in by:
            by[pid][6600] = d["diff_vs_seed"]["6600"]  # official = selection set (winner's curse)
    for k, g in hand.items():
        groups.append(("idea: " + k, "idea", {6600: g["official"], 11600: g["fresh"]}))

    fig, (a, b) = plt.subplots(1, 2, figsize=(10.0, 4.2), gridspec_kw=dict(width_ratios=[1, 2.3]))
    a.hist(sel, bins=np.arange(-14, 6.01, 0.5), color=C_RANDOM, edgecolor="white", linewidth=0.6)
    for x in (-NOISE_660, NOISE_660):
        a.axvline(x, color=INK, lw=0.9, ls=":")
    a.set_xlabel("grade − seed grade, official seed set")
    a.set_ylabel("programs")
    a.set_title(f"(a) {len(muts)} random retunings + {len(grid)}-point grid\n(selection set: biased upward)",
                fontsize=9)
    rows = [["selection-set", f"retune/grid {i}", 6600, round(v, 4)] for i, v in enumerate(sel)]
    ylo = -12.5
    b.axhspan(-NOISE_660, NOISE_660, color=GRID, lw=0)
    b.axhline(0, color=MUTED, lw=0.8)
    stats = {}
    colmap = {"retune": C_RANDOM, "method": C_LLM, "idea": C_CONTROL}
    for i, (lab, kind, d) in enumerate(groups):
        fresh = [v for k, v in d.items() if k != 6600]
        off = d.get(6600)
        col = colmap[kind]
        for v in fresh:
            b.plot(i, max(v, ylo), "o", ms=5, color=col, mec="white", mew=0.8, alpha=0.9)
        if off is not None:
            b.plot(i, max(off, ylo), "o", ms=5, mfc="none", mec=col, mew=1.0)
        if fresh:
            b.plot([i - 0.3, i + 0.3], [max(np.mean(fresh), ylo)] * 2, color=INK, lw=1.6)
        lowest = min([v for v in fresh] + ([off] if off is not None else []))
        if lowest < ylo:
            b.annotate(f"{lowest:.0f}", (i, ylo), xytext=(0, 6), textcoords="offset points", fontsize=6.5,
                       ha="center", color=MUTED)
        stats[lab] = dict(kind=kind, fresh=fresh, fresh_mean=float(np.mean(fresh)) if fresh else None,
                          official=off)
        rows += [[kind, lab, k, round(v, 4)] for k, v in sorted(d.items())]
    b.set_xticks(range(len(groups)), [g[0] for g in groups], rotation=60, ha="right", fontsize=7)
    b.set_ylim(ylo - 0.5, 5)
    b.set_ylabel("paired grade − seed grade")
    b.text(len(groups) - 0.5, NOISE_660 + 0.15, "noise floor ±1.2", ha="right", fontsize=7.5, color=MUTED)
    b.set_title("(b) filled: fresh seed sets (bar = mean); hollow: official set; "
                "orange retunings, blue other methods, green hand-written ideas", fontsize=8.5)
    fig.suptitle("Problem G (6.60): headroom above the tabu seed under deterministic 800-step grading", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "fig4_headroom_660.png")
    plt.close(fig)
    write_csv("fig4_headroom_660.csv", ["kind", "program", "seed_set_base", "grade_minus_seed"], rows)
    top5 = [v for lab, s in stats.items() if s["kind"] == "retune" for v in s["fresh"]]
    return dict(selection_set_n=len(sel), selection_set_above_noise=int(sum(v > NOISE_660 for v in sel)),
                selection_set_max=max(sel), top5_fresh_mean=float(np.mean(top5)),
                top5_fresh_mean_ci95=boot_ci(top5), top5_fresh_n=len(top5),
                best_fresh_mean=max(s["fresh_mean"] for s in stats.values() if s["fresh_mean"] is not None),
                methods_fresh_means={k: s["fresh_mean"] for k, s in stats.items() if s["kind"] == "method"},
                methods_official={k: s["official"] for k, s in stats.items() if s["kind"] == "method"},
                ideas={k: (s["official"], s["fresh"]) for k, s in stats.items() if s["kind"] == "idea"},
                any_fresh_mean_above_noise=any(s["fresh_mean"] is not None and s["fresh_mean"] > NOISE_660
                                               for s in stats.values()))


# ---------------------------------------------------------------- tables
def run_quality(d: str, noise: float | None) -> dict:
    st, rep = jload(RES / d / "state.json"), jload(RES / d / "report.json")
    pq = rep["proposal_quality"]
    byid = {p["id"]: p for p in st["programs"]}
    kids = children(st)
    valid = [p for p in kids if finite(p["fitness"])]
    gp = [p["fitness"] - byid[p["parent"]]["fitness"] for p in valid
          if p["parent"] in byid and finite(byid[p["parent"]]["fitness"])]
    sg = st["seed_grade"]
    return dict(proposals=len(kids), valid_pct=100 * len(valid) / len(kids),
                near_pct=100 * pq["near_duplicates"]["share"],
                beat_parent_pct=100 * sum(g > 0 for g in gp) / len(kids),
                beat_parent_noise_pct=(100 * sum(g > noise for g in gp) / len(kids)) if noise else None,
                best_gain=max(p["fitness"] for p in valid) - sg if valid else None,
                beat_seed=sum(p["fitness"] - sg > noise for p in valid) if noise else None)


def table_proposals() -> tuple[str, dict]:
    S = jload(RES / "proposal_study/summary.json")
    seedm = S["seed_policy"]["mean_on_eval_seeds"]
    lines = ["| model / arm | problem, grading | proposals | valid | near-copies | beat parent (strict / > noise) "
             "| best gain over seed (noise floor) |", "|---|---|---|---|---|---|---|"]
    out = {}
    for arm, a in S["arms"].items():
        gain = a["max_size"] - seedm
        lines.append(f"| Qwen3-8B, study arm {arm} ({a['about']}) | G, n = 12, 2 fixed seeds × 30 s | {a['n']} | "
                     f"{a['valid_pct']}% | {a['near_dup_pct']}% | — / 0% | {gain:+.1f} set size (seed {seedm}; "
                     f"seed itself reaches 32 on 5 of 6 seeds) |")
        out[f"8B-{arm}"] = a
    specs = [("Qwen3-8B, 1 h loop pilot", "pilot2/L_s1", "G, timed 4-case benchmark", None, ""),
             ("Qwen3-14B `--small-model`, 25 min pilot", "small14/L14_s1", "G, timed 9-case benchmark", 1.0,
              "; fresh-seed re-grade: +0.04 / +0.03 / +1.04, mean +0.37"),
             ("Qwen3-14B, registered 2 h", "pair14/L14", "G, deterministic 800-step, 9 cases", NOISE_660, ""),
             ("Qwen3-14B structured, seed 1", "struct2/L", "C(b) families, 3 fixed seeds", NOISE_64, ""),
             ("Qwen3-14B structured, seed 2", "struct3/L", "C(b) families, 3 fixed seeds", NOISE_64, ""),
             ("random families (no LLM)", "ablate64/R", "C(b) families, 3 fixed seeds", NOISE_64, "")]
    for name, d, prob, noise, extra in specs:
        q = run_quality(d, noise)
        out[name] = q
        bn = f"{q['beat_parent_noise_pct']:.0f}%" if q["beat_parent_noise_pct"] is not None else "n/a"
        nf = f"{noise:g}" if noise else "uncalibrated"
        g = f"{q['best_gain']:+.4g}" if q["best_gain"] is not None else "—"
        lines.append(f"| {name} (`results/{d}`) | {prob} | {q['proposals']} | {q['valid_pct']:.0f}% | "
                     f"{q['near_pct']:.0f}% | {q['beat_parent_pct']:.0f}% / {bn} | {g} ({nf}){extra} |")
    return "\n".join(lines), out


def table_failure() -> tuple[str, dict]:
    F = RES / "failure_decomp"
    summ = jload(F / "summary.json")
    ide = summ["ideation"]
    imp = jload(F / "implementation.json")
    sel = jload(F / "selection.json")
    step0 = jload(F / "step0.json")
    ek = imp["early_kick"]
    ek_refused = sum("near-duplicate" in e["reason"] for e in ek)
    lns = imp["lns_cluster"]
    lns_graded = [e for e in lns if e.get("grades")]
    lns_eq_seed = sum(abs(e["grades"]["official"]["grade"] - step0["seed"]["official"]["grade"]) < 1e-9
                      and abs(e["grades"]["fresh"]["grade"] - step0["seed"]["fresh"]["grade"]) < 1e-9
                      for e in lns_graded)
    lns_syntax = sum("SyntaxError" in e["reason"] for e in lns)
    first = sum(t["rank_at_insert"] == 0 for t in sel["trials"])
    picked_g1 = sum(t["picks_per_gen"][0] >= 1 for t in sel["trials"])
    ideas = {k: v["gain"] for k, v in step0.items() if isinstance(v, dict) and "gain" in v}
    both = [k for k, g in ideas.items() if g["official"] > NOISE_660 and g["fresh"] > NOISE_660]
    best_idea = max(ideas, key=lambda k: ideas[k]["fresh"])
    n_id = ide["samples"]
    lines = ["| stage | test (Qwen3-14B, Problem G, the loop's own prompts) | result |", "|---|---|---|",
             f"| step 0: is there a better program? | {len(ideas)} hand-written variants, paired on the official "
             f"and one fresh seed set (noise floor {NOISE_660}) | {len(both)}/{len(ideas)} clear the floor on both "
             f"sets; best fresh {best_idea} {ideas[best_idea]['official']:+.2f} official / "
             f"{ideas[best_idea]['fresh']:+.2f} fresh |",
             f"| ideation | {n_id} samples × 5 ideas | {ide['noticed_STUCK_800_ge_800_step_budget_ruin_never_fires']}"
             f"/{n_id} name the seed's real flaw (STUCK = 800 never fires in 800 steps); "
             f"{ide['reset_to_best_plus_perturb_LNS_like']}/{n_id} a related destroy-and-repair idea; "
             f"{ide['tie_break_by_block_gain_in_swaps']}/{n_id} a swap tie-break; "
             f"{ide['adaptive_or_wider_SAMPLE']}/{n_id} a wider sample |",
             f"| implementation (one-line fix given) | {len(ek)} attempts at `early_kick` | {len(ek)}/{len(ek)} "
             f"correct; {ek_refused}/{len(ek)} refused by the text near-duplicate filter (similarity 0.9982 ≥ "
             f"0.995) before grading |",
             f"| implementation (multi-part idea) | {len(lns)} attempts at `lns_cluster` | 0/{len(lns)} useful: "
             f"{lns_eq_seed} graded exactly the seed (trigger left dead), {lns_syntax} SyntaxError |",
             f"| selection | known-better `{sel['program']}` (official +{sel['grade'] - sel['seed_grade']:.2f}) "
             f"inserted into the registered 14B archive ({sel['archive_size']} programs), PUCT simulated "
             f"{len(sel['trials'])}× | ranked first at insertion {first}/{len(sel['trials'])}; expanded in the "
             f"first generation {picked_g1}/{len(sel['trials'])} |"]
    return "\n".join(lines), dict(ideas=ideas, ek_refused=ek_refused, lns_eq_seed=lns_eq_seed, first=first,
                                  picked_g1=picked_g1)


# ---------------------------------------------------------------- statistics (6.4b)
def stats_64b(runs: list[dict], gains: dict) -> dict:
    def count(arm, seed=None):
        k = n = 0
        roots = set()
        for r in runs:
            if r["arm"] == arm and (seed is None or r["seed"] == seed):
                n += len(r["kids"])
                for c in r["kids"]:
                    if c["gain_seed"] is not None and c["gain_seed"] > NOISE_64:
                        k += 1
                        roots.add((r["dir"], lineage_root(r, c["id"])))
        return k, n, len(roots)

    out = {"noise_floor": NOISE_64, "criterion": "grade - seed_grade > 0.004 (loop's beat_seed)"}
    llm = count("llm")
    s1, s2 = count("llm", 1), count("llm", 2)
    ctrl, rnd = count("control"), count("random")
    roots_all = {r["seed"]: len({lineage_root(r, c["id"]) for c in r["kids"]}) for r in runs if r["arm"] == "llm"}
    out["counts"] = {"llm_first_gen_lineages_total": roots_all,
                     "llm_seed1": s1[:2], "llm_seed2": s2[:2], "llm_pooled": llm[:2], "control_pooled": ctrl[:2],
                     "random": rnd[:2], "llm_distinct_first_gen_lineages": {"seed1": s1[2], "seed2": s2[2]}}
    strict = {r["dir"]: sum(c["gain_seed"] is not None and c["gain_seed"] > 0 for c in r["kids"]) for r in runs}
    out["counts"]["strict_gain_gt_0"] = strict
    tests = {}
    for name, (a, b) in {"llm_pooled_vs_control": (llm, ctrl), "llm_pooled_vs_random": (llm, rnd),
                         "llm_seed1_vs_control": (s1, ctrl), "llm_seed2_vs_control": (s2, ctrl),
                         "llm_seed1_vs_random": (s1, rnd), "llm_seed2_vs_random": (s2, rnd),
                         "llm_pooled_vs_control_plus_random": (llm, (ctrl[0] + rnd[0], ctrl[1] + rnd[1]))}.items():
        tab = [[a[0], a[1] - a[0]], [b[0], b[1] - b[0]]]
        tests[name] = dict(table=tab, p_one_sided=float(fisher_exact(tab, alternative="greater")[1]))
    # run-level (each run is one independent unit): runs with >= 1 child beating the seed
    run_tab = [[2, 0], [0, 3]]
    tests["run_level_llm_vs_nonllm"] = dict(table=run_tab, p_one_sided=float(fisher_exact(run_tab,
                                                                                         alternative="greater")[1]))
    # lineage-level: distinct first-generation lineages containing a seed-beating child
    out["tests"] = tests
    out["share_beating_seed_ci95_clopper_pearson"] = {
        "llm_pooled": clopper_pearson(*llm[:2]), "control_pooled": clopper_pearson(*ctrl[:2]),
        "random": clopper_pearson(*rnd[:2])}
    # bootstrap: mean gain over parent among valid children, LLM vs random
    gl = [c["gain_parent"] for r in runs if r["arm"] == "llm" for c in r["kids"] if c["gain_parent"] is not None]
    gr = [c["gain_parent"] for r in runs if r["arm"] == "random" for c in r["kids"] if c["gain_parent"] is not None]
    rng = np.random.default_rng(1)
    gl_a, gr_a = np.array(gl), np.array(gr)
    diffs = [gl_a[rng.integers(0, len(gl_a), len(gl_a))].mean() - gr_a[rng.integers(0, len(gr_a), len(gr_a))].mean()
             for _ in range(10000)]
    out["mean_gain_over_parent"] = {"llm": float(gl_a.mean()), "llm_ci95": boot_ci(gl),
                                    "random": float(gr_a.mean()), "random_ci95": boot_ci(gr),
                                    "difference_llm_minus_random_ci95": (float(np.percentile(diffs, 2.5)),
                                                                         float(np.percentile(diffs, 97.5)))}
    out["best_gain_over_seed"] = {r["label"]: max((c["gain_seed"] for c in r["kids"] if c["gain_seed"] is not None),
                                                  default=None) for r in runs}
    out["note_best_gain"] = ("no bootstrap CI for the best gain: the max of a resample cannot exceed the observed max, "
                             "so the interval is degenerate; the two independent seeds are reported instead")
    out["note_control"] = ("a seed-only child in structured mode is the seed family refitted on the same 3 fixed "
                           "grading seeds, so its grade equals the seed's by construction (0/1020 is structural); "
                           "the random-family arm is the informative comparator")
    return out


# ---------------------------------------------------------------- main
def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    style()
    runs = load_struct()
    finals = fig1_trajectories(runs)
    gains = fig2_gains(runs)
    gap = fig3_gap()
    head = fig4_headroom()
    t5, prop = table_proposals()
    t6, fail = table_failure()
    st = stats_64b(runs, gains)
    allstats = dict(trajectories=finals, gain_over_parent=gains, gap=gap, headroom=head, failure=fail, stats_64b=st,
                    wall_seconds={r["label"]: r["seconds"] for r in runs})
    with open(FIG / "stats.json", "w") as f:
        json.dump(allstats, f, indent=1, default=float)

    T = st["tests"]
    c = st["counts"]
    mg = st["mean_gain_over_parent"]
    cp = st["share_beating_seed_ci95_clopper_pearson"]
    fmt_p = lambda p: f"{p:.2g}"  # noqa: E731
    run_lines = "\n".join(
        f"| {r['label']} | `results/{r['dir']}` | {r['seed']} | {r['G']} | {r['seconds'] / 60:.0f} | "
        f"{sum(k['valid'] for k in r['kids'])}/{len(r['kids'])} | "
        f"{sum(k['gain_seed'] is not None and k['gain_seed'] > NOISE_64 for k in r['kids'])} | "
        f"{st['best_gain_over_seed'][r['label']]:+.5f} | {finals[r['label']]['value']:.6f} |" for r in runs)
    gap_lines = "\n".join(f"| {k} | {v['value']:.10f} | {v['kind']} | {v['gap_to_published']:+.6f} | "
                          f"{v['pct_gap_closed_vs_scratch']:.1f}% |" for k, v in gap.items())
    meth = "\n".join(f"| {k} | {'—' if v is None else f'{v:+.2f}'} | "
                     f"{'—' if head['methods_official'][k] is None else format(head['methods_official'][k], '+.2f')} |"
                     for k, v in head["methods_fresh_means"].items())
    md = f"""# Paper B: tables and statistics

*Generated by `scripts/paper/make_figures.py` from the saved run outputs; do not edit by hand. Figures:
`research/paper/figures/fig1-4*.png` (each with a `.csv` of the plotted data); all numbers: `figures/stats.json`.*

## Table R1. The 6.4(b) structured-family runs (Problem C(b), seed family grade −1.4991748, noise floor {NOISE_64})

| run | dir | seed | generations | minutes | valid children | beat seed (> 0.004) | best gain over seed | best fitted value |
|---|---|---|---|---|---|---|---|---|
{run_lines}

Children beating the seed counted strictly (gain > 0): {c['strict_gain_gt_0']}. The seed-1 LLM run has 27 strict
and 19 beyond-noise; the loop's own counter uses the noise floor.

## Table R2. Gap closure on 6.4(b) (Figure 3)

| construction | value | kind | gap to 1.4557 | share of the scratch gap closed |
|---|---|---|---|---|
{gap_lines}

Polish settings are identical across starts (`lbfgs_6_4.py --variant b`, 400 restart cycles, seed 0); the scratch
run uses n = 800 at mult 1, the polishes start at n = 400 and finish at n = 1200 (mult 2).

## Table R3. Proposal quality across models and arms

Valid, near-copy and beat-parent shares are per proposal. Near-copies use the loop's text filter (similarity ≥ 0.995).
"Strict" beat-parent counts any grade increase; "> noise" requires the benchmark's noise floor.

{t5}

## Table R4. Failure decomposition (Problem G, Qwen3-14B)

{t6}

## Table R5. Headroom on Problem G (Figure 4)

Selection-set retunings: {head['selection_set_n']} programs, {head['selection_set_above_noise']} above +1.2 on the
official seeds (max {head['selection_set_max']:+.2f}). Their top 5, re-graded on fresh seed sets
({head['top5_fresh_n']} paired differences): mean {head['top5_fresh_mean']:+.2f} (bootstrap 95% CI
{head['top5_fresh_mean_ci95'][0]:+.2f} to {head['top5_fresh_mean_ci95'][1]:+.2f}); best per-program fresh mean
{head['best_fresh_mean']:+.2f} (retuning #022: one program, three fresh sets, about 1.4 noise floors). No alternative
method or hand-written idea has a positive fresh-seed mean beyond the floor.

| alternative method | fresh-seed mean (paired) | official seed set |
|---|---|---|
{meth}

## Statistics (6.4(b))

Criterion: a child beats the seed when its grade exceeds the seed family's by more than the noise floor {NOISE_64}.
Seeds: LLM arms seeds 1 and 2; control seeds 1 and 2; random-family arm seed 1. Equal wall-clock (90 min per arm).

| comparison | 2×2 table [[beat, not], [beat, not]] | one-sided Fisher p |
|---|---|---|
""" + "\n".join(f"| {k} | {v['table']} | {fmt_p(v['p_one_sided'])} |" for k, v in T.items()) + f"""

- Share of children beating the seed (Clopper-Pearson 95%): LLM pooled {c['llm_pooled'][0]}/{c['llm_pooled'][1]}
  ({cp['llm_pooled'][0]:.3f}-{cp['llm_pooled'][1]:.3f}); control {c['control_pooled'][0]}/{c['control_pooled'][1]}
  (0-{cp['control_pooled'][1]:.4f}); random {c['random'][0]}/{c['random'][1]} (0-{cp['random'][1]:.4f}).
- The seed-beating LLM children come from {c['llm_distinct_first_gen_lineages']['seed1']} of {c['llm_first_gen_lineages_total'][1]} (seed 1) and
  {c['llm_distinct_first_gen_lineages']['seed2']} of {c['llm_first_gen_lineages_total'][2]} (seed 2) first-generation
  lineages (a lineage = all descendants of one direct child of a seed program). Children within a
  lineage are not independent, so the child-level p-values are descriptive. At the run level (2/2 LLM runs vs 0/3
  non-LLM runs with any seed-beating child) the one-sided Fisher p is {fmt_p(T['run_level_llm_vs_nonllm']['p_one_sided'])},
  the smallest attainable with five runs.
- Mean gain over parent among valid children (bootstrap 95%): LLM {mg['llm']:+.4f} ({mg['llm_ci95'][0]:+.4f} to
  {mg['llm_ci95'][1]:+.4f}); random {mg['random']:+.4f} ({mg['random_ci95'][0]:+.4f} to {mg['random_ci95'][1]:+.4f});
  difference {mg['difference_llm_minus_random_ci95'][0]:+.4f} to {mg['difference_llm_minus_random_ci95'][1]:+.4f}.
- Best gain over the seed: seed 1 {st['best_gain_over_seed']['Qwen3-14B, seed 1']:+.5f}, seed 2
  {st['best_gain_over_seed']['Qwen3-14B, seed 2']:+.5f} (both ≈ 2.8 noise floors); random
  {st['best_gain_over_seed']['random families (no LLM)']:+.5f}; control 0. {st['note_best_gain'][0].upper() + st['note_best_gain'][1:]}.
- Caveat: {st['note_control']}.
"""
    TABLES.write_text(md)
    print(json.dumps({k: (v["p_one_sided"]) for k, v in T.items()}, indent=1))
    print("wrote", TABLES, "and", sorted(p.name for p in FIG.iterdir()))


if __name__ == "__main__":
    main()
