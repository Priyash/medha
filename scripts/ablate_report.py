"""The pre-registered verdicts for the four surviving leads (scripts/ablate_leads.py output).

    python scripts/ablate_report.py results/leads --out results/leads/report

Every comparison is paired by seed (same world, same task streams). Primary metric: late reach (mean reach over
the last 5 cycles). For each lead: the mean paired difference, a bootstrap 95% CI, and an exact (or Monte Carlo
for n > 16) two-sided sign-flip permutation p-value; Holm-Bonferroni across the four leads. A lead is SIGNIFICANT if
its Holm-adjusted p < 0.05 and its CI excludes 0 in the predicted direction. Amplification must also beat its
compute control (twice the search budget everywhere: more compute, no wake margin).

  knowledge       reference - no-knowledge   > 0
  policy          reference - no-policy      > 0
  amplification   reference - no-amplification > 0, and reference - amp-2x-budget > 0
  recency         recency - reference        > 0   (add-one: it is off in the reference)
"""

import argparse
import itertools
import json
import random
from pathlib import Path

TESTS = {   # lead: (arm, minus arm): predicted positive
    "knowledge": ("reference", "no-knowledge"),
    "policy": ("reference", "no-policy"),
    "amplification": ("reference", "no-amplification"),
    "recency": ("recency", "reference"),
}
CONTROLS = {"amplification vs its compute control": ("reference", "amp-2x-budget"),
            "amplification vs matched compute (exploratory)": ("reference", "amp-matched-budget"),
            "all three (reference - none)": ("reference", "none")}
METRICS = ("late_reach", "auc_reach", "late_sealed", "max_reach")


def load(folder: Path) -> dict[str, dict[int, dict]]:
    arms: dict[str, dict[int, dict]] = {}
    for f in folder.glob("*/s*.json"):
        m = json.loads(f.read_text())
        arms.setdefault(m["arm"], {})[m["seed"]] = m
    return arms


def paired(arms, a: str, b: str, metric: str) -> list[float]:
    seeds = sorted(set(arms.get(a, {})) & set(arms.get(b, {})))
    out = []
    for s in seeds:
        x, y = arms[a][s].get(metric), arms[b][s].get(metric)
        if x is not None and y is not None:
            out.append(x - y)
    return out


def bootstrap_ci(d: list[float], n: int = 10_000, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n) - 1]


def sign_flip_p(d: list[float], n: int = 20_000, seed: int = 0) -> float:
    """Two-sided paired permutation test: how often random sign flips give a mean at least as far from 0."""
    obs = abs(sum(d))
    if len(d) <= 16:
        hits = sum(abs(sum(x * s for x, s in zip(d, signs))) >= obs - 1e-12
                   for signs in itertools.product((1, -1), repeat=len(d)))
        return hits / 2 ** len(d)
    rng = random.Random(seed)
    hits = sum(abs(sum(x if rng.random() < 0.5 else -x for x in d)) >= obs - 1e-12 for _ in range(n))
    return (hits + 1) / (n + 1)


def holm(ps: dict[str, float]) -> dict[str, float]:
    order, m, out, running = sorted(ps, key=ps.get), len(ps), {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * ps[k]))
        out[k] = running
    return out


def compare(arms, a, b, metric="late_reach") -> dict | None:
    d = paired(arms, a, b, metric)
    if len(d) < 2:
        return None
    lo, hi = bootstrap_ci(d)
    return {"n": len(d), "mean": sum(d) / len(d), "ci": [lo, hi], "p": sign_flip_p(d),
            "wins": sum(x > 0 for x in d), "losses": sum(x < 0 for x in d)}


def verdicts(arms) -> dict:
    lead = {k: compare(arms, a, b) for k, (a, b) in TESTS.items()}
    adj = holm({k: v["p"] for k, v in lead.items() if v})
    out = {}
    for k, v in lead.items():
        if v is None:
            out[k] = {"verdict": "not run"}
            continue
        sig = adj[k] < 0.05 and v["ci"][0] > 0
        out[k] = {**v, "p_holm": adj[k], "verdict": "SIGNIFICANT" if sig else "not significant"}
    amp = compare(arms, *CONTROLS["amplification vs its compute control"])
    if "amplification" in out and amp and out["amplification"].get("verdict") == "SIGNIFICANT":
        if not (amp["ci"][0] > 0 and amp["p"] < 0.05):
            out["amplification"]["verdict"] = "not significant (does not beat 2x budget everywhere)"
    out["controls"] = {k: compare(arms, a, b) for k, (a, b) in CONTROLS.items()}
    out["secondary"] = {k: {m: compare(arms, a, b, m) for m in METRICS[1:]} for k, (a, b) in TESTS.items()}
    return out


def table(arms) -> list[str]:
    rows = ["| arm | seeds | late reach | AUC reach | max reach | late sealed | search evals | unbounded so far |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    mean = lambda xs: sum(xs) / len(xs) if xs else float("nan")  # noqa: E731
    for arm in sorted(arms):
        ms = list(arms[arm].values())
        g = lambda k: [m[k] for m in ms if m.get(k) is not None]  # noqa: E731
        rows.append(f"| {arm} | {len(ms)} | {mean(g('late_reach')):.2f} | {mean(g('auc_reach')):.2f} | "
                    f"{mean(g('max_reach')):.1f} | {mean(g('late_sealed')):.2f} | {mean(g('search_evals')):,.0f} | "
                    f"{sum(1 for m in ms if m.get('unbounded_so_far'))}/{len(ms)} |")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    arms = load(Path(a.folder))
    v = verdicts(arms)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.json").write_text(json.dumps(v, indent=1))
    lines = ["# The four surviving leads in the real loop (paired by seed; primary metric late reach)", ""]
    lines += table(arms) + ["", "| lead | n | mean difference | 95% CI | p (Holm) | wins/losses | verdict |",
                            "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in TESTS:
        r = v[k]
        if "mean" in r:
            lines.append(f"| {k} | {r['n']} | {r['mean']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                         f"{r['p_holm']:.4f} | {r['wins']}/{r['losses']} | **{r['verdict']}** |")
        else:
            lines.append(f"| {k} | 0 | | | | | {r['verdict']} |")
    for k, r in v["controls"].items():
        if r:
            lines.append(f"| {k} | {r['n']} | {r['mean']:+.2f} | [{r['ci'][0]:+.2f}, {r['ci'][1]:+.2f}] | "
                         f"{r['p']:.4f} (raw) | {r['wins']}/{r['losses']} | |")
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
