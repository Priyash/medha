"""Aggregate fact-stream results into a markdown table and a two-panel figure.

    python scripts/summarize.py results/fact_stream_B100 [more result folders ...] --out results/headline
"""

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

# Categorical slots in fixed order (reference palette); colour follows the method, never its rank.
COLORS = {
    "medha": "#257de0", "sft-lora+replay": "#f47230", "cps-sft": "#00b894", "dream-lora+replay": "#f2a600",
    "sft-sparse+replay": "#ee7fac", "dream-sparse+replay": "#008a17",
}
OTHER = "#9c9c9c"
LABELS = {"medha": "Medha (dream distillation → certified slots, no replay)", "cps-sft": "certified slots, SFT",
          "sft-full": "full finetuning"}


def load(folders):
    runs = defaultdict(list)
    for folder in folders:
        for f in sorted(Path(folder).glob("*.json")):
            r = json.loads(f.read_text())
            runs[r["method"]].append(r)
    return runs


def ms(vals):
    return f"{st.mean(vals):.3f} ± {st.pstdev(vals):.3f}" if len(vals) > 1 else f"{vals[0]:.3f}"


def table(runs):
    has_para = any("paraphrase" in r["final"] for rs in runs.values() for r in rs)
    head = ["Method", "Seeds", "Retention (all facts)", "First 10 facts", "Plasticity", "Background kept (held out)",
            "Reading kept"] + (["Unseen phrasing"] if has_para else [])
    lines = ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
    for m, rs in sorted(runs.items(), key=lambda kv: -st.mean(r["final"]["retention"] for r in kv[1])):
        row = [m, str(len(rs)), ms([r["final"]["retention"] for r in rs]), ms([r["final"]["first10"] for r in rs]),
               ms([r["plasticity"] for r in rs]), ms([r["final"]["background"] for r in rs]),
               ms([r["final"]["reading"] for r in rs])]
        if has_para:
            vals = [r["final"]["paraphrase"] for r in rs if "paraphrase" in r["final"]]
            row.append(ms(vals) if vals else "–")
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


FIGURE_METHODS = ("medha", "sft-lora+replay", "dream-lora+replay", "sft-sparse+replay", "dream-sparse+replay", "sft-full")


def figure(runs, path):
    runs = {m: rs for m, rs in runs.items() if m in FIGURE_METHODS} or runs  # ablations stay in the table
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharex=True)
    panels = [("retention", "Facts kept (all written so far)"), ("background", "Old knowledge kept (held out)")]
    for ax, (key, title) in zip(axes, panels):
        for m, rs in sorted(runs.items(), key=lambda kv: kv[0] != "medha"):
            xs = [p["writes"] for p in rs[0]["curve"]]
            ys = [st.mean(r["curve"][i][key] for r in rs) for i in range(len(xs))]
            main = m == "medha"
            ax.plot(xs, ys, color=COLORS.get(m, OTHER), lw=2.6 if main else 1.4, zorder=3 if main else 2,
                    label=LABELS.get(m, m), solid_capstyle="round")
            if main:
                ax.annotate(f"{ys[-1]:.2f}", (xs[-1], ys[-1]), xytext=(4, 0), textcoords="offset points",
                            va="center", fontsize=9, color="#333333")
        ax.set_title(title, fontsize=11, loc="left", color="#222222")
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("facts written, one at a time", color="#555555")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color("#bbbbbb")
        ax.tick_params(colors="#555555", labelsize=9)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.0))
    counts = sorted({len(rs) for rs in runs.values()})
    seeds = f"{counts[0]}" if len(counts) == 1 else f"{counts[0]}–{counts[-1]}"
    fig.suptitle(f"Continual fact writing on the test-bench cortex (mean of {seeds} seeds per method)", x=0.01, ha="left",
                 fontsize=12, color="#111111")
    fig.tight_layout(rect=(0, 0.13, 1, 0.97))
    fig.savefig(path, dpi=150)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--out", default=None, help="folder for summary.md and figure.png (default: first folder)")
    args = ap.parse_args()
    out = Path(args.out or args.folders[0])
    out.mkdir(parents=True, exist_ok=True)
    runs = load(args.folders)
    t = table(runs)
    (out / "summary.md").write_text(t + "\n")
    print(t)
    figure(runs, out / "figure.png")


if __name__ == "__main__":
    main()
