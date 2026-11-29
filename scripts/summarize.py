"""Aggregate fact-stream results into a markdown table and a retention plot.

    python scripts/summarize.py results/fact_stream
"""

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path


def main(folder="results/fact_stream"):
    runs = defaultdict(list)
    for f in sorted(Path(folder).glob("*.json")):
        r = json.loads(f.read_text())
        runs[r["method"]].append(r)

    def ms(vals):
        return f"{st.mean(vals):.2f} ± {st.pstdev(vals):.2f}" if len(vals) > 1 else f"{vals[0]:.2f}"

    lines = ["| Method | Retention (all facts) | First 10 facts | Plasticity | Background kept | Reading kept | Params changed |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for m, rs in sorted(runs.items(), key=lambda kv: -st.mean(r["final"]["retention"] for r in kv[1])):
        lines.append(f"| {m} | {ms([r['final']['retention'] for r in rs])} | {ms([r['final']['first10'] for r in rs])} | "
                     f"{ms([r['plasticity'] for r in rs])} | {ms([r['final']['background'] for r in rs])} | "
                     f"{ms([r['final']['reading'] for r in rs])} | {rs[0]['params_changed']:,} |")
    table = "\n".join(lines)
    (Path(folder) / "summary.md").write_text(table + f"\n\nSeeds per method: {len(next(iter(runs.values())))}\n")
    print(table)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for m, rs in runs.items():
        xs = [p["writes"] for p in rs[0]["curve"]]
        ys = [st.mean(r["curve"][i]["retention"] for r in rs) for i in range(len(xs))]
        ax.plot(xs, ys, marker="o", lw=2.5 if m == "medha" else 1.3, label=m)
    ax.set_xlabel("facts written (sequentially)")
    ax.set_ylabel("closed-book recall of all written facts")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Continual fact writing: who keeps what they learned?")
    fig.tight_layout()
    fig.savefig(Path(folder) / "retention.png", dpi=140)


if __name__ == "__main__":
    main(*sys.argv[1:])
