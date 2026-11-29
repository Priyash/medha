"""Run the CAC Stage 1 experiment: one or more arms x seeds, then the pre-registered comparison.

    python scripts/run_cac.py --preset smoke                       # pipeline check, no model (not evidence)
    python scripts/run_cac.py --preset mac --seeds 0               # Apple Silicon (pip install mlx-lm)
    python scripts/run_cac.py --preset colab --seeds 0 1 2         # GPU with vLLM (the main run)
    python scripts/run_cac.py --report results/cac/colab           # compare arms of a finished run
"""

import argparse
import dataclasses
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding import ARMS, PRESETS, CACRun  # noqa: E402


def report(folder: Path) -> str:
    runs = [json.loads(f.read_text()) for f in sorted(folder.glob("*__s*.json"))]
    lines = ["| Arm | Seeds | Cost slope beta (mean) | beta 95% CI (per seed) | Final sealed solve rate | Library | Elasticity |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    by_arm = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)
    for arm, rs in by_arm.items():
        betas = [r["slope"]["beta"] for r in rs]
        cis = "; ".join(f"[{r['slope']['ci'][0]:.2f}, {r['slope']['ci'][1]:.2f}]" for r in rs)
        lines.append(f"| {arm} | {len(rs)} | {st.mean(betas):.3f} | {cis} | "
                     f"{st.mean(r['cycles'][-1]['sealed_solve_rate'] for r in rs):.2f} | "
                     f"{st.mean(r['cycles'][-1]['library'] for r in rs):.1f} | "
                     f"{st.mean(r['elasticity'] for r in rs if r['elasticity'] == r['elasticity'] or True):.3f} |")
    h1 = "n/a"
    if "cac" in by_arm and "exemplars" in by_arm:
        b_cac = st.mean(r["slope"]["beta"] for r in by_arm["cac"])
        b_ex = st.mean(r["slope"]["beta"] for r in by_arm["exemplars"])
        excl = all(r["slope"]["ci"][1] < 0 for r in by_arm["cac"])
        h1 = f"beta_cac = {b_cac:.3f}, beta_exemplars = {b_ex:.3f}; H1 {'SUPPORTED' if excl and b_cac < b_ex else 'NOT supported'}"
    text = "\n".join(lines) + f"\n\nPre-registered H1 (beta_cac < 0, CI excludes 0, and beta_cac < beta_exemplars): {h1}\n"
    (folder / "report.md").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--model", default=None, help="override the preset's model")
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None, help="only build the comparison for a finished results folder")
    args = ap.parse_args()
    if args.report:
        print(report(Path(args.report)))
        return
    cfg = PRESETS[args.preset]
    cfg = dataclasses.replace(cfg, **{k: v for k, v in {"model": args.model, "cycles": args.cycles}.items() if v})
    out = Path(args.out or f"results/cac/{args.preset}")
    backend = None
    for seed in args.seeds:
        for arm in args.arms:
            run = CACRun(cfg, arm, seed, out, backend=backend)
            backend = run.backend  # load the model once, reuse it across arms and seeds
            if cfg.backend == "scripted":
                backend.rng.seed(seed)
            run.run()
    print(report(out))


if __name__ == "__main__":
    main()
