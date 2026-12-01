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
    by_arm = {}
    for r in runs:
        by_arm.setdefault(r["arm"], []).append(r)

    def m(vals):
        vals = [v for v in vals if v == v]  # drop NaN
        return f"{st.mean(vals):.3f}" if vals else "n/a"

    lines = ["| Arm | Seeds | Cost slope beta | beta 95% CI (per seed) | Final sealed solve rate | Reuse of library | "
             "Total tokens | Library | Elasticity |", "|" + " --- |" * 9]
    for arm, rs in by_arm.items():
        cis = "; ".join(f"[{r['slope']['ci'][0]:.2f}, {r['slope']['ci'][1]:.2f}]" for r in rs)
        lines.append(f"| {arm} | {len(rs)} | {m([r['slope']['beta'] for r in rs])} | {cis} | "
                     f"{m([r['cycles'][-1]['sealed_solve_rate'] for r in rs])} | {m([r.get('reuse', float('nan')) for r in rs])} | "
                     f"{m([r.get('total_tokens', float('nan')) for r in rs])} | "
                     f"{m([r['cycles'][-1]['library'] for r in rs])} | {m([r['elasticity'] for r in rs])} |")
    verdicts = []
    if "cac" in by_arm and "exemplars" in by_arm:
        b_cac = st.mean(r["slope"]["beta"] for r in by_arm["cac"])
        b_ex = st.mean(r["slope"]["beta"] for r in by_arm["exemplars"])
        excl = all(r["slope"]["ci"][1] < 0 for r in by_arm["cac"])
        verdicts.append(f"H1 (beta_cac < 0 with CI below 0 in every seed, and beta_cac < beta_exemplars): "
                        f"beta_cac = {b_cac:.3f}, beta_exemplars = {b_ex:.3f} -> "
                        f"{'SUPPORTED' if excl and b_cac < b_ex else 'NOT supported'}")
    if "cac" in by_arm and "matched" in by_arm:
        rate = lambda rs: st.mean(st.mean(c["sealed_solve_rate"] for c in r["cycles"]) for r in rs)  # noqa: E731
        verdicts.append(f"Compute-matched control: mean sealed solve rate cac {rate(by_arm['cac']):.3f} vs "
                        f"matched {rate(by_arm['matched']):.3f} -> library "
                        f"{'beats' if rate(by_arm['cac']) > rate(by_arm['matched']) else 'does NOT beat'} equal compute")
    if "cac" in by_arm:
        reuse = st.mean(r.get("reuse", 0.0) for r in by_arm["cac"])
        verdicts.append(f"Reuse audit: {reuse:.1%} of solved sealed tasks call an admitted helper "
                        f"({'passes' if reuse >= 0.05 else 'FAILS'} the pre-registered 5% floor)")
    text = "\n".join(lines) + "\n\n" + "\n".join(f"- {v}" for v in verdicts) + "\n"
    (folder / "report.md").write_text(text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="smoke", choices=sorted(PRESETS))
    ap.add_argument("--arms", nargs="*", default=list(ARMS), choices=ARMS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0])
    ap.add_argument("--model", default=None, help="override the preset's model")
    ap.add_argument("--cycles", type=int, default=None)
    ap.add_argument("--grammar", default="latent", choices=["latent", "iid", "growing"],
                    help="latent: structured stream (primary, Amendment 2); iid: the null stream")
    ap.add_argument("--no-alias-check", action="store_true")
    ap.add_argument("--all-leads", action="store_true",
                    help="CAC-R + the symbolic search channel with the self-distilled policy (research/LEADS.md)")
    ap.add_argument("--cac-r", action="store_true",
                    help="CAC-R settings: amplification margin 4, 8 candidates/cycle, hard-won recency mining, "
                         "structure gate (reports/CAC at scale.md)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None, help="only build the comparison for a finished results folder")
    args = ap.parse_args()
    if args.report:
        print(report(Path(args.report)))
        return
    cfg = PRESETS[args.preset]
    cfg = dataclasses.replace(cfg, **{k: v for k, v in {"model": args.model, "cycles": args.cycles}.items() if v},
                              grammar=args.grammar, alias_check=not args.no_alias_check)
    if args.cac_r:
        cfg = dataclasses.replace(cfg, amp_margin=4, mine_k=8, mine_hard_won=True, structure_gate=True)
    if args.all_leads:  # every lead that survived its compute-matched control, plus CAC-R
        cfg = dataclasses.replace(cfg, amp_margin=4, mine_k=8, mine_hard_won=True, structure_gate=True,
                                  search_channel=True, search_depth=4, search_budget=600)
    out = Path(args.out or f"results/cac/{args.preset}")
    backend = None
    arms = sorted(args.arms, key=lambda a: a == "matched")  # cac must finish before its compute-matched control
    for seed in args.seeds:
        for arm in arms:
            match_to = None
            if arm == "matched":
                ref = out / f"cac__s{seed}.json"
                if not ref.exists():
                    sys.exit(f"the matched arm needs {ref}: run the cac arm for seed {seed} first")
                match_to = json.loads(ref.read_text())
            run = CACRun(cfg, arm, seed, out, backend=backend, match_to=match_to)
            backend = run.backend  # load the model once, reuse it across arms and seeds
            if cfg.backend == "scripted":
                backend.rng.seed(seed)
            run.run()
    print(report(out))


if __name__ == "__main__":
    main()
