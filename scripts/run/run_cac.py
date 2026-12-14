"""Run the CAC Stage 1 experiment: one or more arms x seeds, then the pre-registered comparison.

    python scripts/run/run_cac.py --preset smoke                       # pipeline check, no model (not evidence)
    python scripts/run/run_cac.py --preset mac --seeds 0               # Apple Silicon (pip install mlx-lm)
    python scripts/run/run_cac.py --preset colab --seeds 0 1 2         # GPU with vLLM (the main run)
    python scripts/run/run_cac.py --preset kaggle --all-leads --open --arms cac exemplars matched   # unboundedness test
    python scripts/run/run_cac.py --report results/cac/colab           # compare arms of a finished run
"""

import argparse
import dataclasses
import json
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding import ARMS, PRESETS, CACRun  # noqa: E402
from medha.compounding.presets import configure  # noqa: E402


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
    rate = lambda rs: st.mean(st.mean(c["sealed_solve_rate"] for c in r["cycles"]) for r in rs)  # noqa: E731
    if "matched" in by_arm and "frozen" in by_arm:
        verdicts.append(f"Learning-off control: mean sealed solve rate matched {rate(by_arm['matched']):.3f} vs frozen "
                        f"{rate(by_arm['frozen']):.3f} -> the search policy's self-learning "
                        f"{'helps' if rate(by_arm['matched']) > rate(by_arm['frozen']) else 'does NOT help'} at equal compute")
    if "cac" in by_arm and "matched" in by_arm:
        verdicts.append(f"Compute-matched control: mean sealed solve rate cac {rate(by_arm['cac']):.3f} vs "
                        f"matched {rate(by_arm['matched']):.3f} -> library "
                        f"{'beats' if rate(by_arm['cac']) > rate(by_arm['matched']) else 'does NOT beat'} equal compute")
    if "cac" in by_arm:
        reuse = st.mean(r.get("reuse", 0.0) for r in by_arm["cac"])
        verdicts.append(f"Reuse audit: {reuse:.1%} of solved sealed tasks call an admitted helper "
                        f"({'passes' if reuse >= 0.05 else 'FAILS'} the pre-registered 5% floor)")
    text = "\n".join(lines) + "\n\n" + "\n".join(f"- {v}" for v in verdicts) + "\n" + unbounded_report(by_arm)
    (folder / "report.md").write_text(text)
    return text


def _ci(d, key):
    if not d or d.get(key) is None:
        return "n/a"
    lo, hi = d.get("ci") or (float("nan"), float("nan"))
    return f"{d[key]:+.3f} [{lo:+.3f}, {hi:+.3f}]"


def unbounded_report(by_arm: dict) -> str:
    """The unboundedness test (research/LEADS.md, Sweep 4), per arm and seed, from governance-owned quantities:
    C1 verified information not summable, C3 no sealed drop beyond noise, C4 positive returns, and whether the
    reach (deepest depth mastered without gaps) is still rising in the second half. Runs from before the meter
    existed are skipped."""
    rows = [(arm, r) for arm, rs in by_arm.items() for r in rs if "unboundedness" in r]
    if not rows:
        return ""
    lines = ["", "## Unbounded so far?", "",
             "C1: verified information per cycle V_t ~ t^a is not summable (needs a > -1, CI-backed). "
             "C3: no sealed drop beyond noise. C4: returns r > 0 (r = elasticity of sealed score with respect to "
             "cumulative verified information). Reach: deepest depth mastered without gaps.", "",
             "| Arm | Seed | C1 a [CI] | C1 | C3 drops | C4 r [CI] | C4 | Unbounded so far | "
             "Reach final / max | Reach late slope [CI] | Still rising | At ceiling |", "|" + " --- |" * 12]
    ok = lambda x: "pass" if x else "fail"  # noqa: E731
    for arm, r in rows:
        u, f = r["unboundedness"], r.get("frontier", {})
        c1, c3, c4 = u.get("C1_information"), u.get("C3_capacity") or {}, u.get("C4_returns")
        lines.append(f"| {arm} | {r['seed']} | {_ci(c1, 'exponent')} | {ok(c1 and c1.get('not_summable'))} | "
                     f"{c3.get('drops', 'n/a')} | {_ci(c4, 'r')} | {ok(c4 and c4.get('positive'))} | "
                     f"{'yes' if u.get('unbounded_so_far') else 'no'} | {f.get('final', 'n/a')} / {f.get('max', 'n/a')} | "
                     f"{_ci(f, 'late_slope')} | {'yes' if f.get('still_rising') else 'no'} | "
                     f"{'YES: the test, not the learner, stopped it' if f.get('at_ceiling') else 'no'} |")
    verdicts = []
    for arm in by_arm:
        rs = [r for a, r in rows if a == arm]
        if rs:
            verdicts.append(f"{arm}: unbounded so far in {sum(bool(r['unboundedness'].get('unbounded_so_far')) for r in rs)}"
                            f"/{len(rs)} seeds; reach still rising in {sum(bool(r.get('frontier', {}).get('still_rising')) for r in rs)}"
                            f"/{len(rs)}")
    claim = ("A growth claim needs the compounding arm (cac) to be unbounded-so-far and still rising where the "
             "compute-matched arm is not, in every seed. Nothing here can show growth beyond the cycles run.")
    return "\n".join(lines) + "\n\n" + "\n".join(f"- {v}" for v in verdicts) + f"\n- {claim}\n"


EXIT_GATE_NOT_PASSED = 75   # the GPU job runner records the step as skipped and runs nothing after it


def gate_verdict(path: Path) -> str:
    """The verdict word of a scripts/run/cac_gate.py result (PROCEED, RECALIBRATE, BORDERLINE), or why there is none."""
    if not path.exists():
        return "missing"
    try:
        return json.loads(path.read_text()).get("verdict", "no verdict").split()[0]
    except (json.JSONDecodeError, AttributeError, IndexError):
        return "unreadable"


def resolve_adapter(adapter_from: str | None, adapter: str | None) -> str | None:
    """A generation's run uses the adapter the previous compile step chose (its next_adapter.txt); an empty or
    missing file means the base, unless --adapter names one."""
    if adapter_from:
        f = Path(adapter_from)
        chosen = f.read_text().strip() if f.exists() else ""
        return chosen or adapter
    return adapter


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
    ap.add_argument("--thinking", action="store_true",
                    help="Qwen3 thinking mode for every generation (4,096-token answers, temperature 0.6)")
    ap.add_argument("--open", action="store_true",
                    help="the unboundedness test: growing world, no depth ceiling, a sealed probe at the frontier")
    ap.add_argument("--adapter-from", default=None,
                    help="a next_adapter.txt written by scripts/run/run_compile.py: run on the adapter it names (empty "
                         "or missing: the base, or --adapter)")
    ap.add_argument("--world-offset", type=int, default=0,
                    help="start the growing world this many growth steps in (generation g continues g-1's world)")
    ap.add_argument("--adapter", default=None,
                    help="a LoRA adapter (an expert-iteration student from scripts/run/run_compile.py): the next "
                         "generation runs on the base plus this adapter")
    ap.add_argument("--examples", type=int, default=None,
                    help="examples shown per task (default 4, what every registered study used); a rung that gates "
                         "with --examples must run with the same number")
    ap.add_argument("--conditioned", action="store_true",
                    help="learning from failures: a task-conditioned search policy trained on hindsight relabels "
                         "of failed searches, certified programs and dreams (needs --all-leads)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--report", default=None, help="only build the comparison for a finished results folder")
    ap.add_argument("--require-gate", default=None, metavar="GATE_JSON",
                    help="run only if this capability gate result says PROCEED (the pre-registered rule, "
                         "docs/experiments/CAC_STAGE1.md); otherwise exit with code 75 and run nothing")
    args = ap.parse_args()
    if args.report:
        print(report(Path(args.report)))
        return
    if args.require_gate:
        verdict = gate_verdict(Path(args.require_gate))
        if verdict != "PROCEED":
            print(f"[run_cac] not running: the capability gate {args.require_gate} says {verdict!r}, and the "
                  f"pre-registered rule is to proceed only on PROCEED (pass@k >= 0.20)", flush=True)
            sys.exit(EXIT_GATE_NOT_PASSED)
    cfg = configure(args.preset, model=args.model, cycles=args.cycles, grammar=args.grammar,
                    alias_check=not args.no_alias_check, cac_r=args.cac_r, all_leads=args.all_leads,
                    open_ended=args.open, thinking=args.thinking, conditioned=args.conditioned,
                    examples=args.examples)
    args.adapter = resolve_adapter(args.adapter_from, args.adapter)
    if args.adapter:
        cfg = dataclasses.replace(cfg, backend_kwargs={**cfg.backend_kwargs, "adapter": args.adapter})
    if args.world_offset:
        cfg = dataclasses.replace(cfg, world_offset=args.world_offset)
    out = Path(args.out or f"results/cac/{args.preset}")
    backend = None
    arms = sorted(args.arms, key=lambda a: a in ("matched", "frozen"))  # cac first: the controls match its compute
    for seed in args.seeds:
        for arm in arms:
            match_to = None
            if arm in ("matched", "frozen"):
                ref = out / f"cac__s{seed}.json"
                if not ref.exists():
                    sys.exit(f"the {arm} arm needs {ref}: run the cac arm for seed {seed} first")
                match_to = json.loads(ref.read_text())
            run = CACRun(cfg, arm, seed, out, backend=backend, match_to=match_to)
            backend = run.backend  # load the model once, reuse it across arms and seeds
            if cfg.backend == "scripted":
                backend.rng.seed(seed)
            run.run()
    print(report(out))


if __name__ == "__main__":
    main()
