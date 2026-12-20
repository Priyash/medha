"""Extract the idea summary for 6.4(b) cross-seed idea seeding (the 6.4bs seed variant "rich_ideas") from earlier runs.

    python scripts/analysis/extract_ideas_64b.py                 # writes data/ideas/6.4b_rich_ideas.json

Reads each run's state.json (IDEA lines, describe(), the lineage of the best programs; medha/discovery/ideas.py) and, when
given, the classical refinement of its best construction (lbfgs_6_4.py's output: R_b_float, n), and writes the summary
plus the composed prompt notes (no code) to a committed data file, so a run with --seed-program problem:rich_ideas is
reproducible without the (git-ignored) results directory. Reads data only; never runs a program.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery import ideas  # noqa: E402
from medha.discovery.problems import signed_autocorrelation_family as s64  # noqa: E402

# the 64-knot LLM runs of 19 Dec 2026 (research/EXPERIMENTS.md section C) and the 20-minute refinements of their best
# constructions (lbfgs_6_4.py --mult 2, n = 1200)
RUNS = (("results/struct2/L", "results/struct2/hybrid_64b.json"),
        ("results/struct3/L", "results/struct3/hybrid_L.json"),
        ("results/struct6/L", "results/struct6/hybrid_L.json"))
LATER = ("The best of these (run 2's refinement) continued to n = 2400 certifies C' <= 1.4565956537 "
         "(data/constructions/6.4b_medha_llm_hybrid_s2_n2400.json); the record is 1.4557.",
         "Use these as starting points for NEW structure (combine them, or add what none of them had); restating one of "
         "them changes nothing.")
OUT = "data/ideas/6.4b_rich_ideas.json"


def seed_describes() -> list[str]:
    return [d for d in (ideas.literal_describe(b) for b in s64.SEED_VARIANTS.values()) if d]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", default=None,
                    help="RUN_DIR[:REFINED_JSON] (repeat; default: the three 19 Dec 2026 runs)")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    specs = [tuple(x.split(":", 1)) if ":" in x else (x, "") for x in a.run] if a.run else RUNS
    p = s64.SignedAutocorrelationFamily64b()
    runs = []
    for run_dir, refined_path in specs:
        state = json.loads((ROOT / run_dir / "state.json").read_text())
        refined = None
        if refined_path:
            d = json.loads((ROOT / refined_path).read_text())
            refined = {"value": d["R_b_float"], "n": len(d["heights"]), "source": refined_path,
                       "method": "scripts/eval/lbfgs_6_4.py --variant b --mult 2 (20 min)"}
        runs.append(ideas.summarise_run(state, name=run_dir, view=p.program_view, refined=refined,
                                        seed_describe=seed_describes()))
    notes = ideas.compose_notes(runs, extra=list(LATER))
    out = {"problem": "6.4bs", "about": "cross-seed idea seeding for the 6.4bs seed variant rich_ideas: what worked in "
                                        "earlier runs, as prompt notes with no code",
           "generated_by": "scripts/analysis/extract_ideas_64b.py", "runs": runs, "notes": notes}
    path = ROOT / a.out
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(ROOT)}: {len(runs)} runs, {len(notes)} notes, "
          f"{sum(len(n) for n in notes)} characters of notes")
    for n in notes:
        print("-", n)


if __name__ == "__main__":
    main()
