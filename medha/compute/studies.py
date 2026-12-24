"""The rungs that are live now, in the order they run, each with the result that decides what runs next.

Use this list to choose a run. `plan.RUNGS` holds every rung ever registered, so that old runs can be replayed and priced. The
gpu-run workflow's dropdown shows exactly ACTIVE plus "other". "other" launches any rung in RUNGS by name through the
`rung_other` input. docs/RUNS.md is generated from this list:

    python -m medha.compute.studies            # rewrites docs/RUNS.md

The tests check three things:
- the dropdown equals ACTIVE;
- every ACTIVE rung exists and fits one free session;
- docs/RUNS.md is current.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage:
    rung: str
    why: str     # what the run measures
    gate: str    # what its result decides (registered in research/UNBOUNDED.md)


STUDY = ("Discovery session 2 (research/DISCOVERY_PLAN.md): an open model improves our seed program from scratch, against the "
         "seed-only control. Session 3 (test-time RL) against the same loop frozen.")

ACTIVE: tuple[Stage, ...] = (
    Stage("discovery2-canary", "Session-2 canary: Qwen3-8B, the L-BFGS seed program, PUCT, diff edits (ran 16 Dec, passed)",
          "rerun only after a change to the loop or its GPU path"),
    Stage("discovery2-6.2-qwen3-8b-s1", "Session 2, seed 1: Qwen3-8B (16-bit) improves the seed program from scratch, 200 min",
          "pass: certified < 1.50317 (AlphaEvolve V2) and clearly below the seed-only control (1.5147584)"),
    Stage("discovery2-6.2-qwen3-8b-s2", "Session 2, seed 2", "seeds 2-3 only if seed 1 passes"),
    Stage("discovery2-6.2-qwen3-8b-s3", "Session 2, seed 3", "as above"),
    Stage("discovery2-6.2-qwen3-14b-s1", "Session 2, seed 1 with Qwen3-14B (NF4 on T4s, 16-bit on an A100)",
          "the better model gets seeds 2-3"),
    Stage("struct-6.5s-hybrid-qwen3-14b-s1", "Build on an existing solution, 6.5: Qwen3-14B corrects a fixed certified base (0.3808728433), Kaggle 2xT4, 3 h",
          "LLM-credited if children beat the seed above the noise floor where the random-family control (Mac) does not"),
    Stage("search-canary-6.4bp-qwen3-32b-awq", "Canary: Qwen3-32B-AWQ writes 6.4bp search strategies (fixed budgeted optimiser), 2 generations", "run first: strategies parse, pass the frame checks and run on Kaggle"),
    Stage("search-6.4bp-qwen3-32b-awq", "6.4(b) search-program mode: Qwen3-32B-AWQ evolves the search strategy, seeds 21-23 (research/PREREG_64bp.md)", "LLM-credited if below all three no-model arms (Mac) in 3 of 3 seed pairs; record if a pushed strategy certifies < 1.44881 (the live Einstein Arena leaderboard, 21 Dec 2026)"),
    Stage("search-6.4bp-qwen3-32b-awq-b", "6.4bp seeds 24-25 (pre-registered power amendment, 22 Dec 2026)", "with seeds 21-23: H1 needs L below S, M and R in >= 4 of 5 seed pairs; secondary: escape share"),
    Stage("search-canary-6.4bg-qwen3-32b-awq", "Canary: Qwen3-32B-AWQ edits 6.4bg strategy genomes (research/PREREG_64bg.md), 2 generations", "run first: genomes parse, pass the bounds and run on Kaggle"),
    Stage("search-6.4bg-qwen3-32b-awq", "6.4(b) strategy-genome mode, LG arm: Qwen3-32B-AWQ edits genomes of the shared grammar, seeds 31-32, until 100 graded children or 3.5 h (research/PREREG_64bg.md)", "with -b and -c: H1 needs LG's target-scale score below R's and G's (Mac) by more than the floor in >= 4 of 5 seeds"),
    Stage("search-6.4bg-qwen3-32b-awq-b", "6.4bg LG arm, seeds 33-34", "as above"),
    Stage("search-6.4bg-qwen3-32b-awq-c", "6.4bg LG arm, seed 35", "as above"),
    Stage("struct-6.4bs-next-qwen3-14b", "6.4(b) next push on Kaggle: 14B, hybrid-aware selection + cross-seed ideas, 3 seeds", "the record attempt; refine and certify on the Mac after"),
    Stage("struct-6.4bs-next-qwen3-32b-awq", "The same with Qwen3-32B-AWQ (after its canary passes)", "stronger ideas"),
    Stage("struct-canary-qwen3-32b", "Canary: Qwen3-32B NF4 on Kaggle 2xT4 (fallback if AWQ fails)", "run if the AWQ canary still fails"),
    Stage("struct-canary-qwen3-32b-awq", "Canary: Qwen3-32B-AWQ on Kaggle 2xT4, structured families, 2 generations", "run first: the 32B starts and its answers parse"),
    Stage("struct-6.4bs-qwen3-32b-awq-s1", "Structured families on 6.4bs: Qwen3-32B-AWQ on Kaggle, 3 h", "the larger-model sweep (after the canary)"),
    Stage("struct-6.5s-qwen3-32b-awq-s1", "Structured families on 6.5s: Qwen3-32B-AWQ on Kaggle, 3 h", "the larger-model sweep (after the canary)"),
    Stage("struct-6.2s-qwen3-32b-awq-s1", "Structured families on 6.2s: Qwen3-32B-AWQ on Kaggle, 3 h", "the larger-model sweep (after the canary)"),
    Stage("struct-6.3s-qwen3-32b-awq-s1", "Structured families on 6.3s: Qwen3-32B-AWQ on Kaggle, 3 h", "the larger-model sweep (after the canary)"),
    Stage("struct-6.6s-qwen3-32b-awq-s1", "Structured families on 6.6s: Qwen3-32B-AWQ on Kaggle, 3 h", "the larger-model sweep (after the canary)"),
    Stage("struct-6.4bs-qwen3-14b-s1", "Structured families on 6.4bs: Qwen3-14B on Kaggle 2xT4, 3 h", "generality sweep (after the random-family ablation passes)"),
    Stage("struct-6.5s-qwen3-14b-s1", "Structured families on 6.5s: Qwen3-14B on Kaggle 2xT4, 3 h", "generality sweep (after the random-family ablation passes)"),
    Stage("struct-6.2s-qwen3-14b-s1", "Structured families on 6.2s: Qwen3-14B on Kaggle 2xT4, 3 h", "generality sweep (after the random-family ablation passes)"),
    Stage("struct-6.3s-qwen3-14b-s1", "Structured families on 6.3s: Qwen3-14B on Kaggle 2xT4, 3 h", "generality sweep (after the random-family ablation passes)"),
    Stage("struct-6.6s-qwen3-14b-s1", "Structured families on 6.6s: Qwen3-14B on Kaggle 2xT4, 3 h", "generality sweep (after the random-family ablation passes)"),
    Stage("discovery4-6.60p12-gpt-oss-120b-s1", "Session 4, seed 1: gpt-oss-120b (one H200) writes 6.60 policies, graded, 3 h",
          "pass: a certified set above 33 at n = 12 that no seed-only control run reaches (registration)"),
    Stage("discovery4-6.60p12-gpt-oss-120b-s2", "Session 4, seed 2", "seeds 2-3 after seed 1"),
    Stage("discovery4-6.60p12-gpt-oss-120b-s3", "Session 4, seed 3", "as above"),
    Stage("ttrl-canary", "Session-3 canary: two generations with two LoRA updates served by vLLM (Qwen3-8B)",
          "every path: the LoRA server, the trainer beside it, two adapter loads, report.json with ttrl_steps"),
    Stage("ttrl-6.2-qwen3-8b-train-s1", "Session 3, seed 1, RL arm: test-time RL (entropic GRPO between generations), 200 min",
          "pass (with 6.6 later): best certified below the frozen arm's in 2 of 3 seeds"),
    Stage("ttrl-6.2-qwen3-8b-frozen-s1", "Session 3, seed 1, frozen arm: the same path with no update, 200 min, same GPU",
          "the comparison for the RL arm"),
    Stage("ttrl-6.2-qwen3-8b-train-s2", "Session 3, seed 2, RL arm", "seeds 2-3 after seed 1's pair"),
    Stage("ttrl-6.2-qwen3-8b-frozen-s2", "Session 3, seed 2, frozen arm", "as above"),
    Stage("ttrl-6.2-qwen3-8b-train-s3", "Session 3, seed 3, RL arm", "as above"),
    Stage("ttrl-6.2-qwen3-8b-frozen-s3", "Session 3, seed 3, frozen arm", "as above"),
)


def names() -> list[str]:
    return [s.rung for s in ACTIVE]


def markdown(hours: dict[str, float] | None = None) -> str:
    hours = hours or {}
    lines = ["# Runs (generated by `python -m medha.compute.studies`: edit medha/compute/studies.py, not this file)", "", f"**{STUDY}**", "",
             ("In gpu-run, choose a rung below. To launch any older rung by name, choose `other` and fill in `rung_other`. "
              "Every rung is defined in medha/compute/plan.py."), "",
             "| # | rung | Kaggle 2xT4 hours | what it measures | what its result decides |", "| --- | --- | --- | --- | --- |"]
    for i, s in enumerate(ACTIVE, 1):
        h = f"{hours[s.rung]:.1f}" if s.rung in hours else "?"
        lines.append(f"| {i} | `{s.rung}` | {h} | {s.why} | {s.gate} |")
    return "\n".join(lines) + "\n"


def kaggle_hours() -> dict[str, float]:
    """Each active rung's planned hours on a free Kaggle session: the expected cost model, x1.3."""
    import importlib.util

    from . import rung
    from .runners.launch import LaunchPlan, _hours

    root = Path(__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("gpu_run", root / "scripts/infra/gpu_run.py")
    gpu_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_run)
    est = gpu_run.estimator()
    return {n: _hours(est, LaunchPlan(rung(n), "x", "src"), "kaggle-t4")[1] for n in names()}


DOC = Path(__file__).resolve().parents[2] / "docs" / "RUNS.md"

if __name__ == "__main__":
    DOC.write_text(markdown(kaggle_hours()))
    print(f"wrote {DOC}")
