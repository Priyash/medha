"""The GPU runs as data: one source of truth for what a rung runs.

The runners (Kaggle, Colab, HF Jobs) execute `Step.argv()`; the estimator prices the same steps. A step is one script
invocation. The live rungs, in order, are in studies.py; every older rung is in the archive tag
archive/cac-cps-cse-2026-12-15.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .models import MODELS


@dataclass(frozen=True)
class Step:
    kind: str                       # "selfplay" | "discovery"
    model: str                      # a key of medha.compute.models.MODELS
    seeds: tuple[int, ...] = (0,)
    cycles: int = 10                # selfplay: rounds
    gate_k: int = 64                # selfplay: the yardstick's k
    gate_tasks: int = 20            # selfplay: held-out world tasks a depth
    arms: tuple[str, ...] = ()      # selfplay: arms[0] names the arm
    extra: tuple[str, ...] = field(default_factory=tuple)
    # selfplay steps (scripts/run/run_selfplay.py): updates per round, answers per task, external functions judged
    sp_steps: int = 4
    sp_g: int = 8
    external: int = 0               # list_functions tasks (0: none)
    sp_rollouts: str = "hf"         # selfplay: "vllm" samples from a local vLLM server that gets each new adapter
    sp_ckpt_every: int = 0          # selfplay: also judge the adapter every N rounds (a learning curve; 0: none)
    # discovery steps (scripts/run/run_discovery.py; cycles = generations): the problem, islands x children a generation,
    # each program's search budget, whether prompts carry the source's expert hints
    problem: str = ""
    islands: int = 4
    children: int = 4
    budget_s: float = 30.0
    hints: bool = False
    minutes: int = 0                # discovery: wall-clock limit (the bake-off gives every model the same time; 0: none)
    seed_program: bool = False      # discovery: start from the problem's seed program (session 2), not the identity
    selection: str = "weighted"     # discovery: parent selection, "weighted" | "puct"
    diff_prob: float = 0.0          # discovery: share of children asked for SEARCH/REPLACE edits
    ttrl: str = ""                  # discovery: test-time RL, "train" (LoRA-trained between generations) | "frozen" | ""
    group_size: int = 1             # discovery: children sharing one parent and prompt (the RL group)

    @property
    def out(self) -> str:
        if self.kind == "selfplay":
            return f"results/selfplay/{self.model}-{self.arms[0]}-s{self.seeds[0]}"
        if self.kind == "discovery":
            return (f"results/discovery/{self.problem}-{self.model}-s{self.seeds[0]}" + ("-hints" if self.hints else "")
                    + (f"-{self.minutes}min" if self.minutes else "") + ("-seeded" if self.seed_program else "")
                    + (f"-{self.selection}" if self.selection != "weighted" else "")
                    + (f"-ttrl-{self.ttrl}" if self.ttrl else ""))
        raise ValueError(f"unknown step kind {self.kind!r}")

    def argv(self) -> list[str]:
        if self.kind == "selfplay":
            ext = ["--external", "data/list_functions", "--external-limit", str(self.external)] if self.external else []
            return ["python", "scripts/run/run_selfplay.py", "--model", MODELS[self.model].hf_id, "--arm", self.arms[0],
                    "--seed", str(self.seeds[0]), "--rounds", str(self.cycles), "--steps", str(self.sp_steps),
                    "--g", str(self.sp_g), "--heldout", str(self.gate_tasks), "--eval-k", str(self.gate_k), *ext,
                    "--judge", "vllm", "--rollouts", self.sp_rollouts,
                    *(["--checkpoint-every", str(self.sp_ckpt_every)] if self.sp_ckpt_every else []),
                    "--out", self.out, *self.extra]
        if self.kind == "discovery":
            return ["python", "scripts/run/run_discovery.py", "--problem", self.problem, "--model",
                    MODELS[self.model].hf_id, "--seed", str(self.seeds[0]), "--generations", str(self.cycles),
                    "--islands", str(self.islands), "--children", str(self.children), "--budget-s", f"{self.budget_s:g}",
                    *(["--hints"] if self.hints else []), *(["--minutes", str(self.minutes)] if self.minutes else []),
                    *(["--seed-program", "problem"] if self.seed_program else []),
                    *(["--selection", self.selection] if self.selection != "weighted" else []),
                    *(["--diff-prob", f"{self.diff_prob:g}"] if self.diff_prob else []),
                    *(["--ttrl", *(["--no-train"] if self.ttrl == "frozen" else [])] if self.ttrl else []),
                    *(["--group-size", str(self.group_size)] if self.group_size > 1 else []),
                    "--out", self.out, *self.extra]
        raise ValueError(f"unknown step kind {self.kind!r}")


@dataclass(frozen=True)
class Rung:
    name: str
    steps: tuple[Step, ...]
    note: str = ""

    def models(self) -> list[str]:
        return list(dict.fromkeys(s.model for s in self.steps))


RUNGS: dict[str, Rung] = {
    # The live rungs. Every earlier rung (census, self-play study 1, discovery session 1, the bake-off) is in git history
    # (removed 17 Dec 2026 as finished or superseded); medha.compute.studies lists these in order.
    # SESSION 2 (16 Dec; research/DISCOVERY_PLAN.md "Session 2 registration"): LLM discovery from scratch, starting from
    # our L-BFGS seed program, with PUCT parent selection and diff edits. Passes: certified below AlphaEvolve V2 (1.50317)
    # and below the seed-only control at equal compute. The control runs on a CPU (no model):
    #   python scripts/run/run_discovery.py --problem 6.2 --control --patience 25 --seed-program problem --selection puct \
    #       --islands 2 --children 4 --budget-s 60 --workers 8 --minutes 200 --generations 1000 --seed 1 --out <dir>
    # Every arm here is 200 minutes, so it fits one watched Colab L4 job (~13 units) as well as a Kaggle session.
    "discovery2-canary": Rung("discovery2-canary", (
        Step("discovery", "qwen3-8b", (0,), cycles=2, problem="6.2", islands=2, children=2, budget_s=30.0, hints=True,
             seed_program=True, selection="puct", diff_prob=0.5, extra=("--max-tokens", "3072")),),
        "session-2 canary: Qwen3-8B (16-bit), the L-BFGS seed program, PUCT, diff edits, two generations of 6.2"),
    **{f"discovery2-6.2-{m}-s{seed}": Rung(f"discovery2-6.2-{m}-s{seed}", (
        Step("discovery", m, (seed,), cycles=1000, problem="6.2", islands=2, children=4, budget_s=60.0, hints=True,
             minutes=200, seed_program=True, selection="puct", diff_prob=0.6, extra=("--max-tokens", "3072")),),
        f"session 2, seed {seed}: {m} improves the L-BFGS seed program for 200 minutes, from scratch (pass: < 1.50317 "
        "and below the seed-only control)")
       for m in ("qwen3-8b", "qwen3-14b") for seed in (1, 2, 3)},
    # SESSION 3 (17 Dec; research/DISCOVERY_PLAN.md "Session 3 registration" and its amendment): test-time RL. Both arms run
    # the same path (one LoRA-enabled vLLM server, the trainer in the job, two groups of eight children a generation sharing
    # a parent and a prompt, sampled at temperature 1); "train" takes one entropic-advantage GRPO step after each
    # generation and serves the new adapter, "frozen" never updates. Equal wall-clock (200 minutes) on the same GPU.
    "ttrl-canary": Rung("ttrl-canary", (
        Step("discovery", "qwen3-8b", (0,), cycles=2, problem="6.2", islands=1, children=8, budget_s=20.0, hints=True,
             seed_program=True, selection="puct", diff_prob=0.5, ttrl="train", group_size=4,
             extra=("--max-tokens", "3072")),),
        "session-3 canary: Qwen3-8B, two generations of 6.2 with two LoRA updates served by vLLM"),
    **{f"ttrl-6.2-qwen3-8b-{arm}-s{seed}": Rung(f"ttrl-6.2-qwen3-8b-{arm}-s{seed}", (
        Step("discovery", "qwen3-8b", (seed,), cycles=1000, problem="6.2", islands=2, children=8, budget_s=30.0,
             hints=True, minutes=200, seed_program=True, selection="puct", diff_prob=0.6, ttrl=arm, group_size=8,
             extra=("--max-tokens", "3072")),),
        f"session 3, seed {seed}, {arm} arm: test-time RL vs the same loop frozen, 200 minutes of 6.2 from the seed program")
       for arm in ("train", "frozen") for seed in (1, 2, 3)},
    # SESSION 4 (18 Dec; research/DISCOVERY_PLAN.md "Session 4" and its amendments): 6.60 at n = 12 by an LLM-written
    # local-search policy in the fixed exact engine, graded fitness (n = 8-11 from scratch), the strong tabu seed, record
    # attempts through promotion. The large model is the recommended paid arm (gpt-oss-120b on one H200, ~$16 for 3 h);
    # the seed-only control runs on a CPU with the same flags and --control.
    **{f"discovery4-6.60p12-{m}-s{seed}": Rung(f"discovery4-6.60p12-{m}-s{seed}", (
        Step("discovery", m, (seed,), cycles=100000, problem="6.60p12", islands=4, children=4, budget_s=60.0,
             minutes=180, seed_program=True, selection="puct", diff_prob=0.7,
             extra=("--fitness", "graded", "--proposal-quality", "--max-tokens", "2048", "--promote-k", "1",
                    "--promote-s", "300")),),
        f"session 4, seed {seed}: {m} writes 6.60 search policies, graded on n = 8-11, record attempts at n = 12")
       for m in ("gpt-oss-120b", "qwen3-8b") for seed in (1, 2, 3)},
    # STRUCTURED FAMILIES (19 Dec; docs/results.html "first measured LLM contribution"): the LLM writes a parametrised
    # family, a fixed optimiser fits it, graded over fixed seeds. The generality sweep: the same 14B arm on each problem,
    # compared with a seed-only control run on the Mac (--control, same flags). One Kaggle session per problem (3 h).
    **{f"struct-{prob}-qwen3-14b-s1": Rung(f"struct-{prob}-qwen3-14b-s1", (
        Step("discovery", "qwen3-14b", (1,), cycles=100000, problem=prob, islands=2, children=2, budget_s=60.0,
             minutes=180, selection="puct",
             extra=("--seed-program", "problem:rich", "--fitness", "graded", "--small-model", "--proposal-quality",
                    "--max-tokens", "1600")),),
        f"structured families on {prob}: Qwen3-14B proposes parametrised families (3 h; control on the Mac)")
       for prob in ("6.4bs", "6.5s", "6.2s", "6.3s", "6.6s")},
    # BUILD ON AN EXISTING SOLUTION (20 Dec; problems/erdos_overlap_family.py, 6.5h): the 6.5 hybrid seed, a FIXED base
    # (our certified 0.3808728433 refinement of TTT-Discover's function) plus a correction the 14B redesigns; graded
    # (noise floor 6e-8); the random-family control (--family-control random, same flags) runs on the Mac.
    "struct-6.5s-hybrid-qwen3-14b-s1": Rung("struct-6.5s-hybrid-qwen3-14b-s1", (
        Step("discovery", "qwen3-14b", (1,), cycles=100000, problem="6.5s", islands=2, children=2, budget_s=60.0,
             minutes=180, selection="puct",
             extra=("--seed-program", "problem:hybrid", "--fitness", "graded", "--small-model", "--proposal-quality",
                    "--max-tokens", "1600")),),
        "build on an existing solution, 6.5: Qwen3-14B designs corrections of a fixed certified base (3 h; control on "
        "the Mac)"),
    # The same sweep with Qwen3-32B-AWQ (the largest model 2xT4 serves well; AWQ kernels run on Turing). The canary first.
    # NEXT 6.4(b) PUSH (20 Dec; commit 075a423): hybrid-aware selection (--refine-k 1: the best child each generation is
    # refined by the lbfgs_6_4 routine in-process, and that certified value drives selection and the record) plus
    # cross-seed ideas (problem:rich_ideas). Three seeds in one Kaggle session; the n = 2400 push and certification run
    # afterwards on a CPU (scripts/eval/lbfgs_6_4.py, verify_6_4.py).
    **{f"struct-6.4bs-next-{m}": Rung(f"struct-6.4bs-next-{m}", tuple(
        Step("discovery", m, (seed,), cycles=100000, problem="6.4bs", islands=2, children=2, budget_s=60.0,
             minutes=90, selection="puct",
             extra=("--seed-program", "problem:rich_ideas", "--refine-k", "1", "--fitness", "graded", "--small-model",
                    "--proposal-quality", "--max-tokens", "1600"))
        for seed in (11, 12, 13)),
        f"6.4(b) next push: {m}, hybrid-aware selection and cross-seed ideas, seeds 11-13 (about 5 h)")
       for m in ("qwen3-14b", "qwen3-32b-awq")},
    # SEARCH-PROGRAM MODE (21 Dec; problems/signed_search.py, 6.4bp; research/PREREG_64bp.md): the model writes the
    # search strategy that drives a fixed optimiser with a units budget; graded cases start at converged local optima
    # (n = 600), so only escaping to better basins scores. The canary first; then the LLM arm, seeds 21-23; the three
    # no-model arms (--control, --mutation-control, --family-control random) run on the Mac with the same flags, and every
    # arm's best strategy gets the same record push (scripts/eval/push_strategy_64bp.py).
    "search-canary-6.4bp-qwen3-32b-awq": Rung("search-canary-6.4bp-qwen3-32b-awq", (
        Step("discovery", "qwen3-32b-awq", (0,), cycles=2, problem="6.4bp", islands=1, children=2, budget_s=120.0,
             selection="puct", extra=("--seed-program", "problem", "--fitness", "graded", "--small-model",
                                      "--proposal-quality", "--max-tokens", "2000")),),
        "canary: Qwen3-32B-AWQ writes 6.4bp search strategies that pass the frame checks and run (two generations)"),
    "search-6.4bp-qwen3-32b-awq": Rung("search-6.4bp-qwen3-32b-awq", tuple(
        Step("discovery", "qwen3-32b-awq", (seed,), cycles=100000, problem="6.4bp", islands=2, children=2,
             budget_s=120.0, minutes=90, selection="puct",
             extra=("--seed-program", "problem", "--fitness", "graded", "--small-model", "--proposal-quality",
                    "--max-tokens", "2000"))
        for seed in (21, 22, 23)),
        "6.4bp search strategies: Qwen3-32B-AWQ, seeds 21-23, 90 min each (about 5 h); controls on the Mac"),
    # PREREG_64bp.md amendment (22 Dec 2026, before any L run): seeds 24-25 in a second session (12 h Kaggle cap)
    "search-6.4bp-qwen3-32b-awq-b": Rung("search-6.4bp-qwen3-32b-awq-b", tuple(
        Step("discovery", "qwen3-32b-awq", (seed,), cycles=100000, problem="6.4bp", islands=2, children=2,
             budget_s=120.0, minutes=90, selection="puct",
             extra=("--seed-program", "problem", "--fitness", "graded", "--small-model", "--proposal-quality",
                    "--max-tokens", "2000"))
        for seed in (24, 25)),
        "6.4bp search strategies: Qwen3-32B-AWQ, seeds 24-25 (the pre-registered power amendment), 90 min each"),
    # STRATEGY-GENOME MODE (24 Dec; problems/signed_search_genome.py, 6.4bg; research/PREREG_64bg.md): every arm's child
    # is a genome of the 6.4bp random-strategy grammar, compiled by one compiler; the LLM (LG) edits the parent's genome.
    # Same model settings as the 6.4bp rungs; max tokens 1200; each run stops at K_max = 100 graded children or 210 min
    # (3.5 h). Seeds 31-35 in three sessions (two seeds, ~2 x 3.75 h with the model load, fit a 12 h session; three would
    # not with the estimator's margin). R and G (--genome-control uniform | mutate, same flags) run on the Mac; every LG
    # child is re-graded on the Mac (regrade_64bp.py mac --arm LG) and scored at target scale (target_64bg.py).
    "search-canary-6.4bg-qwen3-32b-awq": Rung("search-canary-6.4bg-qwen3-32b-awq", (
        Step("discovery", "qwen3-32b-awq", (0,), cycles=2, problem="6.4bg", islands=1, children=2, budget_s=120.0,
             selection="puct", extra=("--seed-program", "problem", "--fitness", "graded", "--small-model",
                                      "--proposal-quality", "--max-tokens", "1200", "--max-graded", "100")),),
        "canary: Qwen3-32B-AWQ edits 6.4bg strategy genomes that parse, pass the bounds and run (two generations)"),
    **{name: Rung(name, tuple(
        Step("discovery", "qwen3-32b-awq", (seed,), cycles=100000, problem="6.4bg", islands=2, children=2,
             budget_s=120.0, minutes=210, selection="puct",
             extra=("--seed-program", "problem", "--fitness", "graded", "--small-model", "--proposal-quality",
                    "--max-tokens", "1200", "--max-graded", "100"))
        for seed in seeds),
        f"6.4bg strategy genomes (LG arm): Qwen3-32B-AWQ, seeds {', '.join(map(str, seeds))}, until 100 graded "
        "children or 210 min each; R and G on the Mac")
       for name, seeds in (("search-6.4bg-qwen3-32b-awq", (31, 32)), ("search-6.4bg-qwen3-32b-awq-b", (33, 34)),
                           ("search-6.4bg-qwen3-32b-awq-c", (35,)))},
    "struct-canary-qwen3-32b": Rung("struct-canary-qwen3-32b", (     # the NF4 fallback if AWQ will not start on T4s
        Step("discovery", "qwen3-32b", (0,), cycles=2, problem="6.4bs", islands=1, children=2, budget_s=60.0,
             selection="puct", extra=("--seed-program", "problem:rich", "--fitness", "graded", "--small-model",
                                      "--proposal-quality", "--max-tokens", "1600", "--max-model-len", "6144")),),
        "canary: Qwen3-32B in NF4 (bitsandbytes) on Kaggle 2xT4, structured families (two generations)"),
    "struct-canary-qwen3-32b-awq": Rung("struct-canary-qwen3-32b-awq", (
        Step("discovery", "qwen3-32b-awq", (0,), cycles=2, problem="6.4bs", islands=1, children=2, budget_s=60.0,
             selection="puct", extra=("--seed-program", "problem:rich", "--fitness", "graded", "--small-model",
                                      "--proposal-quality", "--max-tokens", "1600")),),
        "canary: Qwen3-32B-AWQ starts on Kaggle 2xT4 and writes structured families (two generations)"),
    **{f"struct-{prob}-qwen3-32b-awq-s1": Rung(f"struct-{prob}-qwen3-32b-awq-s1", (
        Step("discovery", "qwen3-32b-awq", (1,), cycles=100000, problem=prob, islands=2, children=2, budget_s=60.0,
             minutes=180, selection="puct",
             extra=("--seed-program", "problem:rich", "--fitness", "graded", "--small-model", "--proposal-quality",
                    "--max-tokens", "1600")),),
        f"structured families on {prob}: Qwen3-32B-AWQ (3 h; control on the Mac)")
       for prob in ("6.4bs", "6.5s", "6.2s", "6.3s", "6.6s")},
}


def rung(name: str) -> Rung:
    try:
        return RUNGS[name]
    except KeyError:
        raise ValueError(f"unknown rung {name!r}; known: {sorted(RUNGS)}") from None
