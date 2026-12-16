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
    kind: str                       # "census" | "selfplay" | "discovery"
    model: str                      # a key of medha.compute.models.MODELS
    seeds: tuple[int, ...] = (0,)
    cycles: int = 10                # selfplay: rounds
    gate_k: int = 64                # census: answers a task; selfplay: the yardstick's k
    gate_tasks: int = 20            # census: world tasks a depth; selfplay: held-out world tasks a depth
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

    @property
    def out(self) -> str:
        if self.kind == "census":      # the signal census (scripts/eval/census.py), one folder per base
            return f"results/census/{self.model}"
        if self.kind == "selfplay":
            return f"results/selfplay/{self.model}-{self.arms[0]}-s{self.seeds[0]}"
        if self.kind == "discovery":
            return (f"results/discovery/{self.problem}-{self.model}-s{self.seeds[0]}" + ("-hints" if self.hints else "")
                    + (f"-{self.minutes}min" if self.minutes else "") + ("-seeded" if self.seed_program else "")
                    + (f"-{self.selection}" if self.selection != "weighted" else ""))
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
                    "--out", self.out, *self.extra]
        if self.kind == "census":
            return ["python", "scripts/eval/census.py", "--model", MODELS[self.model].hf_id, "--seed", str(self.seeds[0]),
                    "--k", str(self.gate_k), "--world-per-depth", str(self.gate_tasks), "--external", "data/list_functions",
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
    # SELF-PLAY WITH A VERIFIER (14 Dec; research/UNBOUNDED.md section 21, registered before any run). Items 3-6 of
    # research/FRONTIER_REVIEW.md: the model proposes tasks (kept if new and learnable), GRPO on the verifier's graded
    # reward, compared arm by arm at the same updates x rollouts, scored on a yardstick frozen before round 1 (held-out
    # world tasks and BIG-bench list_functions). The canary first (every path on a GPU in under an hour), then three 4B
    # seeds with all four registered arms (one Kaggle session each), then two arms on each 14B family (the replication).
    # The amended study (research/UNBOUNDED.md 21b, before any self-play data): the v1 arms would have taken ~24 updates,
    # about 1/1000 of Absolute Zero's training, so they were withdrawn. Now 250 updates of 64 rollouts per arm, sampled by
    # a local vLLM server that gets each new adapter; one rung per arm, so an overrun cannot lose the comparison arm.
    # Kaggle's two T4s: the server on one, training on the other (~8.4 h an arm); Colab A100: shared (~2.2 h).
    # Seeds 2 and 3 also judge the adapter after round 5: a learning curve (base, half-way, final), reported and not
    # decided on (research/UNBOUNDED.md 21b); every 3 or 4 rounds would not fit a 12 h Kaggle session. Seed 1 was
    # launched without it and is unchanged.
    # its canary: every path the long arms add (the vLLM rollout server, an adapter hot-loaded after each update, anchored
    # proposals) on a GPU in well under an hour; scripts/eval/canary_check.py --selfplay checks it
    "selfplay2-canary": Rung("selfplay2-canary", (
        Step("selfplay", "qwen3-4b", (1,), cycles=2, gate_k=2, gate_tasks=1, arms=("grpo-anchored",), sp_steps=2,
             sp_g=4, external=20, sp_rollouts="vllm", sp_ckpt_every=1),),
        "amended self-play canary: vLLM rollout server with per-update adapters, anchored proposals, a learning-curve "
        "checkpoint and the batched judge over base, checkpoint and final"),
    **{f"selfplay2-4b-s{seed}-{tag}": Rung(f"selfplay2-4b-s{seed}-{tag}", (
        Step("selfplay", "qwen3-4b", (seed,), cycles=10, gate_k=4, gate_tasks=10, arms=(arm,), sp_steps=25, sp_g=8,
             external=250, sp_rollouts="vllm", sp_ckpt_every=0 if seed == 1 else 5),),
        f"amended self-play study, Qwen3-4B seed {seed}: {arm} (250 updates, vLLM rollouts)")
       for seed in (1, 2, 3) for tag, arm in (("world", "grpo-world-v2"), ("anchored", "grpo-anchored"))},
    # THE SIGNAL CENSUS (15 Dec; research/UNBOUNDED.md 21e, registered before any data): before spending 8.5 T4 hours on an arm, measure how many
    # training groups a base gives any gradient (base only, no training, about 20 minutes a model). census-4b answers it for the study's own
    # base; census adds Qwen3-8B and the two 14B bases (NF4 on both T4s), so the choice of a stronger base rests on data, not on the papers.
    # DISCOVERY (15 Dec; research/DISCOVERY_PLAN.md, approved before any run): an open model proposes search programs for
    # problem 6.2, an exact scorer judges them. The canary first (every GPU path in minutes: vLLM, LangChain, LangGraph,
    # the cascade, the report), then the calibration: below the pre-AlphaEvolve bound (1.50972, Matolcsi-Vinuesa; AlphaEvolve quotes 1.50992) within two sessions, or the
    # loop is not ready for the targets.
    "discovery-canary": Rung("discovery-canary", (
        Step("discovery", "qwen3-4b", (0,), cycles=2, problem="6.2", islands=2, children=2, budget_s=5.0, hints=True),),
        "discovery canary: Qwen3-4B on vLLM through LangChain, the LangGraph loop, two generations of problem 6.2"),
    **{f"discovery-6.2-4b-s{seed}": Rung(f"discovery-6.2-4b-s{seed}", (
        Step("discovery", "qwen3-4b", (seed,), cycles=140, problem="6.2", islands=4, children=4, budget_s=30.0,
             hints=True),),
        f"discovery calibration, seed {seed}: Qwen3-4B on problem 6.2 with the source's hints (pass: below 1.50972)")
       for seed in (1, 2, 3)},
    # THE MODEL BAKE-OFF (15 Dec; docs/ARCHITECTURE.md): which offline open model is best for discovery? Every candidate gets
    # the same 200 minutes on problem 6.2 (a length that also fits one watched Colab job) with the same loop, prompts and hints; scored on the best
    # value, improvement per GPU-hour and the valid-program rate. Seed 1 first; seeds 2-3 only for the leaders. Its
    # results also become the golden test any later model swap must pass.
    **{f"bakeoff-6.2-{m}-s1": Rung(f"bakeoff-6.2-{m}-s1", (
        Step("discovery", m, (1,), cycles=400, problem="6.2", islands=4, children=4, budget_s=30.0, hints=True,
             minutes=200),),
        f"model bake-off on problem 6.2: {m}, 200 minutes, the same loop and prompts as every other candidate")
       for m in ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen25-coder-14b", "phi4-14b")},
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
    "census-4b": Rung("census-4b", (Step("census", "qwen3-4b", (1,), gate_k=16, gate_tasks=32, external=250),),
                      "signal census of the study's base: informative-group share by depth and learnable share of list_functions"),
    "census": Rung("census", tuple(Step("census", m, (1,), gate_k=16, gate_tasks=16, external=250)
                                   for m in ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen25-coder-14b")),
                   "signal census of four bases (4B, 8B, 14B, 14B coder): which base gives the loop learnable tasks"),
}


def rung(name: str) -> Rung:
    try:
        return RUNGS[name]
    except KeyError:
        raise ValueError(f"unknown rung {name!r}; known: {sorted(RUNGS)}") from None
