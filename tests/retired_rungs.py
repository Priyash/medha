"""Retired rungs, kept only as test fixtures for the step kinds they exercise (census, self-play, discovery session 1).

They were removed from medha.compute.plan on 17 Dec 2026 (finished or superseded); `rung` looks up live rungs first.
"""

from medha.compute.models import MODELS  # noqa: F401  (used by some definitions)
from medha.compute.plan import RUNGS, Rung, Step  # noqa: F401

RETIRED: dict[str, Rung] = {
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

    "census-4b": Rung("census-4b", (Step("census", "qwen3-4b", (1,), gate_k=16, gate_tasks=32, external=250),),
                      "signal census of the study's base: informative-group share by depth and learnable share of list_functions"),
    "census": Rung("census", tuple(Step("census", m, (1,), gate_k=16, gate_tasks=16, external=250)
                                   for m in ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen25-coder-14b")),
                   "signal census of four bases (4B, 8B, 14B, 14B coder): which base gives the loop learnable tasks"),}


def rung(name: str) -> Rung:
    return RUNGS.get(name) or RETIRED[name]
