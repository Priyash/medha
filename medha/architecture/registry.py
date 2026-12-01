"""Which module belongs to which layer, and what the evidence says about it (research/LEADS.md).

Status is the evidence, not an aspiration:
    tested      works on tiny models in CI (mechanism verified; real-model effect pending Rung 1)
    survived    beat its compute-matched control in a pre-registered experiment
    falsified   lost to its compute-matched control; kept as a utility, NOT wired into the loop
    designed    specified, not implemented
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Component:
    name: str
    module: str          # import path of the implementing module
    status: str
    evidence: str = ""


@dataclass
class Layer:
    key: str
    title: str
    purpose: str
    components: list = field(default_factory=list)
    trains_weights: bool = False

    def check(self) -> dict:
        """Import every component's module; returns {component: error or ''}."""
        out = {}
        for c in self.components:
            try:
                importlib.import_module(c.module)
                out[c.name] = ""
            except Exception as e:  # noqa: BLE001
                out[c.name] = f"{type(e).__name__}: {e}"
        return out


LAYERS: dict[str, Layer] = {
    "L1": Layer("L1", "Foundation Intelligence",
                "The pretrained LLM: reasoning, planning, tool execution. Frozen initially; it changes only "
                "through L5 generations, never in place.",
                [Component("pretrained backbone (Qwen3 / Gemma 4)", "medha.cortex.pretrained", "tested"),
                 Component("from-scratch cortex (research baseline)", "medha.cortex", "tested"),
                 Component("decoding, stop strings, answers", "medha.inference", "tested"),
                 Component("agent: tools, quarantine of untrusted input", "medha.agent", "tested"),
                 Component("model sampling backends (MLX / HF / vLLM)", "medha.compounding.backends", "tested")]),
    "L2": Layer("L2", "Memory and Knowledge",
                "What Medha knows, held exactly: certified non-interfering writes, provenance per write, "
                "exact deletion (selective forgetting).",
                [Component("CPS: certified pattern-separated side slots", "medha.cortex.memory", "tested",
                           "bit-identical preserved outputs; exact deletion"),
                 Component("certified write target (release = exact undo)", "medha.consolidation.targets.certified",
                           "tested"),
                 Component("episodic store (hippocampus)", "medha.hippocampus", "tested"),
                 Component("CSE: triage + transactional writes + self-test + undo", "medha.evolution", "tested",
                           "73.8% true facts learned, 0% rumours adopted (tiny model)"),
                 Component("grounded facts: provenance, independence clustering, era arithmetic",
                           "medha.grounding", "tested", "copy farms do not outvote independent sources"),
                 Component("privacy gate", "medha.privacy", "tested")]),
    "L3": Layer("L3", "Self-Evolution Intelligence",
                "Deciding what to learn and checking it without humans: curriculum, curiosity, verification, "
                "the unattended cycle.",
                [Component("WACS unattended loop (grounded triage, audit, exact rollback)", "medha.autonomy.cycle",
                           "tested"),
                 Component("learning-progress curriculum; domain gate", "medha.curriculum", "tested"),
                 Component("challenger: self-proposed, regret-curated, novelty-gated tasks (ANNECS)",
                           "medha.curriculum.challenger", "falsified",
                           "-0.081 vs world tasks; -0.206 [-0.35, -0.09] vs replaying unsolved world tasks"),
                 Component("target-anchored variants (self-proposal tethered to a target)",
                           "medha.curriculum.challenger", "falsified", "-0.316 [-0.445, -0.186] vs replay"),
                 Component("verifier ensemble, Learn-then-Test, gen-verify gap", "medha.verification", "tested"),
                 Component("consensus + LTT certification", "medha.verification.consensus", "falsified",
                           "breaks its bound under drift; shrinks the library"),
                 Component("online FDR / sequential gates", "medha.verification.sequential", "falsified",
                           "LORD++ starves adoption; per-round sealed A/B kept"),
                 Component("bounded heuristic self-tuning (sealed A/B, Holm)", "medha.autonomy.heuristics",
                           "tested")]),
    "L4": Layer("L4", "Capability Compounding and Unbounded Expansion",
                "Turning verified solutions into reusable capability: abstraction, composition, reach.",
                [Component("CAC loop (compute-matched arms, reuse audit, capability gate)", "medha.compounding.loop",
                           "tested"),
                 Component("CAC-R: reach-preserving conditions C1-C5 (margin, mining, structure gate)",
                           "medha.compounding.loop", "tested", "simulator-derived; run_cac.py --cac-r"),
                 Component("Stage 1b growing hierarchical grammar", "medha.compounding.dsl", "tested"),
                 Component("Certified Library Commons (backup lead: k-of-n replication, revocation, R_AI)",
                           "medha.compounding.commons", "tested"),
                 Component("amplification margin (reach)", "medha.compounding.loop", "survived",
                           "share 0.84-0.94 for 12 generations vs mining 0.54"),
                 Component("self-distilled search policy + search channel", "medha.compounding.search_channel",
                           "survived", "+0.12 [0.04, 0.21] share at equal budget, 20 seeds"),
                 Component("recency-windowed policy (tracking): refit on the last 30 certified programs",
                           "medha.compounding.search_channel", "survived",
                           "late share +0.134 [0.06, 0.22] at fixed compute; compute growth needed 1.10-1.15 -> ~1.03-1.05"),
                 Component("measured MDL, compressibility guardrail, alias check", "medha.compounding.mdl", "tested"),
                 Component("intrinsic law discovery (amortised gate)", "medha.compounding.discovery", "tested"),
                 Component("discovery mode: superoptimisation portfolio with shared verified rules",
                           "medha.compounding.discovery_portfolio", "tested",
                           "stream: shared > local +15.2 [11.7, 19.5]; not > random-list control"),
                 Component("parent abduction", "medha.compounding.abduction", "falsified", "7x compute for amp2's result"),
                 Component("library subgoals", "medha.compounding.policy_search", "falsified", "-0.024 vs policy"),
                 Component("LTS-loss policy", "medha.compounding.policy_search", "falsified", "-0.043 vs policy"),
                 Component("value head over the bigram (expert iteration)", "medha.compounding.policy_search",
                           "falsified", "+0.016 [-0.007, 0.041] share; slope -6..-11%, evals -5..-12%"),
                 Component("schema-consistency routing", "medha.compounding.schema", "falsified", "worse than random")]),
    "L5": Layer("L5", "Autonomous Capability Growth",
                "New model generations: compile what L4 found into weights, from base, and keep a generation "
                "only if it wins across generations.",
                [Component("compile corpus, reach-preserving distillation, generation gate", "medha.compounding.compile",
                           "tested", "tiny models only; real compile is Rung 1-3"),
                 Component("eta, collapse guard, plasticity telemetry", "medha.compounding.compile_metrics", "tested"),
                 Component("CAC-G generations: reanalyse, gate + exact rollback, turnover, growth trigger",
                           "medha.compounding.generations", "tested"),
                 Component("model growth (function-preserving widening itself)", "medha.compounding.generations",
                           "designed", "trigger implemented; the widening operator is not")],
                trains_weights=True),
    "G": Layer("G", "Cross-cutting Governance and Evaluation",
               "Independent of every layer it judges: sealed benchmarks, rollback, ledger, compute accounting, "
               "regression tests. No layer can write to it.",
               [Component("sealed sentinel, canaries, exact rollback trigger", "medha.safety.sentinel", "tested"),
                Component("hash-chained ledger", "medha.autonomy.ledger", "tested"),
                Component("UnboundednessMeter (C1 information, C2 reach, C3 capacity, C4 returns r)",
                          "medha.autonomy.meter", "tested"),
                Component("protected files (evaluators cannot be edited)", "medha.autonomy.heuristics", "tested"),
                Component("sandboxed executor", "medha.compounding.sandbox", "tested"),
                Component("safety suite, snapshots, version store", "medha.safety", "tested")]),
}


def layer_of(module: str) -> list[str]:
    return [k for k, L in LAYERS.items() for c in L.components if c.module == module]


def describe() -> str:
    lines = ["| Layer | Component | Module | Status | Evidence |", "|---|---|---|---|---|"]
    for k, L in LAYERS.items():
        for c in L.components:
            lines.append(f"| {k} {L.title} | {c.name} | `{c.module}` | {c.status} | {c.evidence} |")
    return "\n".join(lines)
