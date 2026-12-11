"""The validation ladder as data: one source of truth for what a rung runs.

The HF Jobs executor runs `Step.argv()`; the estimator prices the same steps. A step is one script
invocation; `units()` splits it into the (arm, seed) runs whose workload is profiled once and reused.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

from .models import MODELS

BENCH_ARMS = {"facts": ("cps", "cps-sft", "lora-replay"), "evolve": ("evolve", "stream"),
              "autonomy": ("wacs", "doc-vote", "cse")}
CAC_ARMS = ("cac", "exemplars", "everything", "matched")
# the open-ended runs: every surviving lead (cac) against memory without abstraction (exemplars), the same
# compute without a library (matched), and the same compute with no self-learning at all (frozen)
OPEN_ARMS = ("cac", "exemplars", "matched", "frozen")


@dataclass(frozen=True)
class Step:
    kind: str                       # "bench" | "gate" | "cac"
    model: str                      # a key of medha.compute.models.MODELS
    seeds: tuple[int, ...] = (0,)
    bench: str = ""                 # bench steps
    writes: int = 100
    budget: int = 60
    cycles: int = 10
    preset: str = "colab"           # gate / cac steps
    grammar: str = "latent"
    all_leads: bool = False
    gate_k: int = 64
    gate_tasks: int = 20
    cac_cycles: int = 0             # 0: the preset's cycles; set only by the profiler's small proxies
    open_ended: bool = False        # cac steps: the unboundedness test (presets.configure(open_ended=True))
    thinking: bool = False          # gate/cac steps: Qwen3 thinking mode (presets.with_thinking)
    arms: tuple[str, ...] = ()      # cac steps: a subset of CAC_ARMS (default: all)
    extra: tuple[str, ...] = field(default_factory=tuple)
    require_gate: str = ""          # cac steps: run only if this gate result says PROCEED (set by `gated`)
    max_tokens: int = 0             # gate steps: override the answer budget (0: the preset's, or thinking's 4,096)
    baseline: str = ""              # gate steps: a gate result on the same tasks to compare with (paired sign test)

    @property
    def out(self) -> str:
        if self.kind == "bench":
            return f"results/scale/{self.model}"
        size = "" if self.model == "qwen3-4b" else f"_{self.model}"     # 4B keeps the paths it always had
        think = "_think" if self.thinking else ""
        if self.kind == "gate":   # an open-ended rung's gate measures the open-ended stream, in its own file
            return f"results/cac/gate_{self.preset}{size}{think}{'_open' if self.open_ended else ''}.json"
        return (f"results/cac/{self.preset}-{self.grammar}" + ("-all" if self.all_leads else "")
                + ("-open" if self.open_ended else "") + size.replace("_", "-") + think.replace("_", "-"))

    def argv(self) -> list[str]:
        seeds = [str(s) for s in self.seeds]
        if self.kind == "bench":
            size = {"facts": ["--writes", str(self.writes)], "evolve": ["--budget", str(self.budget)],
                    "autonomy": ["--cycles", str(self.cycles), "--budget", str(self.budget)]}[self.bench]
            return ["python", "scripts/validate_at_scale.py", "--model", self.model, "--bench", self.bench, *size,
                    "--seeds", *seeds, "--out", self.out, *self.extra]
        # the step's model is the one that runs (the preset fixes only the experiment's sizes), so a scale-up
        # changes nothing but the model, and the cost model prices what actually runs
        model = ["--model", MODELS[self.model].hf_id, *(["--thinking"] if self.thinking else [])]
        if self.kind == "gate":
            stream = (["--grammar", "growing", "--irreducible", "--primitives", "--examples", "8"]
                      if self.open_ended else [])
            return ["python", "scripts/cac_gate.py", "--preset", self.preset, *model, "--k", str(self.gate_k),
                    "--tasks", str(self.gate_tasks), *stream,
                    *(["--max-tokens", str(self.max_tokens)] if self.max_tokens else []),
                    *(["--baseline", self.baseline] if self.baseline else []), "--out", self.out]
        return ["python", "scripts/run_cac.py", "--preset", self.preset, *model, "--grammar", self.grammar,
                "--seeds", *seeds, *(["--all-leads"] if self.all_leads else []),
                *(["--open"] if self.open_ended else []), *(["--arms", *self.arms] if self.arms else []),
                *(["--require-gate", self.require_gate] if self.require_gate else []),
                "--out", self.out, *self.extra]

    def profile_key(self, arm: str) -> str:
        """Workloads depend on the step's sizes and arm, not on the model or the seed."""
        if self.kind == "bench":
            return f"bench|{self.bench}|{arm}|w{self.writes}|b{self.budget}|c{self.cycles}"
        think = "|think" if self.thinking else ""
        if self.kind == "gate":
            return f"gate|{self.preset}|k{self.gate_k}|t{self.gate_tasks}{think}"
        cyc = f"|c{self.cac_cycles}" if self.cac_cycles else ""
        return (f"cac|{self.preset}|{self.grammar}|{'all' if self.all_leads else 'base'}"
                f"{'|open' if self.open_ended else ''}{think}{cyc}|{arm}")

    def units(self) -> list[tuple[str, int]]:
        """(arm, how many seeds) pairs this step runs."""
        if self.kind == "gate":
            return [("gate", 1)]
        arms = BENCH_ARMS[self.bench] if self.kind == "bench" else (self.arms or CAC_ARMS)
        return [(a, len(self.seeds)) for a in arms]


@dataclass(frozen=True)
class Rung:
    name: str
    steps: tuple[Step, ...]
    note: str = ""

    def models(self) -> list[str]:
        return list(dict.fromkeys(s.model for s in self.steps))


def _benches(m: str, seeds, writes: int, budget: int, cycles: int, auto_budget: int, evolve: bool = True):
    out = [Step("bench", m, seeds, bench="facts", writes=writes)]
    if evolve:
        out.append(Step("bench", m, seeds, bench="evolve", budget=budget))
    out.append(Step("bench", m, seeds, bench="autonomy", cycles=cycles, budget=auto_budget))
    return out


def _paired_think_gate(model: str, k: int, tasks: int) -> tuple:
    """A thinking gate with its own baseline: the same model without thinking on the same tasks first."""
    base = Step("gate", model, preset="kaggle", gate_k=k, gate_tasks=tasks, open_ended=True, max_tokens=1024)
    return (base, Step("gate", model, preset="kaggle", gate_k=k, gate_tasks=tasks, thinking=True, open_ended=True,
                       baseline=base.out))


def _cac(seeds):
    return [Step("gate", "qwen3-4b")] + [Step("cac", "qwen3-4b", seeds, grammar=g, all_leads=a)
                                         for g in ("latent", "iid") for a in (False, True)]


S3 = (0, 1, 2)
RUNGS: dict[str, Rung] = {
    # one cheap real run to calibrate the time model before spending on a full rung
    "calibrate": Rung("calibrate", (Step("bench", "qwen3-4b", (0,), bench="facts", writes=10),),
                      "qwen3-4b facts, 10 writes, 1 seed: measures real seconds per write for --calibrate"),
    "gate": Rung("gate", (Step("gate", "qwen3-4b"),), "CAC capability gate only (Qwen3-4B, pass@64)"),
    # the facts comparison made fair (same protected material for LoRA, tuned learning rate, same-way base,
    # per-write diagnostics); the first 10 facts of seed 0 are the calibrate run's, so failures can be compared
    "facts-fair": Rung("facts-fair", (Step("bench", "qwen3-4b", (0, 1), bench="facts", writes=30),),
                       "qwen3-4b facts, 30 writes x 2 seeds, fair LoRA baseline, per-write diagnostics"),
    # the same, with a one-position CPS address: the default joins the previous token, which caps the match
    # under a new phrasing near 0.5 (CPS answered 0% of held-out phrasings in facts-fair, 8 Dec)
    "facts-ctx1": Rung("facts-ctx1", (Step("bench", "qwen3-4b", (0, 1), bench="facts", writes=30,
                                           extra=("--cps-context", "1")),),
                       "facts-fair with cps_context=1: does CPS recall a fact under a phrasing it was not taught?"),
    # subject-keyed CPS memories: the gate at the subject's last token (where a pretrained model retrieves facts
    # about it), answer slots conditional on it; the lab shows the gate opening under an untaught phrasing (0% ->
    # 100%), whether the answer slots follow is what this measures (one-position address, as in facts-ctx1)
    "facts-subject": Rung("facts-subject", (Step("bench", "qwen3-4b", (0, 1), bench="facts", writes=30,
                                                 extra=("--cps-context", "1", "--cps-key", "subject")),),
                          "facts-fair with subject-keyed CPS memories: recall under an untaught phrasing?"),
    "cse-subject": Rung("cse-subject", (Step("bench", "qwen3-4b", (0, 1), bench="evolve", budget=60,
                                             extra=("--cps-context", "1", "--cps-key", "subject")),),
                        "cse-fair with subject-keyed CPS memories: can CSE's held-out self-test now pass?"),
    # CSE against consolidate-everything, both taught the same two forms and both judged on the third
    "cse-fair": Rung("cse-fair", (Step("bench", "qwen3-4b", (0, 1), bench="evolve", budget=60,
                                       extra=("--cps-context", "1")),),
                     "CSE vs consolidate-everything, same taught forms, held-out form reported (cps_context=1)"),
    # the unboundedness test on a real model, after the pre-registered capability gate on the same preset:
    # growing world, no depth ceiling, frontier probe, UnboundednessMeter; every surviving lead (cac) against
    # memory without abstraction (exemplars), compute-matched sampling (matched) and no self-learning (frozen)
    "open": Rung("open", (Step("gate", "qwen3-4b", preset="kaggle", open_ended=True),
                          Step("cac", "qwen3-4b", (0,), preset="kaggle", grammar="growing", all_leads=True,
                               open_ended=True, arms=OPEN_ARMS)),
                 "CAC gate, then open-ended CAC on Qwen3-4B (T4-sized): does reach keep rising vs matched compute?"),
    # the scale-up: the same open-ended test with only the model changed (same sizes, seeds and arms), so
    # "the horizon grows with model size" is a like-for-like comparison. 8B fits a 24 GB L4; 14B needs 40 GB+.
    **{f"open-{m.split('-')[1]}": Rung(f"open-{m.split('-')[1]}", (
        Step("gate", m, preset="kaggle", open_ended=True),
        Step("cac", m, (0,), preset="kaggle", grammar="growing", all_leads=True, open_ended=True,
             arms=OPEN_ARMS)),
        f"the open rung on {m}: gate, then open-ended CAC vs exemplars, matched and frozen controls")
       for m in ("qwen3-8b", "qwen3-14b")},
    # the same ladder in one precision that free GPUs can hold: Qwen's own 4-bit AWQ builds of 4B, 8B and 14B
    # (14B is split over Kaggle's two T4s). Compare 4B AWQ with 4B bf16 to see what 4-bit changes.
    **{f"open-{m.split('-')[1]}-awq": Rung(f"open-{m.split('-')[1]}-awq", (
        Step("gate", f"{m}-awq", preset="kaggle", open_ended=True),
        Step("cac", f"{m}-awq", (0,), preset="kaggle", grammar="growing", all_leads=True, open_ended=True,
             arms=OPEN_ARMS)),
        f"the open rung on Qwen's 4-bit AWQ {m}: the precision-matched size ladder on free T4s")
       for m in ("qwen3-4b", "qwen3-8b", "qwen3-14b")},
    # thinking-mode bake-off (8 Dec): the gate alone, with Qwen3 reasoning before it answers, at 4B, 8B and
    # 14B (4-bit). Reasoning runs ~2,000 tokens a try and a T4's KV cache holds only a few such tries at once,
    # so the bake-off is sized down: 8 tries on 10 tasks per depth. That makes the bar stricter (clearing 0.20
    # at pass@8 clears it at pass@64) and keeps all three in one free Kaggle session (~3.3 h expected). The
    # cheapest model that clears it carries the open-ended test at full size.
    "think": Rung("think", tuple(Step("gate", m, preset="kaggle", gate_k=8, gate_tasks=10, thinking=True)
                                 for m in ("qwen3-4b", "qwen3-8b", "qwen3-14b-awq")),
                  "thinking-mode gate at 4B, 8B and 14B-AWQ (pass@8, 10 tasks a depth)"),
    # the open gate with Qwen3 thinking on (9 Dec). Without thinking Qwen3-4B failed the open gate (pass@64 = 0.0625;
    # 91% of failing answers were valid code computing the wrong program). Reasoning answers run ~2,000 tokens, so
    # the gate samples 16 per task (clearing 0.20 at pass@16 clears it at pass@64): ~6 h of one free Kaggle session.
    # The open-ended CAC run with thinking does not fit any free session (cost model: ~75 h on Kaggle T4s, ~32 h on a
    # Colab L4), so this rung is the gate alone; a run sized to fit is designed only if it passes.
    "open-think": Rung("open-think", (
        Step("gate", "qwen3-4b", preset="kaggle", gate_k=16, gate_tasks=20, thinking=True, open_ended=True),),
        "thinking-mode gate on the open-ended stream (Qwen3-4B, pass@16, 20 tasks a depth)"),
    # The small thinking gates, each a paired experiment (10 Dec): the same model WITHOUT thinking first, on the same
    # tasks (same seed and stream, a 1,024-token budget so it is rarely cut off), then with thinking, compared task
    # by task with an exact sign test (scripts/cac_gate.py --baseline). "Thinking helps" then means more tasks solved
    # only with it than only without, beyond chance, not a number set beside an older run on other tasks.
    #   open-think-small        Qwen3-4B; sized for Colab when Kaggle's weekly hours run out (max_units 8)
    #   open-think-8b           Qwen3-8B in full precision: 16.4 GB of weights split over Kaggle's two T4s leave
    #                           ~42,500 tokens of KV cache (~10 reasoning answers at once); on one Colab L4 only
    #                           ~5,000 (about one at a time), so Kaggle only
    #   open-think-8b-awq-small Qwen's 4-bit AWQ build (5.7 GB, Apache 2.0): ~79,000 tokens on an L4; fits Colab
    **{name: Rung(name, _paired_think_gate(model, k, tasks), note)
       for name, model, k, tasks, note in (
           ("open-think-small", "qwen3-4b", 8, 10,
            "Qwen3-4B with and without thinking on the same open-ended gate tasks (pass@8, 10 a depth; fits Colab)"),
           ("open-think-8b", "qwen3-8b", 8, 20,
            "Qwen3-8B (full precision) with and without thinking on the same gate tasks (pass@8, 20 a depth; Kaggle)"),
           ("open-think-8b-awq-small", "qwen3-8b-awq", 8, 10,
            "Qwen3-8B 4-bit AWQ with and without thinking on the same gate tasks (pass@8, 10 a depth; fits Colab)"))},
    # self-directed consolidation (CSE) against consolidate-everything, on a messy natural-language stream
    "cse": Rung("cse", (Step("bench", "qwen3-4b", (0, 1), bench="evolve", budget=60),),
                "CSE vs consolidate-everything on Qwen3-4B, 2 seeds (one Kaggle session)"),
    # unattended self-evolution cycles: world-anchored self-play (wacs), document voting, CSE
    "autonomy": Rung("autonomy", (Step("bench", "qwen3-4b", (0,), bench="autonomy", cycles=10, budget=20),),
                     "unattended self-evolution cycles on Qwen3-4B, 1 seed (one Kaggle session)"),
    "rung1": Rung("rung1", tuple(_benches("qwen3-4b", S3, 100, 60, 10, 20) + _benches("gemma4-e4b", S3, 100, 60, 10, 20)
                                 + _cac(S3)), "4B class: both bases, all benches, CAC baseline vs all leads"),
    "rung1-benches": Rung("rung1-benches", tuple(_benches("qwen3-4b", S3, 100, 60, 10, 20)
                                                 + _benches("gemma4-e4b", S3, 100, 60, 10, 20)), "rung 1 without CAC"),
    "rung1-cac": Rung("rung1-cac", tuple(_cac(S3)), "rung 1 CAC only (vLLM)"),
    "rung2": Rung("rung2", tuple(_benches("gemma4-12b", S3, 300, 120, 30, 30)), "Gemma 4 12B"),
    "rung3": Rung("rung3", tuple(_benches("gemma4-31b", S3, 300, 120, 30, 30, evolve=False)), "Gemma 4 31B"),
}


def gated(steps) -> tuple[Step, ...]:
    """Every cac step that follows a gate step on the same model (and thinking mode) runs only if that gate says
    PROCEED. The 8 Dec open run went ahead at pass@64 = 0.0625, below the pre-registered 0.10, and its LLM then
    solved 1 of 519 tasks: the run measured the symbolic search channel, not the model."""
    out, last_gate = [], {}
    for s in steps:
        if s.kind == "gate":
            last_gate[(s.model, s.thinking)] = s.out
        elif s.kind == "cac" and (s.model, s.thinking) in last_gate and not s.require_gate:
            s = replace(s, require_gate=last_gate[(s.model, s.thinking)])
        out.append(s)
    return tuple(out)


RUNGS = {name: Rung(r.name, gated(r.steps), r.note) for name, r in RUNGS.items()}


def rung(name: str) -> Rung:
    try:
        return RUNGS[name]
    except KeyError:
        raise ValueError(f"unknown rung {name!r}; known: {sorted(RUNGS)}") from None
