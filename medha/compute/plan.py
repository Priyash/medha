"""The validation ladder as data: one source of truth for what a rung runs.

The HF Jobs executor runs `Step.argv()`; the estimator prices the same steps. A step is one script
invocation; `units()` splits it into the (arm, seed) runs whose workload is profiled once and reused.
"""

from __future__ import annotations

import dataclasses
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
    kind: str                       # "bench" | "gate" | "cac" | "compile" | "selfteach" | "listfn" | "selfplay" | "ttt" | "census"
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
    examples: int = 0               # gate / cac steps: examples shown per task (0: the default 4, every registered study)
    baseline: str = ""              # gate steps: a gate result on the same tasks to compare with (paired sign test)
    # compile steps (scripts/run/run_compile.py, one generation of expert iteration): the corpus ("experience": what
    # a CPU replay of the open-ended loop verified; "dreams": as many random programs of the same lengths), the
    # distillation steps, the depths judged, and the experience step whose replay and base scores a control reuses
    corpus: str = ""
    distil_steps: int = 200
    depths: tuple[int, ...] = ()
    base_from: str = ""
    no_eval: bool = False           # compile: distil and save only (a selfteach generation; the judge scores it)
    replay_arm: str = ""            # compile: the replay with one lead switched (medha/compounding/leads.py)
    # selfteach steps (scripts/run/run_selfteach.py): generations of expert iteration; `cycles` is generation 1's
    # no-LLM replay, gen_cycles each later generation's CAC run with the latest student in the loop
    generations: int = 3
    gen_cycles: int = 10
    # the generalisation study (14 Dec): the judge picks per depth `uncovered` tasks no corpus program computes and
    # `judge_covered` that one does (0: the 12 Dec judge, gate_tasks drawn in order); `dreams` adds the
    # random-program student as a second control
    uncovered: int = 0
    judge_covered: int = 4
    dreams: bool = False
    judge_engine: str = ""          # selfteach: "vllm" judges every student on one copy of the base (multi-LoRA)
    # selfplay steps (scripts/run/run_selfplay.py; arms[0] names the arm, cycles the rounds, gate_k the yardstick's k,
    # gate_tasks the held-out world tasks per depth): updates per round, answers per task, external functions judged
    sp_steps: int = 4
    sp_g: int = 8
    external: int = 0               # selfplay / ttt: list_functions tasks in the yardstick (0: none)
    sp_rollouts: str = "hf"         # selfplay: "vllm" samples from a local vLLM server that gets each new adapter
    sp_ckpt_every: int = 0          # selfplay: also judge the adapter every N rounds (a learning curve; 0: none)

    @property
    def out(self) -> str:
        if self.kind == "bench":
            return f"results/scale/{self.model}"
        if self.kind == "compile":
            return f"results/compile/{self.model}-{self.corpus}" + (f"-{self.replay_arm}" if self.replay_arm else "")
        if self.kind == "listfn":      # the external yardstick (scripts/eval/bench_listfn.py), one folder per model
            return f"results/listfn/{self.model}"
        if self.kind == "census":      # the signal census (scripts/eval/census.py), one folder per base
            return f"results/census/{self.model}"
        if self.kind == "selfplay":
            return f"results/selfplay/{self.model}-{self.arms[0]}-s{self.seeds[0]}"
        if self.kind == "ttt":
            return f"results/ttt/{self.model}"
        if self.kind == "selfteach":   # the 12 Dec run keeps its path; any other seed or length has its own
            plain = self.seeds[0] == 0 and self.generations == 3 and not self.uncovered
            return f"results/selfteach/{self.model}" + ("" if plain else f"-g{self.generations}-s{self.seeds[0]}")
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
            return ["python", "scripts/run/validate_at_scale.py", "--model", self.model, "--bench", self.bench, *size,
                    "--seeds", *seeds, *(["--arms", *self.arms] if self.arms else []), "--out", self.out, *self.extra]
        if self.kind == "selfplay":
            ext = ["--external", "data/list_functions", "--external-limit", str(self.external)] if self.external else []
            return ["python", "scripts/run/run_selfplay.py", "--model", MODELS[self.model].hf_id, "--arm", self.arms[0],
                    "--seed", str(self.seeds[0]), "--rounds", str(self.cycles), "--steps", str(self.sp_steps),
                    "--g", str(self.sp_g), "--heldout", str(self.gate_tasks), "--eval-k", str(self.gate_k), *ext,
                    "--judge", "vllm", "--rollouts", self.sp_rollouts,
                    *(["--checkpoint-every", str(self.sp_ckpt_every)] if self.sp_ckpt_every else []),
                    "--out", self.out, *self.extra]
        if self.kind == "ttt":
            ext = ["--external", "data/list_functions"] if self.external else []
            return ["python", "scripts/eval/judge_ttt.py", "--model", MODELS[self.model].hf_id, *ext,
                    "--limit", str(self.external or self.gate_tasks), "--k", str(self.gate_k), "--out", self.out,
                    *self.extra]
        if self.kind == "census":
            return ["python", "scripts/eval/census.py", "--model", MODELS[self.model].hf_id, "--seed", str(self.seeds[0]),
                    "--k", str(self.gate_k), "--world-per-depth", str(self.gate_tasks), "--external", "data/list_functions",
                    "--out", self.out, *self.extra]
        if self.kind == "listfn":
            return ["python", "scripts/eval/bench_listfn.py", "--model", MODELS[self.model].hf_id, "--engine", "vllm",
                    "--k", str(self.gate_k), "--out", self.out, *self.extra]
        if self.kind == "selfteach":
            return ["python", "scripts/run/run_selfteach.py", "--model", MODELS[self.model].hf_id, "--seed",
                    str(self.seeds[0]), "--generations", str(self.generations), "--first-cycles", str(self.cycles),
                    "--cycles", str(self.gen_cycles), "--steps", str(self.distil_steps), "--tasks",
                    str(self.gate_tasks), "--k", str(self.gate_k), "--depths", *map(str, self.depths),
                    *(["--uncovered", str(self.uncovered), "--judge-covered", str(self.judge_covered)]
                      if self.uncovered else []), *(["--dreams"] if self.dreams else []),
                    *(["--judge-engine", self.judge_engine] if self.judge_engine else []),
                    "--out", self.out, *self.extra]
        if self.kind == "compile":   # cycles: the replay's; the control reuses the experience step's replay and base
            if self.replay_arm:       # its own replay (one lead switched); the base's scores reused, same tasks
                src = ["--replay-cycles", str(self.cycles), "--seed", str(self.seeds[0]), "--replay-arm",
                       self.replay_arm, *(["--base-report", f"{self.base_from}/report.json"] if self.base_from else [])]
            elif self.base_from:      # the dreams control: the experience step's replay and base
                src = ["--run", f"{self.base_from}/replay/cac__s{self.seeds[0]}.json",
                       "--base-report", f"{self.base_from}/report.json"]
            else:
                src = ["--replay-cycles", str(self.cycles), "--seed", str(self.seeds[0])]
            return ["python", "scripts/run/run_compile.py", *src, "--model", MODELS[self.model].hf_id, "--corpus",
                    self.corpus, "--steps", str(self.distil_steps), "--tasks", str(self.gate_tasks), "--k",
                    str(self.gate_k), *(["--depths", *map(str, self.depths)] if self.depths else []),
                    *(["--no-eval"] if self.no_eval else []), "--out", self.out, *self.extra]
        # the step's model is the one that runs (the preset fixes only the experiment's sizes), so a scale-up
        # changes nothing but the model, and the cost model prices what actually runs
        model = ["--model", MODELS[self.model].hf_id, *(["--thinking"] if self.thinking else [])]
        if self.kind == "gate":
            stream = ["--grammar", "growing", "--irreducible", "--primitives"] if self.open_ended else []
            return ["python", "scripts/run/cac_gate.py", "--preset", self.preset, *model, "--k", str(self.gate_k),
                    "--tasks", str(self.gate_tasks), *stream,
                    *(["--examples", str(self.examples)] if self.examples else []),
                    *(["--max-tokens", str(self.max_tokens)] if self.max_tokens else []),
                    *(["--baseline", self.baseline] if self.baseline else []), "--out", self.out]
        return ["python", "scripts/run/run_cac.py", "--preset", self.preset, *model, "--grammar", self.grammar,
                "--seeds", *seeds, *(["--all-leads"] if self.all_leads else []),
                *(["--open"] if self.open_ended else []), *(["--arms", *self.arms] if self.arms else []),
                *(["--require-gate", self.require_gate] if self.require_gate else []),
                *(["--examples", str(self.examples)] if self.examples else []),
                "--out", self.out, *self.extra]

    def components(self) -> list["Step"]:
        """What a selfteach step runs, for pricing: generation 1's compile (with its no-LLM replay), then per later
        generation a CAC run with the student in the loop and a compile (each with a no-LLM replay of the same
        world: the frozen control's experience), and the frozen control's compile. The closing judge is priced by
        the estimator. Any other step is its own component."""
        if self.kind != "selfteach":
            return [self]
        first = Step("compile", self.model, self.seeds, cycles=self.cycles, gate_k=self.gate_k,
                     gate_tasks=self.gate_tasks, corpus="experience", distil_steps=self.distil_steps,
                     depths=self.depths, no_eval=True)
        later = dataclasses.replace(first, cycles=self.gen_cycles)
        cac = Step("cac", self.model, self.seeds, preset="kaggle", grammar="growing", all_leads=True,
                   open_ended=True, arms=("cac",), cac_cycles=self.gen_cycles)
        # the dreams control is one more distillation (a fixed number of steps, so priced as the frozen one is)
        return ([first] + [cac, later] * (self.generations - 1) + ([later] if self.generations > 1 else [])
                + ([later] if self.dreams else []))

    def profile_key(self, arm: str) -> str:
        """Workloads depend on the step's sizes and arm, not on the model or the seed."""
        if self.kind == "bench":
            return f"bench|{self.bench}|{arm}|w{self.writes}|b{self.budget}|c{self.cycles}"
        if self.kind == "compile":
            evals = "noeval" if self.no_eval else "reuse" if self.base_from else "base"
            return (f"compile|{self.corpus}|c{self.cycles}|k{self.gate_k}|t{self.gate_tasks}|d{len(self.depths)}"
                    f"|s{self.distil_steps}|{evals}" + (f"|{self.replay_arm}" if self.replay_arm else ""))
        if self.kind == "selfteach":
            raise ValueError("a selfteach step is priced as its components(), not profiled itself")
        if self.kind in ("listfn", "selfplay", "ttt", "census"):
            raise ValueError(f"a {self.kind} step is priced by formula (Estimator), not profiled")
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
        if self.kind == "compile":
            return [(self.corpus, 1)]
        if self.kind == "selfteach":
            return [("selfteach", 1)]
        if self.kind in ("listfn", "selfplay", "ttt", "census"):
            return [(self.kind, 1)]
        arms = (self.arms or BENCH_ARMS[self.bench]) if self.kind == "bench" else (self.arms or CAC_ARMS)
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
    base = Step("gate", model, preset="kaggle", gate_k=k, gate_tasks=tasks, open_ended=True, max_tokens=1024,
                examples=8)
    return (base, Step("gate", model, preset="kaggle", gate_k=k, gate_tasks=tasks, thinking=True, open_ended=True,
                       baseline=base.out, examples=8))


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
    # certified subject edits (12 Dec): the fact written into the subject's representation at a mid-layer MLP
    # (ROME's site), every protected key in the edit's null space (AlphaEdit), exact rollback. facts-subject: CPS
    # keyed on the subject learned 98-100% of taught phrasings and 0% of untaught ones; LoRA 23% at 22% damage.
    "facts-edit": Rung("facts-edit", (Step("bench", "qwen3-4b", (0, 1), bench="facts", writes=30, arms=("edit",)),),
                       "facts with certified subject edits: recall under an untaught phrasing, damage, rollback"),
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
    # can the system's experience flow into the weights? One generation of expert iteration on Qwen3-4B (LoRA):
    # the corpus is what the symbolic search and library verified in a CPU replay of the open-ended loop (on 8 Dec
    # the model itself solved 1 of 519); the control distils as many random programs of the same lengths. Both are
    # judged on the same fresh tasks of the run's final world, no library, no search, depths 1-8 (base measured
    # once). Pre-registered pass: experience beats the base by >= 0.10 and the control by >= 0.05 overall.
    "compile-pilot": Rung("compile-pilot", (
        Step("compile", "qwen3-4b", (0,), cycles=20, gate_k=8, gate_tasks=12, corpus="experience",
             depths=tuple(range(1, 9))),
        Step("compile", "qwen3-4b", (0,), cycles=20, gate_k=8, gate_tasks=12, corpus="dreams",
             depths=tuple(range(1, 9)), base_from="results/compile/qwen3-4b-experience")),
        "expert iteration pilot: distil what the search verified into Qwen3-4B (LoRA) vs random programs"),
    # does the model keep improving on its own experience? Generation 1 is the compile-pilot (passed 12 Dec:
    # 0.562 vs base 0.115 vs random-program control 0.219); generations 2-3 put the latest student in the loop
    # on the continued world and distil again from everything gathered. One judge at the end scores the base,
    # every student and the frozen control (the same generations of experience from the search alone) on the
    # same fresh tasks of the final world, depths 1-10. Pre-registered: the last generation beats the first by
    # >= 0.05 (growth) and the frozen control by >= 0.05 (compounding).
    "selfteach": Rung("selfteach", (
        Step("selfteach", "qwen3-4b", (0,), cycles=20, gate_k=8, gate_tasks=12, depths=tuple(range(1, 11)),
             generations=3, gen_cycles=10),),
        "expert iteration over 3 generations on Qwen3-4B: the student in the loop vs the frozen control"),
    # the generalisation study (14 Dec; pre-registered in scripts/eval/selfteach_report.py and research/LEADS.md before
    # any job ran). The 12 Dec run passed overall, but its students solved 1-2 of the 30 judge tasks no corpus
    # program computes: the gain was recall. Here 5 generations a seed, fresh seeds 1-3 (one Kaggle launch each,
    # about 7.5 h), the judge picks per depth 10 tasks no program of any corpus computes and 4 that one does, and
    # the random-program student is judged too. Decided pooled over the three seeds on the uncovered tasks: the
    # last generation beats g1 (growth), the frozen control (compounding) and dreams (beyond the DSL), each by a
    # sign test, Holm across the three, and ahead in at least 2 of 3 seeds.
    **{f"selfteach5-s{seed}": Rung(f"selfteach5-s{seed}", (
        Step("selfteach", "qwen3-4b", (seed,), cycles=20, gate_k=8, gate_tasks=12, depths=tuple(range(1, 11)),
             generations=5, gen_cycles=10, uncovered=10, judge_covered=4, dreams=True,
             extra=("--reserve-min", "260")),),
        f"generalisation study, seed {seed}: 5 generations of expert iteration on Qwen3-4B, judged on tasks no "
        "corpus program computes, against the frozen and random-program controls")
       for seed in (1, 2, 3)},
    # 14B (14 Dec). The canary first: a two-generation run small enough for an hour that goes through every path
    # a 14B run adds -- NF4 (QLoRA) training split over both T4s, vLLM serving the student from NF4 weights with
    # LoRA kernels inside the CAC loop, and the multi-LoRA judge -- so a 7 h run never finds a broken path at
    # hour 5. Checked by scripts/eval/canary_check.py (exit 0, every model judged, NF4 recorded everywhere).
    "selfteach-14b-canary": Rung("selfteach-14b-canary", (
        Step("selfteach", "qwen3-14b", (1,), cycles=4, gate_k=4, gate_tasks=4, depths=(1, 2, 3, 4),
             generations=2, gen_cycles=2, distil_steps=20, uncovered=2, judge_covered=1, dreams=True,
             judge_engine="vllm", extra=("--generation-min", "45", "--reserve-min", "60")),),
        "14B canary: QLoRA training on 2 T4s, NF4 + LoRA serving in vLLM, the multi-LoRA judge, end to end"),
    # The generalisation study replicated across three 14B families (each one Kaggle session, ~7.5 h; 3
    # generations, since 5 would not fit a 12 h session): Qwen3-14B, Qwen2.5-Coder-14B-Instruct (a code
    # specialist; the tasks are Python), Phi-4 (another lab's lineage). Read with scripts/eval/selfteach_report.py
    # over the three models as replicates, with the same H1-H3 rule as the 4B seeds. Launch after the canary.
    **{f"selfteach3-{m}-s1": Rung(f"selfteach3-{m}-s1", (
        Step("selfteach", m, (1,), cycles=20, gate_k=8, gate_tasks=12, depths=tuple(range(1, 11)),
             generations=3, gen_cycles=10, uncovered=10, judge_covered=4, dreams=True, judge_engine="vllm",
             extra=("--generation-min", "110", "--reserve-min", "240")),),
        f"generalisation study on {m} (NF4/QLoRA on 2 T4s): 3 generations, judged on tasks no corpus program "
        "computes, against the frozen and random-program controls")
       for m in ("qwen3-14b", "qwen25-coder-14b", "phi4-14b")},
    # The external yardstick, measured on the bases first (14 Dec; research/FRONTIER_REVIEW.md section 4): BIG-bench
    # list_functions, 250 human-written list functions, pass@8 with no library and no search, on the placement the
    # students will be judged in. Needs data/list_functions (scripts/infra/fetch_list_functions.py, committed).
    # SELF-PLAY WITH A VERIFIER (14 Dec; research/UNBOUNDED.md section 21, registered before any run). Items 3-6 of
    # research/FRONTIER_REVIEW.md: the model proposes tasks (kept if new and learnable), GRPO on the verifier's graded
    # reward, compared arm by arm at the same updates x rollouts, scored on a yardstick frozen before round 1 (held-out
    # world tasks and BIG-bench list_functions). The canary first (every path on a GPU in under an hour), then three 4B
    # seeds with all four registered arms (one Kaggle session each), then two arms on each 14B family (the replication).
    "selfplay-canary": Rung("selfplay-canary", (
        Step("selfplay", "qwen3-4b", (1,), cycles=1, gate_k=2, gate_tasks=1, arms=("grpo-selfplay-az",), sp_steps=1,
             sp_g=4, external=20),),
        "self-play canary: proposer, learnability filter, GRPO, proposer reward and the yardstick, end to end on a GPU"),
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
    "census-4b": Rung("census-4b", (Step("census", "qwen3-4b", (1,), gate_k=16, gate_tasks=32, external=250),),
                      "signal census of the study's base: informative-group share by depth and learnable share of list_functions"),
    "census": Rung("census", tuple(Step("census", m, (1,), gate_k=16, gate_tasks=16, external=250)
                                   for m in ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen25-coder-14b")),
                   "signal census of four bases (4B, 8B, 14B, 14B coder): which base gives the loop learnable tasks"),
    "listfn-bases": Rung("listfn-bases", tuple(
        Step("listfn", m, (0,), gate_k=8) for m in ("qwen3-4b", "qwen3-14b", "qwen25-coder-14b", "phi4-14b")),
        "external yardstick: BIG-bench list_functions pass@8 for the 4B base and the three 14B bases"),
    # the four surviving leads at the model level (12 Dec): what does each lead's experience teach the model?
    # One student per arm, each distilled from a no-LLM replay with that lead switched (the same world, so the
    # same fresh tasks), all judged no-library/no-search at depths 1-8 against the base measured once. Pre-
    # registered: for knowledge, policy and amplification the reference student beats the ablated one task by
    # task (sign test, Holm across the four, p < 0.05); for recency the recency student beats the reference.
    "lead-students": Rung("lead-students", tuple(
        Step("compile", "qwen3-4b", (0,), cycles=20, gate_k=8, gate_tasks=12, corpus="experience",
             depths=tuple(range(1, 9)), replay_arm=arm,
             base_from="" if arm == "reference" else "results/compile/qwen3-4b-experience-reference")
        for arm in ("reference", "no-knowledge", "no-policy", "no-amplification", "recency")),
        "the four leads at the model level: a student per lead switched, judged on the same tasks"),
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
    # by task with an exact sign test (scripts/run/cac_gate.py --baseline). "Thinking helps" then means more tasks solved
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
