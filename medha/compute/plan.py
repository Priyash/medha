"""The validation ladder as data: one source of truth for what a rung runs.

The HF Jobs executor runs `Step.argv()`; the estimator prices the same steps. A step is one script
invocation; `units()` splits it into the (arm, seed) runs whose workload is profiled once and reused.
"""

from __future__ import annotations

from dataclasses import dataclass, field

BENCH_ARMS = {"facts": ("cps", "cps-sft", "lora-replay"), "evolve": ("evolve", "stream"),
              "autonomy": ("wacs", "doc-vote", "cse")}
CAC_ARMS = ("cac", "exemplars", "everything", "matched")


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
    extra: tuple[str, ...] = field(default_factory=tuple)

    @property
    def out(self) -> str:
        if self.kind == "bench":
            return f"results/scale/{self.model}"
        if self.kind == "gate":
            return f"results/cac/gate_{self.preset}.json"
        return f"results/cac/{self.preset}-{self.grammar}" + ("-all" if self.all_leads else "")

    def argv(self) -> list[str]:
        seeds = [str(s) for s in self.seeds]
        if self.kind == "bench":
            size = {"facts": ["--writes", str(self.writes)], "evolve": ["--budget", str(self.budget)],
                    "autonomy": ["--cycles", str(self.cycles), "--budget", str(self.budget)]}[self.bench]
            return ["python", "scripts/validate_at_scale.py", "--model", self.model, "--bench", self.bench, *size,
                    "--seeds", *seeds, "--out", self.out, *self.extra]
        if self.kind == "gate":
            return ["python", "scripts/cac_gate.py", "--preset", self.preset, "--k", str(self.gate_k),
                    "--tasks", str(self.gate_tasks), "--out", self.out]
        return ["python", "scripts/run_cac.py", "--preset", self.preset, "--grammar", self.grammar,
                "--seeds", *seeds, *(["--all-leads"] if self.all_leads else []), "--out", self.out]

    def profile_key(self, arm: str) -> str:
        """Workloads depend on the step's sizes and arm, not on the model or the seed."""
        if self.kind == "bench":
            return f"bench|{self.bench}|{arm}|w{self.writes}|b{self.budget}|c{self.cycles}"
        if self.kind == "gate":
            return f"gate|{self.preset}|k{self.gate_k}|t{self.gate_tasks}"
        cyc = f"|c{self.cac_cycles}" if self.cac_cycles else ""
        return f"cac|{self.preset}|{self.grammar}|{'all' if self.all_leads else 'base'}{cyc}|{arm}"

    def units(self) -> list[tuple[str, int]]:
        """(arm, how many seeds) pairs this step runs."""
        if self.kind == "gate":
            return [("gate", 1)]
        arms = BENCH_ARMS[self.bench] if self.kind == "bench" else CAC_ARMS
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


def _cac(seeds):
    return [Step("gate", "qwen3-4b")] + [Step("cac", "qwen3-4b", seeds, grammar=g, all_leads=a)
                                         for g in ("latent", "iid") for a in (False, True)]


S3 = (0, 1, 2)
RUNGS: dict[str, Rung] = {
    # one cheap real run to calibrate the time model before spending on a full rung
    "calibrate": Rung("calibrate", (Step("bench", "qwen3-4b", (0,), bench="facts", writes=10),),
                      "qwen3-4b facts, 10 writes, 1 seed: measures real seconds per write for --calibrate"),
    "gate": Rung("gate", (Step("gate", "qwen3-4b"),), "CAC capability gate only (Qwen3-4B, pass@64)"),
    "rung1": Rung("rung1", tuple(_benches("qwen3-4b", S3, 100, 60, 10, 20) + _benches("gemma4-e4b", S3, 100, 60, 10, 20)
                                 + _cac(S3)), "4B class: both bases, all benches, CAC baseline vs all leads"),
    "rung1-benches": Rung("rung1-benches", tuple(_benches("qwen3-4b", S3, 100, 60, 10, 20)
                                                 + _benches("gemma4-e4b", S3, 100, 60, 10, 20)), "rung 1 without CAC"),
    "rung1-cac": Rung("rung1-cac", tuple(_cac(S3)), "rung 1 CAC only (vLLM)"),
    "rung2": Rung("rung2", tuple(_benches("gemma4-12b", S3, 300, 120, 30, 30)), "Gemma 4 12B"),
    "rung3": Rung("rung3", tuple(_benches("gemma4-31b", S3, 300, 120, 30, 30, evolve=False)), "Gemma 4 31B"),
}


def rung(name: str) -> Rung:
    try:
        return RUNGS[name]
    except KeyError:
        raise ValueError(f"unknown rung {name!r}; known: {sorted(RUNGS)}") from None
