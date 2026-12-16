"""Price a rung on a GPU flavor (Kaggle, Colab, HF Jobs): seconds per step under each scenario, then dollars.

    est = Estimator().estimate(rung("census"), flavor("kaggle-t4"))
    print(est.markdown())
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from . import memory
from .hardware import Flavor
from .models import ModelSpec, model
from .plan import Rung, Step
from .workload import Workload
from .timing import SCENARIOS, TimeModel


def money(x: float) -> str:
    return f"${x:.2f}" if x < 10 else f"${x:.0f}"


@dataclass
class StepCost:
    label: str
    seconds: dict[str, float]


@dataclass
class Estimate:
    rung: str
    flavor: Flavor
    fits: bool
    fit_note: str
    steps: list[StepCost] = field(default_factory=list)
    overhead: dict[str, float] = field(default_factory=dict)

    def hours(self, scenario: str) -> float:
        return (self.overhead[scenario] + sum(s.seconds[scenario] for s in self.steps)) / 3600

    def usd(self, scenario: str) -> float:
        return math.ceil(self.hours(scenario) * 60) * self.flavor.usd_per_minute   # billed per minute

    def timeout_hours(self, max_usd: float | None = None, margin: float = 1.25) -> float:
        """Job timeout: the pessimistic time plus a margin, never more than the budget buys."""
        t = self.hours("pessimistic") * margin
        if max_usd is not None:
            t = min(t, max_usd / self.flavor.usd_per_hour)
        return max(0.5, round(t, 2))

    def summary(self) -> dict:
        return {"rung": self.rung, "flavor": self.flavor.id, "usd_per_hour": self.flavor.usd_per_hour,
                "fits": self.fits, "fit_note": self.fit_note,
                **{f"hours_{k}": round(self.hours(k), 2) for k in SCENARIOS},
                **{f"usd_{k}": round(self.usd(k), 2) for k in SCENARIOS}}

    def markdown(self) -> str:
        head = (f"### {self.rung} on `{self.flavor.id}` ({self.flavor.gpus}x {self.flavor.gpu}, "
                f"${self.flavor.usd_per_hour:.2f}/h)\n\n")
        if not self.fits:
            return head + f"**Does not fit:** {self.fit_note}\n"
        rows = ["| Step | optimistic | expected | pessimistic |", "| --- | --- | --- | --- |"]
        fmt = lambda s: f"{s / 3600:.2f} h"  # noqa: E731
        rows.append("| startup, downloads, model loads | " + " | ".join(fmt(self.overhead[k]) for k in SCENARIOS) + " |")
        rows += [f"| {s.label} | " + " | ".join(fmt(s.seconds[k]) for k in SCENARIOS) + " |" for s in self.steps]
        rows.append("| **Total time** | " + " | ".join(f"**{self.hours(k):.1f} h**" for k in SCENARIOS) + " |")
        rows.append("| **Cost** | " + " | ".join(f"**{money(self.usd(k))}**" for k in SCENARIOS) + " |")
        note = f"\n{self.fit_note}\n" if self.fit_note else ""
        return head + "\n".join(rows) + "\n" + note


# HF generate against the vLLM time model: no paged attention or fused sampling, Python per decode step; 2x is meant
# to be pessimistic
HF_GENERATE = 2.0


class Estimator:
    """Every live step kind (census, selfplay) loads through the backends' placement (compute.memory) and is priced
    by formula."""

    def fits(self, r: Rung, g: Flavor) -> tuple[bool, str]:
        notes, ok = [], True
        for key in r.models():
            m = model(key)
            serve_only = all(s.kind == "discovery" for s in r.steps if s.model == key)
            try:
                p = (memory.serve_plan(m, g.mem_gb, g.gpus, g.bf16) if serve_only
                     else memory.plan(m, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb))
            except ValueError as e:
                ok = False
                notes.append(str(e))
                continue
            served_rollouts = [s for s in r.steps if s.model == key and s.kind == "selfplay" and s.sp_rollouts == "vllm"]
            if served_rollouts and (p.train_gpus > 1 or (g.gpus < 2 and 0.35 * g.mem_gb < p.weights_gb + 2.0)):
                ok = False
                notes.append(f"{key}: no room for a vLLM rollout server beside training on {g.gpus} x {g.gpu}")
                continue
            if p.quantized:
                notes.append(f"{key} in NF4" + (" for serving: 16-bit does not fit" if serve_only else
                                                " (QLoRA) for training, judging and serving: 16-bit does not fit"))
            if p.train_gpus > 1:
                notes.append(f"{key} trained across {p.train_gpus} GPUs (layers split)")
            if p.vllm_tp > 1:
                notes.append(f"{key} split over {p.vllm_tp} GPUs by vLLM (tensor parallel)")
        if g.id.startswith("mac"):
            ok = False
            notes.append("vLLM does not run on a Mac")
        if g.gpu == "T4":
            notes.append("T4 has no bf16: runs fall back to fp16")
        return ok, "; ".join(notes)

    @staticmethod
    def served(step: Step, g: Flavor) -> ModelSpec:
        """The step's model as its placement runs it: NF4 memory and dequantisation cost when it has to quantize on
        this flavor (compute.memory), else the registry's 16-bit spec."""
        m = model(step.model)
        try:
            p = (memory.serve_plan(m, g.mem_gb, g.gpus, g.bf16) if step.kind == "discovery"
                 else memory.plan(m, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb))
            return memory.as_served(m, p.weights)
        except ValueError:
            return m

    def estimate(self, r: Rung, g: Flavor) -> Estimate:
        ok, note = self.fits(r, g)
        est = Estimate(r.name, g, ok, note)
        if not ok:
            return est
        for name, sc in SCENARIOS.items():
            tm = TimeModel(sc)
            est.overhead[name] = (sc.startup_min * 60 + sum(tm.download_seconds(model(k)) for k in r.models())
                                  + sc.vllm_init_s * len(r.steps))
        for step in r.steps:
            m, secs = self.served(step, g), {}
            for name, sc in SCENARIOS.items():
                tm = TimeModel(sc)
                secs[name] = (self._census_seconds(step, m, g, tm, sc) if step.kind == "census"
                              else self._discovery_seconds(step, m, g, tm, sc) if step.kind == "discovery"
                              else self._selfplay_seconds(step, m, g, tm, sc))
            label = (f"{step.model} signal census (k={step.gate_k})" if step.kind == "census"
                     else f"{step.model} discovery on {step.problem} ({step.cycles} generations)" if step.kind == "discovery"
                     else f"{step.model} self-play arm {step.arms[0]} ({step.cycles} rounds)")
            est.steps.append(StepCost(f"{label}, {len(step.seeds)} seed(s)", secs))
        return est

    @staticmethod
    def _discovery_seconds(step, m, g, tm, sc, prompt_chars: int = 9000, cores: int = 4, smoke_s: float = 2.0) -> float:
        """Per generation: one batch of islands x children proposals (prompts ~9,000 characters, answers up to 2,048
        tokens), then each program's cascade (smoke, then the full budget) on `cores` CPU cores, plus process start-up."""
        kids = step.islands * step.children
        w = Workload(loads=1, gen_calls=step.cycles, gen_prompts=step.cycles * kids, gen_seqs=step.cycles * kids,
                     prompt_chars=step.cycles * kids * prompt_chars, max_tokens=2048)
        per_gen = math.ceil(kids / cores) * (smoke_s + step.budget_s + 2.0)
        total = tm.generate_seconds(w, m, g) + step.cycles * per_gen * sc.host_factor
        return min(total, step.minutes * 60 + per_gen) if step.minutes else total

    @staticmethod
    def _census_seconds(step, m, g, tm, sc, depths: int = 10) -> float:
        """The census: one vLLM start, then k samples (at 384 tokens) for depths x gate_tasks world tasks and `external` functions, each
        scored in the sandbox (4 threads, about 60 ms a check)."""
        tasks = depths * step.gate_tasks + step.external
        w = Workload(loads=1, gen_calls=tasks, gen_prompts=tasks, gen_seqs=tasks * step.gate_k, prompt_chars=tasks * 1300,
                     max_tokens=384)
        return tm.generate_seconds(w, m, g) + tasks * step.gate_k * 0.06 / 4 * sc.host_factor

    @staticmethod
    def _selfplay_seconds(step, m, g, tm, sc, answer_chars: int = 700, prompt_chars: int = 1300) -> float:
        """One self-play arm: in-process HF sampling (rollouts and proposals, two prompts a call), the LoRA updates
        (policy forward and backward, reference forward), and the yardstick scored once on vLLM in one batch for the
        adapter (and, shared by a seed's four arms, the base: a quarter of one more pass each)."""
        rounds, steps, g_, batch = step.cycles, step.sp_steps, step.sp_g, 8
        props = 0 if step.arms and step.arms[0] in ("sft-world", "grpo-world") else 24
        prompts = rounds * (steps * batch + props // 2)
        gen = Workload(loads=1, gen_calls=max(1, prompts // 2) + rounds, gen_prompts=prompts + rounds,
                       gen_seqs=rounds * (steps * batch * g_ + props + props // 2 * g_),
                       prompt_chars=prompts * prompt_chars, max_tokens=384)
        n = rounds * steps * batch * g_
        train = Workload(train_calls=max(1, n // 4), train_tokens=n * (prompt_chars + answer_chars),
                         fwd_calls=max(1, n // 4), fwd_tokens=n * (prompt_chars + answer_chars))
        yard = 8 * step.gate_tasks + step.external
        judge = Workload(loads=1, gen_calls=1, gen_prompts=yard, gen_seqs=yard * step.gate_k,
                         prompt_chars=yard * prompt_chars, max_tokens=384)
        engine = 1.0 if step.sp_rollouts == "vllm" else HF_GENERATE    # a vLLM rollout server, or transformers
        ckpts = len(range(step.sp_ckpt_every, rounds, step.sp_ckpt_every)) if step.sp_ckpt_every else 0
        return (engine * tm.generate_seconds(gen, m, g) + tm.bench_seconds(train, m, g) + 2 * tm.load_seconds(m, 1)
                + (1.25 + ckpts) * tm.generate_seconds(judge, m, g)
                + sc.vllm_init_s * (2 if step.sp_rollouts == "vllm" else 1))


__all__ = ["Estimate", "Estimator", "StepCost"]
