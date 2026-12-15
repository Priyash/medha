"""Price a rung on an HF Jobs flavor: seconds per step under each scenario, then dollars.

    est = Estimator(ProfileStore("infra/hf/workloads.json")).estimate(rung("rung1"), flavor("l40sx1"))
    print(est.markdown())
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import memory
from .hardware import Flavor
from .models import ModelSpec, model
from .plan import Rung, Step
from .profile import ProfileStore, Workload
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
    calibrated: bool = False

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
                "fits": self.fits, "fit_note": self.fit_note, "calibrated": self.calibrated,
                **{f"hours_{k}": round(self.hours(k), 2) for k in SCENARIOS},
                **{f"usd_{k}": round(self.usd(k), 2) for k in SCENARIOS}}

    def markdown(self) -> str:
        head = (f"### {self.rung} on `{self.flavor.id}` ({self.flavor.gpus}x {self.flavor.gpu}, "
                f"${self.flavor.usd_per_hour:.2f}/h){' — calibrated' if self.calibrated else ''}\n\n")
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


class Calibration:
    """Measured/predicted ratios for bench compute, keyed by `flavor|model`, from a finished real run."""

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path else None
        self.factors: dict[str, float] = json.loads(self.path.read_text()) if self.path and self.path.exists() else {}

    def factor(self, g: Flavor, m: ModelSpec, kind: str = "") -> float | None:
        """`flavor|model` for bench compute; `flavor|model|selfteach` for a whole selfteach run (measured step
        seconds over the expected-scenario prediction, set from a finished run's status.json)."""
        return self.factors.get(f"{g.id}|{m.key}" + (f"|{kind}" if kind else ""))

    def fit(self, results: Path, g: Flavor, m: ModelSpec, step: Step, store: ProfileStore) -> float:
        """Ratio of measured seconds (results/*.json 'final.seconds') to the expected-scenario prediction."""
        tm, measured, predicted = TimeModel(SCENARIOS["expected"]), 0.0, 0.0
        for f in sorted(results.glob(f"{step.bench}__*__s*.json")):
            r = json.loads(f.read_text())
            w = store.get(step.profile_key(r["arm"]))
            if w is None or not isinstance(r.get("final", {}).get("seconds"), (int, float)):
                continue
            measured += r["final"]["seconds"]
            predicted += tm.bench_seconds(w, m, g)
        if predicted == 0:
            raise ValueError(f"nothing to calibrate against in {results}")
        k = measured / predicted
        self.factors[f"{g.id}|{m.key}"] = round(k, 3)
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.factors, indent=1, sort_keys=True))
        return k


# steps whose models load through the backends' placement (compute.memory)
PLACED = ("compile", "selfteach", "listfn", "selfplay", "ttt", "census")

# steps that train on one GPU through HF (train memory, model loads), not vLLM generation
TRAINS = ("bench", "compile")
# HF generate against the vLLM time model: no paged attention or fused sampling, Python per decode step. Not yet
# measured (the first compile-pilot run's timings in report.json will set it); 2x is meant to be pessimistic.
HF_GENERATE = 2.0


class Estimator:
    def __init__(self, store: ProfileStore, calibration: Calibration | None = None):
        self.store, self.cal = store, calibration or Calibration()

    def fits(self, r: Rung, g: Flavor) -> tuple[bool, str]:
        notes, ok = [], True
        for key in r.models():
            m = model(key)
            # expert iteration (compile, selfteach) loads through the backends, which follow compute.memory's
            # placement: 16-bit when it fits, else spread over the GPUs, else NF4 for training and serving alike
            if any(s.kind in PLACED and s.model == key for s in r.steps):
                try:
                    p = memory.plan(m, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb)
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
                    notes.append(f"{key} in NF4 (QLoRA) for training, judging and serving: 16-bit does not fit")
                if p.train_gpus > 1:
                    notes.append(f"{key} trained across {p.train_gpus} GPUs (layers split)")
                if p.vllm_tp > 1:
                    notes.append(f"{key} split over {p.vllm_tp} GPUs by vLLM (tensor parallel)")
                continue
            # benches train (train memory); the gate and CAC only generate with vLLM, which may take up to 92%
            benches = any((s.kind in TRAINS or s.kind == "selfteach") and s.model == key for s in r.steps)
            generates = any(s.kind not in TRAINS and s.model == key for s in r.steps)
            tp = m.vllm_tp(g.mem_gb, g.gpus) if generates and not benches else 1
            train = m.train_mem_gb() if benches else 0.0
            gen = m.vllm_mem_gb(tp) if generates else 0.0
            need = max(train, gen)
            if train > 0.95 * g.mem_gb or gen > 0.92 * g.mem_gb:   # benches train on one GPU
                ok = False
                notes.append(f"{key} needs ~{need:.0f} GB on one GPU; {g.gpu} has {g.mem_gb:.0f} GB")
            elif need > 0.85 * g.mem_gb:
                notes.append(f"{key} is tight: ~{need:.0f} of {g.mem_gb:.0f} GB")
            if tp > 1:
                notes.append(f"{key} split over {tp} GPUs by vLLM (tensor parallel)")
        if g.id.startswith("mac") and any(s.kind not in TRAINS for s in r.steps):
            ok = False
            notes.append("CAC on a Mac runs through MLX one sample at a time (no vLLM batching); not modelled")
        if g.gpus > 1 and not any("tensor parallel" in n for n in notes):
            notes.append(f"{g.gpus - 1} of {g.gpus} GPUs would sit idle: the runs place the model on one GPU")
        if g.gpu == "T4":
            notes.append("T4 has no bf16: runs fall back to fp16")
        return ok, "; ".join(notes)

    @staticmethod
    def served(step: Step, g: Flavor) -> ModelSpec:
        """The step's model as its placement runs it: NF4 memory and dequantisation cost when expert iteration
        has to quantize on this flavor (compute.memory), else the registry's 16-bit spec."""
        m = model(step.model)
        if step.kind not in PLACED:
            return m
        try:
            return memory.as_served(m, memory.plan(m, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb).weights)
        except ValueError:
            return m

    def workload(self, step: Step, arm: str, seeds: int) -> Workload:
        w = self.store.get(step.profile_key(arm))
        if w is None:
            raise KeyError(f"no profile for {step.profile_key(arm)}: run scripts/infra/hf_job.py profile first")
        return w.scaled(seeds)

    def estimate(self, r: Rung, g: Flavor) -> Estimate:
        ok, note = self.fits(r, g)
        est = Estimate(r.name, g, ok, note)
        if not ok:
            return est
        for name, sc in SCENARIOS.items():
            tm = TimeModel(sc)
            over = sc.startup_min * 60 + sum(tm.download_seconds(model(k)) for k in r.models())
            for step in r.steps:
                m = model(step.model)
                if step.kind == "selfteach":    # its components' loads are priced with them
                    continue
                if step.kind in TRAINS:
                    over += tm.load_seconds(m, sum(self.workload(step, a, n).loads for a, n in step.units()))
                else:
                    over += sc.vllm_init_s
            est.overhead[name] = over
        for step in r.steps:
            m, secs = self.served(step, g), {}
            k = (self.cal.factor(g, m) if step.kind == "bench"
                 else self.cal.factor(g, m, "selfteach") if step.kind == "selfteach" else None)
            for name, sc in SCENARIOS.items():
                tm, total = TimeModel(sc), 0.0
                if step.kind == "selfteach":
                    total = self._selfteach_seconds(step, m, g, tm, sc) * (k or 1.0)
                elif step.kind == "listfn":
                    total = self._listfn_seconds(step, m, g, tm, sc)
                elif step.kind == "census":
                    total = self._census_seconds(step, m, g, tm, sc)
                elif step.kind == "selfplay":
                    total = self._selfplay_seconds(step, m, g, tm, sc)
                elif step.kind == "ttt":
                    total = self._ttt_seconds(step, m, g, tm, sc)
                for arm, n in (step.units() if step.kind not in ("selfteach", "listfn", "selfplay", "ttt", "census") else ()):
                    total += self._seconds(step, self.workload(step, arm, n), m, g, tm, sc, k)
                secs[name] = total
            est.calibrated |= k is not None
            label = (f"{step.model} {step.bench}" + {"facts": f" ({step.writes} writes)", "evolve": f" (budget {step.budget})",
                                                    "autonomy": f" ({step.cycles} cycles x {step.budget})"}[step.bench]
                     if step.kind == "bench" else f"{step.model} CAC gate (pass@{step.gate_k})" if step.kind == "gate"
                     else f"{step.model} expert iteration ({step.corpus} corpus)" if step.kind == "compile"
                     else f"{step.model} expert iteration over {step.generations} generations"
                     if step.kind == "selfteach"
                     else f"{step.model} list_functions (pass@{step.gate_k})" if step.kind == "listfn"
                     else f"{step.model} signal census (k={step.gate_k})" if step.kind == "census"
                     else f"{step.model} self-play arm {step.arms[0]} ({step.cycles} rounds)" if step.kind == "selfplay"
                     else f"{step.model} test-time training vs matched sampling" if step.kind == "ttt"
                     else f"{step.model} CAC {step.grammar}{' all-leads' if step.all_leads else ''}")
            est.steps.append(StepCost(f"{label}, {len(step.seeds)} seed(s)" if step.kind != "gate" else label, secs))
        return est

    @staticmethod
    def _seconds(step, w, m, g, tm, sc, k=None) -> float:
        if step.kind == "bench":
            return tm.bench_seconds(w, m, g) * (k or 1.0)
        if step.kind == "compile":   # LoRA training + HF sampling + the CPU replay and corpus
            return (tm.bench_seconds(w, m, g) + HF_GENERATE * tm.generate_seconds(w, m, g)
                    + w.wall_seconds * sc.host_factor)
        # LLM time plus host-side execution/search, measured on the profiling CPU
        return tm.generate_seconds(w, m, g, step.thinking) + w.wall_seconds * sc.host_factor

    @staticmethod
    def _listfn_seconds(step, m, g, tm, sc, functions: int = 250) -> float:
        """The external yardstick: one vLLM load and pass@k on every function (prompts ~700 characters, 512-token answers),
        plus the sandbox checks on the host."""
        w = Workload(loads=1, gen_calls=functions, gen_prompts=functions, gen_seqs=functions * step.gate_k,
                     prompt_chars=functions * 700, max_tokens=512)
        return tm.generate_seconds(w, m, g) + functions * step.gate_k * 0.05 * sc.host_factor   # vLLM's start: overhead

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

    @staticmethod
    def _ttt_seconds(step, m, g, tm, sc, steps: int = 2, gv: int = 4, variants: int = 4) -> float:
        """Per task: `steps` GRPO steps on its leave-one-out variants, k samples, and plain sampling at matched samples."""
        tasks = step.external or step.gate_tasks
        per = steps * variants * gv + step.gate_k
        gen = Workload(loads=1, gen_calls=tasks * (steps * variants + 2), gen_prompts=tasks * (steps * variants + 2),
                       gen_seqs=tasks * 2 * per, prompt_chars=tasks * (steps * variants + 2) * 1300, max_tokens=384)
        train = Workload(train_calls=tasks * steps, train_tokens=tasks * steps * variants * gv * 2000,
                         fwd_calls=tasks * steps, fwd_tokens=tasks * steps * variants * gv * 2000)
        return HF_GENERATE * tm.generate_seconds(gen, m, g) + tm.bench_seconds(train, m, g) + tm.load_seconds(m, 1)

    def _selfteach_seconds(self, step, m, g, tm, sc) -> float:
        """The steps a selfteach run makes (Step.components), each with its own load, plus the closing judge:
        the base, every generation's student, the frozen control (and the dreams control) on one task set (HF
        sampling)."""
        import math

        total = 0.0
        for part in step.components():
            for arm, n in part.units():
                w = self.workload(part, arm, n)
                total += self._seconds(part, w, m, g, tm, sc)
                total += tm.load_seconds(m, w.loads) if part.kind in TRAINS else sc.vllm_init_s
                if part.kind == "cac":   # the student merged into a copy of the weights first (VLLMBackend)
                    total += 2 * tm.load_seconds(m, 1)
        evals = (step.generations + 2 if step.generations > 1 else 2) + int(step.dreams)
        per_depth = step.uncovered + step.judge_covered if step.uncovered else step.gate_tasks
        tasks = per_depth * max(1, len(step.depths))
        judge = Workload(loads=1, gen_calls=evals * math.ceil(tasks / 2), gen_prompts=evals * tasks,
                         gen_seqs=evals * tasks * step.gate_k, prompt_chars=evals * tasks * 1300, max_tokens=384)
        engine = 1.0 if step.judge_engine == "vllm" else HF_GENERATE    # multi-LoRA on vLLM, or transformers
        return total + tm.load_seconds(m, 1) + engine * tm.generate_seconds(judge, m, g)


__all__ = ["Estimate", "Estimator", "Calibration", "StepCost"]
