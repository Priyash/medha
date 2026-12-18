"""Price a rung on a GPU flavor (Kaggle, Colab, HF Jobs): seconds per step under each scenario, then dollars.

    est = Estimator().estimate(rung("discovery2-6.2-qwen3-8b-s1"), flavor("kaggle-t4"))
    print(est.markdown())
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import dataclasses

from . import memory
from .hardware import FLAVORS, UNVERIFIED, Flavor, price_verified
from .models import LARGE, ModelSpec, model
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
    """Every live step kind (selfplay, discovery) loads through the backends' placement (compute.memory) and is priced
    by formula."""

    def fits(self, r: Rung, g: Flavor) -> tuple[bool, str]:
        notes, ok = [], True
        for key in r.models():
            m = model(key)
            serve_only = all(s.kind == "discovery" and not s.ttrl for s in r.steps if s.model == key)
            try:
                p = (memory.serve_plan(m, g.mem_gb, g.gpus, g.bf16) if serve_only
                     else memory.plan(m, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb))
            except ValueError as e:
                ok = False
                notes.append(str(e))
                continue
            served_rollouts = [s for s in r.steps if s.model == key and ((s.kind == "selfplay" and s.sp_rollouts == "vllm")
                                                                          or (s.kind == "discovery" and s.ttrl))]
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
                secs[name] = (self._discovery_seconds(step, m, g, tm, sc) if step.kind == "discovery"
                              else self._selfplay_seconds(step, m, g, tm, sc))
            label = (f"{step.model} discovery on {step.problem} ({step.cycles} generations)" if step.kind == "discovery"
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


# ---------------------------------------------------------------------------------------------------- large models
# A discovery arm's proposal rate on one vLLM server, for the large-model cost table (docs/GPU_ON_HF_JOBS.md). It is
# the TimeModel's vLLM roofline made aware of a mixture of experts: each decode step reads the shared weights plus the
# experts the batch routes to (ModelSpec.weights_read_gb) and the KV cache of every sequence in flight, and computes
# with the ACTIVE parameters; prefill is compute-bound. Steady state with `concurrency` requests in flight (the
# gateway's Endpoint.concurrency, 16 by default), fewer if the KV pool holds fewer. One server (start_servers runs one
# per model), so the flavor's GPUs beyond the model's tensor-parallel split sit idle and are still paid for.
# Not counted: the CPU evaluation of each program (a 6.6 arm evaluates on the job's cores and can bind first), and the
# reasoning tokens of a model that always thinks (gpt-oss, DeepSeek-R1 and its distill): give those `answer_tokens`
# that include the reasoning.

ARMS = {   # (prompt tokens, answer tokens, what)
    "short": (2000, 600, "6.60-style short-answer arm (~2k-token prompt, ~600-token answer)"),
    "edit": (4500, 1500, "6.6-style edit arm (~4.5k-token prompt: parent program + inspirations; ~1.5k-token "
                         "answer: a full program or SEARCH/REPLACE edits)"),
}
TP_EFF = 0.8          # as TimeModel: tensor parallel loses ~20% to all-reduce
HOPPER = ("H100", "H200", "B200")


@dataclass
class ArmRate:
    model: str
    flavor: Flavor
    weights: str
    tp: int
    in_flight: float
    step_ms: float
    proposals_per_hour: float
    note: str = ""

    @property
    def per_usd(self) -> float:
        return self.proposals_per_hour / self.flavor.usd_per_hour if self.flavor.usd_per_hour else math.inf


def _serve(spec: ModelSpec, g: Flavor, allow_nf4: bool) -> memory.Placement:
    force = None if allow_nf4 or spec.weight_format in memory.NATIVE else "16bit"
    return memory.serve_plan(spec, g.mem_gb, g.gpus, g.bf16, force=force)


def arm_rate(key: str, g: Flavor, prompt_tokens: int, answer_tokens: int, concurrency: int = 16,
             scenario: str = "expected", allow_nf4: bool = False) -> ArmRate:
    """Proposals an hour one vLLM server of `key` writes on `g` (ValueError if it does not fit). allow_nf4: False
    keeps a bf16 checkpoint in 16-bit (the table's "fits at its own precision")."""
    spec = model(key)
    p = _serve(spec, g, allow_nf4)
    m, tp, sc = memory.as_served(spec, p.weights), p.vllm_tp, SCENARIOS[scenario]
    scale = tp * (TP_EFF if tp > 1 else 1.0)
    seq = prompt_tokens + answer_tokens
    kv = m.kv_capacity_tokens(g.mem_gb, m.vllm_utilisation(g.mem_gb, tp=tp), tp)
    if kv < seq:
        raise ValueError(f"{key} on {g.id}: a KV pool of {kv:.0f} tokens holds no {seq}-token sequence")
    b = max(1.0, min(float(concurrency), kv / seq))
    kv_read = b * (prompt_tokens + answer_tokens / 2) * m.kv_kb_per_token * m.kv_replication(tp) * 1e3
    bw, peak = g.tbps * 1e12 * scale * sc.bw_eff, g.tflops * 1e12 * scale * sc.mfu
    step = (m.weights_read_gb(b) * 1e9 + kv_read) / bw + 2 * m.compute_b * 1e9 * b / peak + sc.vllm_step_ms / 1e3
    prefill = 2 * m.compute_b * 1e9 * prompt_tokens * b / peak
    notes = []
    if p.weights == "mxfp4" and g.gpu not in HOPPER:
        notes.append("MXFP4 kernels on this GPU unverified")
    if p.weights == "fp8" and g.gpu.startswith("A100"):
        notes.append("FP8 through Marlin weight-only kernels")
    if p.quantized:
        notes.append("NF4")
    if not price_verified(g.id):
        notes.append("price unverified")
    if g.gpus > tp:
        notes.append(f"{g.gpus - tp} GPU(s) idle")
    return ArmRate(key, g, p.weights, tp, b, step * 1e3, b * 3600 / (prefill + answer_tokens * step), "; ".join(notes))


def arm_usd(r: ArmRate, hours: float = 3.0, scenario: str = "expected") -> float:
    """A `hours`-long arm billed per minute, with the job's start-up, the weights' download and vLLM's start."""
    sc = SCENARIOS[scenario]
    over = sc.startup_min * 60 + TimeModel(sc).download_seconds(model(r.model)) + sc.vllm_init_s
    return math.ceil((hours * 3600 + over) / 60) * r.flavor.usd_per_minute


def hf_flavors(verified_only: bool = False) -> list[Flavor]:
    return list(FLAVORS.values()) + ([] if verified_only else list(UNVERIFIED.values()))


def cheapest(key: str, prompt_tokens: int = 2000, answer_tokens: int = 600, h200: bool = False,
             verified_only: bool = False) -> ArmRate | None:
    """The cheapest HF Jobs flavor (per hour) that serves `key` at its own precision (h200: among H200 flavors)."""
    best = None
    for g in sorted(hf_flavors(verified_only), key=lambda f: (f.usd_per_hour, -f.total_mem_gb)):
        if h200 and g.gpu != "H200":
            continue
        try:
            return arm_rate(key, g, prompt_tokens, answer_tokens)
        except ValueError:
            continue
    return best


# 16-bit checkpoints an FP8 build trains on (compute.memory refuses to train on FP8 / MXFP4 weights)
TRAIN_ON = {"qwen3-32b-fp8": "qwen3-32b", "qwen3-30b-a3b-fp8": "qwen3-30b-a3b",
            "qwen3-coder-30b-a3b-fp8": "qwen3-coder-30b-a3b"}


def ttrl_fit(key: str, g: Flavor) -> tuple[bool, str]:
    """Whether test-time RL (LoRA training between generations, scripts/run/run_discovery.py start_ttrl) fits `g`:
    the trainer on ONE GPU (start_ttrl refuses a split trainer) and the LoRA rollout server beside it (the second GPU
    at 85%, or 40% of the only one). 16-bit first, then NF4 QLoRA."""
    spec = model(TRAIN_ON.get(key, key))
    upstream = ""
    if spec.weight_format in memory.NATIVE:   # no 16-bit checkpoint registered: price the bf16 one upstream
        upstream = (" (bf16 weights; gpt-oss ships MXFP4 only, so its LoRA path dequantises)" if key.startswith("gpt-oss")
                    else " (its bf16 checkpoint, not registered)")
        spec = dataclasses.replace(spec, bytes_per_param=2.0, weight_format="16bit")
    notes = []
    for force in ("16bit", "nf4"):
        try:
            p = memory.plan(spec, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb, force=force)
        except ValueError:
            notes.append(f"{force}: training needs ~{memory.train_gb(spec, force):.0f} GB, more than "
                         f"{g.gpus} x {g.mem_gb:.0f} GB")
            continue
        if p.train_gpus > 1:
            notes.append(f"{force}: training needs ~{memory.train_gb(spec, force):.0f} GB, {p.train_gpus} GPUs "
                         f"(start_ttrl trains on one)")
            continue
        served = memory.as_served(spec, force)
        room = (served.vllm_mem_gb(1) <= 0.85 * g.mem_gb if g.gpus >= 2
                else 0.35 * g.mem_gb >= p.weights_gb + 2.0)
        if not room:
            notes.append(f"{force}: training fits one GPU but leaves no room for the rollout server")
            continue
        what = "QLoRA (NF4)" if force == "nf4" else "16-bit LoRA"
        caveat = "; bitsandbytes on MoE experts unverified" if force == "nf4" and spec.moe else ""
        return True, f"{what} on {g.id}{upstream}{caveat}"
    return False, "; ".join(notes) + upstream


def large_model_table(keys=LARGE, reasoning: dict | None = None) -> str:
    """The large-model rows of docs/GPU_ON_HF_JOBS.md: per model the cheapest HF flavor that serves it at its own
    precision (and the cheapest H200 flavor when that differs), proposals an hour for the two arm shapes at 16 and 64
    requests in flight, proposals per dollar, and a 3-hour arm's bill (16 in flight; the bill does not depend on it).
    reasoning: key -> extra tokens each answer spends reasoning first (added to both arms' answers)."""
    reasoning = reasoning or {}
    rows = ["| Model | Active / total B | Format | Flavor | $/h | TP | Short arm proposals/h (16 / 64 in flight) | "
            "Edit arm proposals/h (16 / 64) | Short proposals per $ (16 / 64) | 3-h arm $ | Notes |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for key in keys:
        spec, extra, seen = model(key), reasoning.get(key, 0), set()
        (sp, sa, _), (ep, ea, _) = ARMS["short"], ARMS["edit"]
        for h200 in (False, True):
            r = cheapest(key, sp, sa + extra, h200=h200)
            if r is None or r.flavor.id in seen:
                continue
            seen.add(r.flavor.id)
            rate = lambda p_, a_, c_: arm_rate(key, r.flavor, p_, a_, concurrency=c_)  # noqa: E731
            s16, s64 = r, rate(sp, sa + extra, 64)
            try:
                edit = f"{rate(ep, ea + extra, 16).proposals_per_hour:,.0f} / {rate(ep, ea + extra, 64).proposals_per_hour:,.0f}"
            except ValueError:
                edit = "no room"
            name = key + (f" (+{extra} reasoning tokens)" if extra else "")
            rows.append(f"| {name} | {spec.compute_b:g} / {spec.weights_b:g} | {r.weights} | `{r.flavor.id}` | "
                        f"{r.flavor.usd_per_hour:.2f} | {r.tp} | {s16.proposals_per_hour:,.0f} / "
                        f"{s64.proposals_per_hour:,.0f} | {edit} | {s16.per_usd:,.0f} / {s64.per_usd:,.0f} | "
                        f"{money(arm_usd(r))} | {r.note} |")
        if not seen:
            rows.append(f"| {key} | {spec.compute_b:g} / {spec.weights_b:g} | {spec.weight_format} | none fits | | | | | "
                        f"| | |")
    return "\n".join(rows) + "\n"


def ttrl_table(keys=LARGE, flavors=("a100-large", "h200", "h200x2", "h200x8")) -> str:
    from .hardware import flavor

    rows = ["| Model | " + " | ".join(f"`{f}`" for f in flavors) + " |", "| --- |" + " --- |" * len(flavors)]
    for key in keys:
        cells = []
        for f in flavors:
            ok, why = ttrl_fit(key, flavor(f))
            cells.append(("fits: " if ok else "no: ") + why)
        rows.append(f"| {key} | " + " | ".join(cells) + " |")
    return "\n".join(rows) + "\n"


__all__ = ["Estimate", "Estimator", "StepCost", "ARMS", "ArmRate", "arm_rate", "arm_usd", "cheapest", "ttrl_fit",
           "large_model_table", "ttrl_table"]
