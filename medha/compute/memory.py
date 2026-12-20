"""Where a model's weights go and at what precision: one placement per (model, GPUs, host RAM), used by every
backend (HF training and judging, vLLM serving) and by the cost model, so a run never trains an adapter on one
set of weights and serves it on another.

The rule is precision first: 16-bit (bf16 where the GPU has it, fp16 before Ampere) whenever training and serving
both fit; otherwise NF4 (QLoRA: 4-bit NormalFloat with double quantisation, 16-bit compute, fp32 adapter weights;
Dettmers et al. 2023 found it matches 16-bit LoRA fine-tuning) for training, judging AND serving. AWQ builds stay
for adapter-free gates (`qwen3-*-awq` in compute.models): an adapter trained on NF4 weights and served on AWQ
weights would be judged on weights it was not trained against, so the expert-iteration path never mixes them.

Memory per GPU (GB), with W the parameters in billions and E the embedding + output-head parameters:
  16-bit weights      2 W
  NF4 weights         0.516 (W - E) + 2 E          (4 bits + ~0.13 bits of double-quantised constants a
                                                    parameter; embeddings and head stay 16-bit, as bitsandbytes
                                                    and vLLM leave them)
  training (HF)       weights x 1.1 + 3            (LoRA states, activations with checkpointing for a batch of
                                                    4 x ~700 tokens, logits only at answer positions), spread
                                                    over the GPUs with device_map when one is not enough
  vLLM                weights / tp + 4k-token KV / tp + 2 runtime
  adapter merge (CPU) 4 W x 1.1 of RAM            (fp32 merge, the precise one); otherwise vLLM's LoRA kernels

Override with MEDHA_QUANT=nf4 or MEDHA_QUANT=16bit (a run then records it in its placement).

Large models (18 Dec 2026):
  formats             a checkpoint already in FP8 or MXFP4 (compute.models weight_format) is served in that format only
                      (vLLM reads it from the checkpoint's config; NF4 on top is not a vLLM path), and only on GPUs with
                      compute capability 8.0+ (the `bf16` flag): FP8 runs natively on Ada / Hopper and through Marlin
                      weight-only kernels on Ampere, MXFP4 natively on Hopper / Blackwell. Its memory:
                        FP8      1.0 (W - E) + 2 E
                        MXFP4    the checkpoint's bytes (experts 4.25 bits, the rest bf16)
                      Training an adapter on them is refused (plan): the adapter would be trained on other weights than
                      the ones served. Use the 16-bit checkpoint (qwen3-30b-a3b, not qwen3-30b-a3b-fp8) for TTRL.
  mixture of experts  memory from the total parameters (weights_b), compute from the active ones (compute_b)
  tensor parallel     1 / 2 / 4 / 8. First up to the model's max_tp (2 for every model registered before, so each of
                      their placements is unchanged; 8 for the large models); only when no precision fits that way, and
                      the machine has more than two GPUs, again up to 8.
"""

from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass

from .models import MODELS, ModelSpec

NF4_BYTES = 0.516          # 4 bits + double-quantised absmax constants (~0.127 bits) a parameter
TRAIN_OVERHEAD_GB = 3.0
TRAIN_FACTOR = 1.1
TRAIN_SHARE = 0.80         # of a GPU's memory a training process may plan to fill (a margin: an OOM at hour 3 costs more than a split)
VLLM_SHARE = 0.92          # vLLM's ceiling (compute.models.ModelSpec.vllm_utilisation)
MERGE_RAM_FACTOR = 4 * 1.1 # fp32 copy of the weights plus the adapter, on the CPU
RAM_SHARE = 0.8


@dataclass(frozen=True)
class Placement:
    weights: str          # "16bit" | "nf4" | "fp8" | "mxfp4" (the last two: the checkpoint's own format)
    compute_dtype: str    # "bfloat16" | "float16"
    train_gpus: int       # GPUs the HF model is spread over (device_map "auto" with a per-GPU cap)
    vllm_tp: int          # tensor-parallel size for vLLM
    serve_adapter: str    # "merge" (fp32 merge on the CPU, served as 16-bit) | "lora" (vLLM LoRA kernels)
    weights_gb: float     # total, at this precision
    reason: str

    @property
    def quantized(self) -> bool:
        """Quantized by bitsandbytes at load time (NF4). An FP8 / MXFP4 checkpoint is not: vLLM and transformers read
        its format from its config."""
        return self.weights == "nf4"


NATIVE = ("fp8", "mxfp4")   # checkpoint formats served as they are


def precisions(spec: ModelSpec) -> tuple[str, ...]:
    """The precisions tried for `spec`, best first: 16-bit then NF4 for a bf16 checkpoint; only its own format for an
    FP8 or MXFP4 one."""
    return (spec.weight_format,) if spec.weight_format in NATIVE else ("16bit", "nf4")


def weights_gb(spec: ModelSpec, weights: str) -> float:
    if weights == "nf4":
        return NF4_BYTES * (spec.weights_b - spec.embed_b) + 2.0 * spec.embed_b
    if weights in NATIVE and spec.weight_format == weights:
        return spec.weights_gb
    if weights == "fp8":
        return 1.0 * (spec.weights_b - spec.embed_b) + 2.0 * spec.embed_b
    return 2.0 * spec.weights_b


def as_served(spec: ModelSpec, weights: str) -> ModelSpec:
    """The spec with its memory and compute at this precision, for the cost model and vLLM's context fit. NF4
    decodes weights on the fly (no fused kernel on a T4): compute x1.5, as for the AWQ builds. An FP8 / MXFP4
    checkpoint served in its own format is the registry's spec as it is."""
    if weights != "nf4":
        return spec
    return dataclasses.replace(spec, bytes_per_param=weights_gb(spec, "nf4") / spec.weights_b,
                               compute_b=spec.compute_b * 1.5)


def train_gb(spec: ModelSpec, weights: str) -> float:
    return weights_gb(spec, weights) * TRAIN_FACTOR + TRAIN_OVERHEAD_GB


def _train_gpus(spec: ModelSpec, weights: str, gpu_gb: float, gpus: int) -> int | None:
    """Fewest GPUs training fits on (the weights split by layer; activations follow the layers), or None."""
    need = train_gb(spec, weights)
    for n in range(1, gpus + 1):
        if need <= TRAIN_SHARE * gpu_gb * n:
            return n
    return None


def _splits(gpus: int, max_tp: int) -> int:
    """The largest tensor-parallel size tried: a power of two up to both."""
    return max([t for t in (1, 2, 4, 8) if t <= min(max(1, gpus), max_tp)])


def _vllm_tp(spec: ModelSpec, gpu_gb: float, gpus: int, long_answers: bool, max_tp: int | None = None) -> int | None:
    """ModelSpec.vllm_tp's rule at this precision, or None if no split fits."""
    top = _splits(gpus, spec.max_tp if max_tp is None else max_tp)
    if top <= 2:   # the rule every placement before 18 Dec was made by
        if spec.vllm_mem_gb(1) > VLLM_SHARE * gpu_gb and (gpus < 2 or spec.vllm_mem_gb(2) > VLLM_SHARE * gpu_gb):
            return None
        return spec.vllm_tp(gpu_gb, gpus, long_answers=long_answers, max_tp=max_tp)
    if not any(spec.vllm_mem_gb(t) <= VLLM_SHARE * gpu_gb for t in (1, 2, 4, 8) if t <= top):
        return None
    return spec.vllm_tp(gpu_gb, gpus, long_answers=long_answers, max_tp=top)


def _max_tps(spec: ModelSpec, gpus: int) -> tuple[int, ...]:
    """Tensor-parallel ceilings to try in turn: the model's own, then 8 when more than two GPUs could help."""
    return (spec.max_tp,) + ((8,) if gpus > 2 and spec.max_tp < 8 else ())


def _native_ok(weights: str, bf16: bool) -> str:
    """Why an FP8 / MXFP4 checkpoint cannot run here ("" when it can)."""
    if weights in NATIVE and not bf16:
        return f"{weights}: needs compute capability 8.0+ (Ampere or newer)"
    return ""


def plan(spec: ModelSpec, gpu_gb: float, gpus: int, bf16: bool, ram_gb: float, long_answers: bool = False,
         force: str | None = None) -> Placement:
    """The placement for `spec` on `gpus` GPUs of `gpu_gb` each, with `ram_gb` of host RAM."""
    dtype = "bfloat16" if bf16 else "float16"
    force = force if force is not None else os.environ.get("MEDHA_QUANT") or None
    if force not in (None, "nf4", "16bit"):
        raise ValueError(f"MEDHA_QUANT must be nf4 or 16bit, not {force!r}")
    if spec.weight_format in NATIVE:
        raise ValueError(f"{spec.key} is a {spec.weight_format} checkpoint: an adapter trained on it would not be "
                         f"trained on the weights served; train on its 16-bit checkpoint (serve_plan serves this one)")
    for max_tp in _max_tps(spec, gpus):
        p, tried = _plan(spec, gpu_gb, gpus, ram_gb, long_answers, force, dtype, max_tp)
        if p is not None:
            return p
    raise ValueError(f"{spec.key} fits no precision on {gpus} x {gpu_gb:.0f} GB: " + "; ".join(tried))


def _plan(spec, gpu_gb, gpus, ram_gb, long_answers, force, dtype, max_tp) -> tuple[Placement | None, list[str]]:
    tried = []
    top = _splits(gpus, max_tp)
    for weights in ("16bit", "nf4"):
        if force and weights != force:
            continue
        served = as_served(spec, weights)
        tg, tp = _train_gpus(spec, weights, gpu_gb, gpus), _vllm_tp(served, gpu_gb, gpus, long_answers, max_tp)
        if tg is None or tp is None:
            tried.append(f"{weights}: training needs ~{train_gb(spec, weights):.1f} GB, vLLM "
                         f"~{served.vllm_mem_gb(top):.1f} GB a GPU at tp={top}")
            continue
        merge = weights == "16bit" and MERGE_RAM_FACTOR * spec.weights_b <= RAM_SHARE * ram_gb
        why = ("16-bit fits" if weights == "16bit" else "16-bit does not fit (" + "; ".join(tried) + "): NF4 "
               "for training, judging and serving alike")
        if weights == "16bit" and not merge:
            why += f"; an fp32 merge needs ~{MERGE_RAM_FACTOR * spec.weights_b:.0f} GB of RAM: LoRA kernels"
        if tp > 2:
            why += f"; vLLM tensor parallel over {tp} GPUs"
        return Placement(weights, dtype, tg, tp, "merge" if merge else "lora", round(weights_gb(spec, weights), 2),
                         why + (f" (forced by MEDHA_QUANT={force})" if force else "")), tried
    return None, tried


def serve_plan(spec: ModelSpec, gpu_gb: float, gpus: int, bf16: bool, force: str | None = None) -> Placement:
    """The placement when the model is only served by vLLM (discovery: no training). 16-bit whenever vLLM fits, which
    plan() refuses when training would not fit too: Qwen3-8B on one 24 GB L4 is 16-bit here and NF4 there. An FP8 /
    MXFP4 checkpoint is served in its own format (MEDHA_QUANT does not apply to it)."""
    dtype = "bfloat16" if bf16 else "float16"
    native = spec.weight_format in NATIVE
    force = None if native else (force if force is not None else os.environ.get("MEDHA_QUANT") or None)
    tried: list[str] = []
    for max_tp in _max_tps(spec, gpus):
        tried = []
        top = _splits(gpus, max_tp)
        for weights in precisions(spec):
            if force and weights != force:
                continue
            if _native_ok(weights, bf16):
                tried.append(_native_ok(weights, bf16))
                continue
            served = as_served(spec, weights)
            tp = _vllm_tp(served, gpu_gb, gpus, long_answers=False, max_tp=max_tp)
            if tp is None:
                tried.append(f"{weights}: vLLM ~{served.vllm_mem_gb(top):.1f} GB a GPU at tp={top}")
                continue
            if native:
                why = f"serving only: the {weights} checkpoint as it is"
            else:
                why = "serving only: " + ("16-bit fits" if weights == "16bit" else "16-bit does not fit (" +
                                          "; ".join(tried) + "): NF4")
            if tp > 2:
                why += f"; vLLM tensor parallel over {tp} GPUs"
            return Placement(weights, dtype, 0, tp, "lora", round(weights_gb(spec, weights), 2), why)
    raise ValueError(f"{spec.key} cannot be served on {gpus} x {gpu_gb:.0f} GB: " + "; ".join(tried))


def serving_placement_for(hf_id: str, gpus: int | None = None) -> Placement | None:
    """This machine's serving-only placement for a registered model (None: no CUDA, or an unregistered model).
    gpus: place it on that many of this machine's GPUs (a mixed pool gives each model its own share)."""
    spec = next((m for m in MODELS.values() if m.hf_id == hf_id), None)
    gpu_gb, have, bf16, _ = host()
    if spec is None or have == 0:            # AWQ included (19 Dec: excluding it left a 32B-AWQ on one T4, tp=1)
        return None
    return serve_plan(spec, gpu_gb, have if gpus is None else max(1, min(gpus, have)), bf16)


def host() -> tuple[float, int, bool, float]:
    """(GB per GPU, GPUs, native bf16, host RAM GB) of this machine; (0, 0, False, RAM) without CUDA."""
    ram = 0.0
    try:
        ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        pass
    try:
        import torch

        if not torch.cuda.is_available():
            return 0.0, 0, False, ram
        from ..core.device import cuda_native_bf16

        return (torch.cuda.get_device_properties(0).total_memory / 1e9, torch.cuda.device_count(),
                cuda_native_bf16(), ram)
    except ImportError:
        return 0.0, 0, False, ram


def placement_for(hf_id: str, long_answers: bool = False) -> Placement | None:
    """This machine's placement for a registered model (None: no CUDA, or a model the registry does not know,
    which then loads as it always did). AWQ builds are already quantized and are served as they are."""
    spec = next((m for m in MODELS.values() if m.hf_id == hf_id), None)
    gpu_gb, gpus, bf16, ram = host()
    if spec is None or gpus == 0 or spec.key.endswith("-awq") or spec.weight_format in NATIVE:
        return None
    return plan(spec, gpu_gb, gpus, bf16, ram, long_answers)


def hf_load_kwargs(p: Placement | None, gpu_gb: float = 0.0) -> dict:
    """from_pretrained arguments for a placement (empty: the old single-device 16-bit load)."""
    if p is None:
        return {}
    import torch

    kw: dict = {}
    if p.quantized:
        from transformers import BitsAndBytesConfig

        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=getattr(torch, p.compute_dtype))
    kw["dtype"] = getattr(torch, p.compute_dtype)
    if p.quantized or p.train_gpus > 1:
        cap = f"{int(TRAIN_SHARE * gpu_gb)}GiB" if gpu_gb else None
        kw["device_map"] = "auto"
        if cap:
            kw["max_memory"] = {i: cap for i in range(p.train_gpus)}
    return kw


def needs_bitsandbytes(rung, flavors) -> bool:
    """Whether any expert-iteration step of `rung` would be placed in NF4 on one of `flavors` (the job installs
    bitsandbytes only then; every 4B rung runs exactly as before)."""
    for step in rung.steps:
        if step.kind not in ("selfplay", "discovery"):
            continue
        spec = MODELS[step.model]
        if spec.weight_format in NATIVE:
            continue
        for g in flavors:
            try:
                if plan(spec, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb).quantized:
                    return True
            except ValueError:
                continue
    return False


__all__ = ["Placement", "NATIVE", "precisions", "plan", "serve_plan", "serving_placement_for", "placement_for", "host", "hf_load_kwargs", "weights_gb", "train_gb", "as_served", "needs_bitsandbytes"]
