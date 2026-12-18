"""Hugging Face Jobs hardware: what each flavor costs and how fast it is.

Prices: huggingface.co/docs/hub/jobs-pricing (read 2026-12-01). Billing is per minute while a Job is
Starting or Running. Throughput figures are vendor peak dense bf16 (fp16 on T4) and HBM bandwidth per GPU;
the time model applies utilisation factors to them, so only their ratios matter much.
Re-check prices with `hf jobs hardware` before a large run.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Flavor:
    id: str               # the `--flavor` / `flavor=` identifier (HF Jobs) or provider-gpu label (others)
    gpu: str
    gpus: int
    mem_gb: float         # per GPU
    usd_per_hour: float   # whole flavor
    tflops: float         # peak dense bf16 per GPU
    tbps: float           # HBM bandwidth per GPU, TB/s
    provider: str = "hf-jobs"
    guaranteed: bool = True   # on-demand and never preempted once running
    session_hours: float = 0  # hard cap on one session (0: none); longer runs must resume across sessions
    note: str = ""
    ram_gb: float = 0.0       # host RAM (0: not recorded; compute.memory then assumes 4 GB a GPU GB)

    @property
    def host_ram_gb(self) -> float:
        return self.ram_gb or 4 * self.total_mem_gb

    @property
    def bf16(self) -> bool:
        """Native bf16 (compute capability 8.0+): not on a T4 or a V100."""
        return self.gpu not in ("T4", "V100")

    @property
    def total_mem_gb(self) -> float:
        return self.mem_gb * self.gpus

    @property
    def usd_per_minute(self) -> float:
        return self.usd_per_hour / 60


FLAVORS: dict[str, Flavor] = {f.id: f for f in [
    Flavor("t4-small", "T4", 1, 16, 0.40, 65, 0.32),
    Flavor("t4-medium", "T4", 1, 16, 0.60, 65, 0.32),
    Flavor("l4x1", "L4", 1, 24, 0.80, 121, 0.30),
    Flavor("l4x4", "L4", 4, 24, 3.80, 121, 0.30),
    Flavor("a10g-small", "A10G", 1, 24, 1.00, 70, 0.60),
    Flavor("a10g-large", "A10G", 1, 24, 1.50, 70, 0.60),
    Flavor("a10g-largex2", "A10G", 2, 24, 3.00, 70, 0.60),
    Flavor("l40sx1", "L40S", 1, 48, 1.80, 362, 0.86),
    Flavor("l40sx4", "L40S", 4, 48, 8.30, 362, 0.86),
    Flavor("a100-large", "A100 80GB", 1, 80, 2.50, 312, 2.0),
    Flavor("a100x4", "A100 80GB", 4, 80, 10.00, 312, 2.0),
    Flavor("rtx-pro-6000", "RTX PRO 6000", 1, 96, 2.75, 500, 1.8),
    Flavor("rtx-pro-6000x2", "RTX PRO 6000", 2, 96, 5.50, 500, 1.8),
    Flavor("h200", "H200", 1, 141, 5.00, 989, 4.8),
    Flavor("h200x2", "H200", 2, 141, 10.00, 989, 4.8),
]}


# Other places to run the same plan (read 2026-12-03; marketplace prices move daily). Used by
# `hf_job.py compare`; only HF Jobs has a launcher here.
OTHER: dict[str, Flavor] = {f.id: f for f in [
    Flavor("thunder-a6000", "RTX A6000", 1, 48, 0.35, 155, 0.768, "Thunder Compute",
           note="never preempted, per-minute; GPU attached over the network (adds latency per CUDA call)"),
    Flavor("thunder-a100", "A100 80GB", 1, 80, 1.09, 312, 1.94, "Thunder Compute",
           note="never preempted, per-minute; GPU attached over the network"),
    Flavor("vast-a6000", "RTX A6000", 1, 48, 0.45, 155, 0.768, "Vast.ai",
           note="on-demand rental, marketplace host; pick a verified datacenter host"),
    Flavor("runpod-a40", "A40", 1, 48, 0.59, 150, 0.696, "RunPod", note="Secure Cloud, per-second"),
    Flavor("runpod-a6000", "RTX A6000", 1, 48, 0.69, 155, 0.768, "RunPod", note="Secure Cloud, per-second"),
    Flavor("runpod-l40s", "L40S", 1, 48, 1.09, 362, 0.86, "RunPod", note="Secure Cloud, per-second"),
    Flavor("runpod-a100", "A100 80GB", 1, 80, 2.09, 312, 1.94, "RunPod", note="Secure Cloud, per-second"),
    Flavor("colab-t4", "T4", 1, 15, 0.12, 65, 0.32, "Colab (compute units)", False, 24,
           "1.19 units/h at $0.10/unit; GPU type not reserved; background runs up to 24 h on Pro+", 12.7),
    Flavor("colab-l4", "L4", 1, 22.5, 0.17, 121, 0.30, "Colab (compute units)", False, 24,
           "1.71 units/h; not reserved", 53),
    Flavor("colab-a100", "A100 40GB", 1, 40, 0.54, 312, 1.555, "Colab (compute units)", False, 24,
           "5.4 units/h; not reserved, often unavailable", 83),
    Flavor("kaggle-t4", "T4", 2, 16, 0.0, 65, 0.32, "Kaggle (free)", False, 12,
           "2x T4 per session (training uses one; vLLM splits a model too big for one), ~30 GPU-h/week quota, "
           "12 h sessions", 31),
    Flavor("mac-m2max", "M2 Max", 1, 32, 0.0, 27, 0.40, "your MacBook", True, 0,
           "unified memory; MPS bf16 for benches, MLX for CAC (no vLLM)"),
]}


# Multi-GPU HF Jobs flavors for the large models (compute.models LARGE) whose existence and price this repository
# has NOT verified (no network when they were added, 18 Dec 2026). Prices are a linear extrapolation of the verified
# per-GPU price above (h200: $5.00 a GPU-hour, as h200x2 is; a100x4: $2.50 a GPU-hour), so treat them as a guess.
# Kept out of FLAVORS so no default listing, `estimate` sweep or launch uses them; `flavor()` finds them for an
# explicit estimate, and `hf_job.py check --flavor` prints the live price. Move an entry into FLAVORS once checked.
UNVERIFIED: dict[str, Flavor] = {f.id: f for f in [
    Flavor("h200x4", "H200", 4, 141, 20.00, 989, 4.8, note="price unverified: 4 x the h200 price"),
    Flavor("h200x8", "H200", 8, 141, 40.00, 989, 4.8, note="price unverified: 8 x the h200 price"),
    Flavor("a100x8", "A100 80GB", 8, 80, 20.00, 312, 2.0, note="price unverified: 2 x the a100x4 price"),
]}


def price_verified(fid: str) -> bool:
    return fid not in UNVERIFIED


def flavor(fid: str) -> Flavor:
    for table in (FLAVORS, OTHER, UNVERIFIED):
        if fid in table:
            return table[fid]
    raise ValueError(f"unknown flavor {fid!r}; known: {sorted(FLAVORS) + sorted(OTHER) + sorted(UNVERIFIED)}")
