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
    id: str               # the `--flavor` / `flavor=` identifier
    gpu: str
    gpus: int
    mem_gb: float         # per GPU
    usd_per_hour: float   # whole flavor
    tflops: float         # peak dense bf16 per GPU
    tbps: float           # HBM bandwidth per GPU, TB/s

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


def flavor(fid: str) -> Flavor:
    try:
        return FLAVORS[fid]
    except KeyError:
        raise ValueError(f"unknown flavor {fid!r}; known: {sorted(FLAVORS)}") from None
