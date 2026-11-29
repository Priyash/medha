"""Device selection and parameter freezing."""

from __future__ import annotations

import torch


def pick_device(prefer: str | None = None) -> str:
    if prefer:
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def pick_dtype(device: str) -> str:
    """Weights dtype for a frozen pretrained base: bf16 where the hardware has it (A100/H100, Apple M2+),
    fp16 on older GPUs such as Colab's T4, fp32 on CPU."""
    if device == "cpu":
        return "float32"
    if device.startswith("cuda"):
        return "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    try:
        torch.zeros(1, dtype=torch.bfloat16, device=device)
        return "bfloat16"
    except (RuntimeError, TypeError):
        return "float16"


class TrainOnly:
    """Context manager: inside it, only `keep` (and nothing else in `module`) receives gradients."""

    def __init__(self, module: torch.nn.Module, keep):
        self.module, self.keep = module, {id(p) for p in keep}

    def __enter__(self):
        self.flags = [(p, p.requires_grad) for p in self.module.parameters()]
        for p, _ in self.flags:
            p.requires_grad_(id(p) in self.keep)
        return self

    def __exit__(self, *exc):
        for p, flag in self.flags:
            p.requires_grad_(flag)
        return False
