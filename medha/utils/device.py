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
