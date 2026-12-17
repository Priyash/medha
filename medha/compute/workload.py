"""The work a run does, counted in model calls and tokens, so the time model can price it on any GPU.

The estimator builds one per step by formula (estimate.py): no profiling replay is needed for discovery or self-play.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields


@dataclass
class Workload:
    loads: int = 0              # model loads (each bench arm reloads the base)
    fwd_calls: int = 0          # no-grad forward passes
    fwd_tokens: int = 0         # sum of batch * padded length over them (bytes)
    train_calls: int = 0        # forward passes with gradients
    train_tokens: int = 0
    backward_calls: int = 0
    gen_calls: int = 0          # LLM backend calls (CAC); a batched call counts once
    gen_prompts: int = 0        # prompts over them (a batched call carries many)
    gen_seqs: int = 0           # sequences sampled over them (prompts x n)
    prompt_chars: int = 0       # sum of prompt lengths (each prefilled once, shared by its n samples)
    max_tokens: int = 0         # the per-sequence cap used
    wall_seconds: float = 0.0   # time the profiling replay took (CPU; for reference only)

    def __add__(self, other: "Workload") -> "Workload":
        out = Workload(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})
        out.max_tokens = max(self.max_tokens, other.max_tokens)
        return out

    def scaled(self, k: int) -> "Workload":
        out = Workload(**{f.name: getattr(self, f.name) * k for f in fields(self)})
        out.max_tokens = self.max_tokens
        return out

    def to_dict(self) -> dict:
        return asdict(self)


__all__ = ["Workload"]
