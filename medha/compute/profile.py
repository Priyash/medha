"""Count the work a run does, without a GPU.

A bench run is replayed on a tiny stand-in model with a byte tokenizer; every forward pass through the
backbone is recorded (batch x padded length, with or without gradients) and every backward pass counted.
Those counts do not depend on the model's size, so they are measured once and priced for any base and GPU.
Token counts are in bytes; the time model converts them with a chars-per-token ratio.

Caveat: the stand-in learns more slowly than a real base, so early-stopping writes run closer to their
maximum steps. Counts are therefore conservative (an upper-leaning estimate), which is the safe side for a
budget.

A CAC run is replayed with the scripted backend, recording each generate call (prompt length, samples,
token cap). Generated lengths are not observable this way; the time model brackets them.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch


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


class ProfileStore:
    """Workloads keyed by `Step.profile_key(arm)`, kept in a JSON file in the repo."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def get(self, key: str) -> Workload | None:
        return Workload(**self.data[key]) if key in self.data else None

    def put(self, key: str, w: Workload):
        self.data[key] = w.to_dict()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.data, indent=1, sort_keys=True))


class BackboneCounter(contextlib.AbstractContextManager):
    """Patches PretrainedCortex.forward and Tensor.backward for the duration of the block."""

    def __init__(self, w: Workload):
        self.w = w

    def __enter__(self):
        from ..cortex.pretrained import PretrainedCortex

        w, self._cls = self.w, PretrainedCortex
        self._fwd, self._bwd = PretrainedCortex.forward, torch.Tensor.backward
        fwd, bwd = self._fwd, self._bwd

        def forward(model, idx, *a, **k):
            n = int(idx.numel())
            if torch.is_grad_enabled():
                w.train_calls, w.train_tokens = w.train_calls + 1, w.train_tokens + n
            else:
                w.fwd_calls, w.fwd_tokens = w.fwd_calls + 1, w.fwd_tokens + n
            return fwd(model, idx, *a, **k)

        def backward(t, *a, **k):
            w.backward_calls += 1
            return bwd(t, *a, **k)

        PretrainedCortex.forward, torch.Tensor.backward = forward, backward
        return self

    def __exit__(self, *exc):
        self._cls.forward, torch.Tensor.backward = self._fwd, self._bwd
        return False


class CountingBackend:
    """Wraps a CAC backend and records every generate call."""

    name = "scripted"

    def __init__(self, inner, w: Workload):
        self.inner, self.w = inner, w

    def __getattr__(self, item):
        return getattr(self.inner, item)

    def _count(self, prompts, n, max_tokens):
        self.w.gen_calls += 1
        self.w.gen_prompts += len(prompts)
        self.w.gen_seqs += n * len(prompts)
        self.w.prompt_chars += sum(len(p) for p in prompts)
        self.w.max_tokens = max(self.w.max_tokens, max_tokens)

    def generate(self, prompt, n, max_tokens, temperature):
        self._count([prompt], n, max_tokens)
        return self.inner.generate(prompt, n, max_tokens, temperature)

    def generate_batch(self, prompts, n, max_tokens, temperature):
        if prompts:
            self._count(prompts, n, max_tokens)
        return [self.inner.generate(p, n, max_tokens, temperature) for p in prompts]


__all__ = ["Workload", "ProfileStore", "BackboneCounter", "CountingBackend"]
