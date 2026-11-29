"""The methods compared in the fact-stream experiment.

The core is a 2x2 (recommended by the prior-art review): {supervised, dream distillation} x
{LoRA, sparse memory slots}, all with the same uniform replay. Around it: plain full finetuning
(the naive baseline), sparse finetuning without replay (Sparse Memory Finetuning, Lin et al. 2025),
and Medha's sleep, whose only difference from dream-sparse+replay is confidence-prioritised replay.
"""

from __future__ import annotations

from ..config import WriteConfig

METHODS: dict[str, dict] = {
    "sft-full": dict(objective="supervised", target="full", lr=1e-4),
    "sft-sparse": dict(objective="supervised", target="sparse"),
    "sft-lora+replay": dict(objective="supervised", target="lora", replay="random"),
    "sft-sparse+replay": dict(objective="supervised", target="sparse", replay="random"),
    "dream-lora+replay": dict(objective="dream", target="lora", replay="random"),
    "dream-sparse+replay": dict(objective="dream", target="sparse", replay="random"),
    "medha": dict(objective="dream", target="sparse", replay="weakest"),
    # research lead EDN: exact non-interference writes into appended slots, no replay
    "isolated-sft": dict(objective="supervised", target="isolated"),
    "isolated-dream": dict(objective="dream", target="isolated"),
}


def method_config(name: str, **overrides) -> WriteConfig:
    spec = dict(METHODS[name])
    spec.update(overrides)
    return WriteConfig(**spec)
