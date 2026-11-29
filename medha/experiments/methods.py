"""The methods compared in the fact-stream experiment.

The core is a 2x2 (recommended by the prior-art review): {supervised, dream distillation} x
{LoRA, sparse memory slots}, all with the same uniform replay. Around it: plain full finetuning
(the naive baseline), sparse finetuning without replay (Sparse Memory Finetuning, Lin et al. 2025),
the first Medha recipe (medha-v0: dream-sparse with confidence-prioritised replay), and the current one:
dream distillation into certified pattern-separated side slots (CPS), with no replay at all.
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
    "medha-v0": dict(objective="dream", target="sparse", replay="weakest"),
    # research lead CPS: certified pattern-separated side slots, no replay
    "cps-sft": dict(objective="supervised", target="certified"),
    "medha": dict(objective="dream", target="certified"),  # Medha's sleep: dream distillation into CPS slots
}


def method_config(name: str, **overrides) -> WriteConfig:
    spec = dict(METHODS[name])
    spec.update(overrides)
    return WriteConfig(**spec)
