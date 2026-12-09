"""All configuration in one place: the cortex, a single write (consolidation), and the brain."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

from .tokenizer import VOCAB_SIZE


@dataclass
class CortexConfig:
    vocab_size: int = VOCAB_SIZE
    d_model: int = 128
    n_layer: int = 3
    n_head: int = 4
    ffn_mult: float = 3.0
    max_len: int = 64
    rope_base: float = 10000.0
    mem_slots: int = 2048    # 0 disables the sparse memory layer
    mem_topk: int = 8
    mem_layer: int = -1      # block that carries the memory layer; -1 = middle block

    def to_dict(self) -> dict:
        return asdict(self)


PRESETS = {
    "tiny": dict(d_model=128, n_layer=3, n_head=4, ffn_mult=3.0, max_len=64, mem_slots=2048),    # ~1.2M params, CPU lab
    "small": dict(d_model=256, n_layer=6, n_head=8, ffn_mult=3.0, max_len=256, mem_slots=8192),  # ~10M params, laptop
    "mac": dict(d_model=512, n_layer=8, n_head=8, ffn_mult=3.0, max_len=512, mem_slots=16384),   # ~35M params, M2 Max
}


@dataclass
class WriteConfig:
    """One consolidation: how new knowledge is written into weights."""

    objective: str = "dream"      # "supervised" (train on answers) | "dream" (distil the in-context self)
    teacher: str = "original"     # "original": the frozen base model teaches and anchors every write
                                  # (O'Neill et al. 2026: frozen teacher 54% vs self-teacher 21% retention)
                                  # "prewrite": the model as it was just before this write
    target: str = "sparse"        # "full" | "lora" | "sparse" (memory slots) | "overlay" (private slots)
    steps: int = 20
    max_steps: int = 0            # >steps: keep training (checking every 5 steps) until the new memory is recalled
    lr: float | None = None       # None = the target's default
    samples_per_query: int = 3
    onpolicy_frac: float = 0.5
    temperature: float = 1.0
    max_new: int = 10
    topt: int = 64                # memory slots per write (sparse / overlay)
    cps_delta: float = 0.02       # certified target: radius margin above the closest preserved address
    cps_cover: str = "all"        # certified target: answer offsets that get slots ("all" or "wrong")
    cps_conjunctive: bool = True  # certified target: later answer offsets open only after the subject gate
    cps_floor: float = 0.8        # certified target: minimum radius of those conditional slots
    cps_context: int = 2          # certified target: positions joined into one address (2 = this + previous)
    cps_key: str = "answer"       # certified target: where the subject gate is keyed: "answer" (the answer start,
                                  # tied to the phrasing) or "subject" (the subject's last token; Item.subject)
    cps_subject_floor: float = 0.3  # cps_key="subject": minimum radius of the conditional answer slots
    cps_siblings: int = 48        # certified target: re-spelled copies of background prompts added to the bank
    lora_rank: int = 8
    anchor_weight: float = 4.0    # drift budget: KL to the pre-write model on background prompts
    anchor_batch: int = 16
    replay: str = "none"          # "none" | "random" | "weakest" (metacognitive)
    replay_items: int = 4
    replay_candidates: int = 8
    grad_clip: float = 1.0

    def to_dict(self) -> dict:
        return asdict(self)


def _shared_default() -> WriteConfig:
    return WriteConfig(objective="dream", target="certified", replay="none", max_steps=60)


def _private_default() -> WriteConfig:
    return WriteConfig(objective="dream", target="overlay", replay="weakest")


@dataclass
class BrainConfig:
    shared_write: WriteConfig = field(default_factory=_shared_default)
    private_write: WriteConfig = field(default_factory=_private_default)
    retrieval_threshold: float = 0.5   # n-gram similarity needed to read a memory into context
    abstain_below: float = 0.30        # say "I don't know" below this confidence
    gate_max_drop: float = 0.10        # allowed drop in recall of already-consolidated memories
    gate_max_background_drop: float = 0.03
    keep_versions: int = 5
