"""The size of each base model, as far as cost is concerned.

compute_b: parameters touched per token (sets FLOPs). weights_b: parameters held in GPU memory (sets the
memory floor and the bandwidth cost of each forward pass). layers: sets per-call kernel-launch overhead in
eager PyTorch. Gemma 4 sizes and layer counts are from the Gemma 4 model card (E4B: 4.5B effective, 8B with
embeddings, 42 layers; 12B: 11.95B, 48; 31B: 30.7B, 60).
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    compute_b: float
    weights_b: float
    layers: int
    bytes_per_param: float = 2.0   # bf16

    @property
    def weights_gb(self) -> float:
        return self.weights_b * self.bytes_per_param

    def train_mem_gb(self) -> float:
        """Frozen bf16 base + activations for short sequences + small trainable side state."""
        return self.weights_gb * 1.15 + 3.0

    def vllm_mem_gb(self) -> float:
        return self.weights_gb + 6.0   # KV cache for 16 short sequences plus CUDA graphs


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("qwen3-4b", "Qwen/Qwen3-4B", 4.0, 4.0, 36),
    ModelSpec("gemma4-e4b", "google/gemma-4-E4B", 4.5, 8.0, 42),
    ModelSpec("gemma4-12b", "google/gemma-4-12B", 11.95, 11.95, 48),
    ModelSpec("gemma4-31b", "google/gemma-4-31B", 30.7, 30.7, 60),
]}


def model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"unknown model {key!r}; known: {sorted(MODELS)}") from None
