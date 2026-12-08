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
    kv_kb_per_token: float = 144.0 # KV cache per token, bf16: 2 x layers x kv_heads x head_dim x 2 bytes
    bytes_per_param: float = 2.0   # bf16

    @property
    def weights_gb(self) -> float:
        return self.weights_b * self.bytes_per_param

    def train_mem_gb(self) -> float:
        """Frozen bf16 base + activations for short sequences + small trainable side state."""
        return self.weights_gb * 1.15 + 3.0

    def vllm_mem_gb(self) -> float:
        """What vLLM needs to start: the weights, ~2 GB of runtime (activations, CUDA graphs), and KV cache for
        one 4k-token sequence, the floor of the context VLLMBackend fits (CAC prompts are about 3k tokens).
        Everything past that becomes the KV pool (kv_capacity_tokens)."""
        return self.weights_gb + 2.0 + 4096 * self.kv_kb_per_token / 1e6

    def kv_capacity_tokens(self, gpu_mem_gb: float, utilisation: float = 0.85) -> float:
        """Tokens vLLM can keep in flight: its share of memory minus weights and ~2 GB of runtime."""
        return max(0.0, gpu_mem_gb * utilisation - self.weights_gb - 2.0) * 1e6 / self.kv_kb_per_token

    def vllm_utilisation(self, gpu_mem_gb: float, cap: int = 16384) -> float:
        """The share of GPU memory vLLM is given; compounding.backends.VLLMBackend applies the same rule.
        0.85, or 0.92 when the model is big for the GPU and 0.85 would leave room for less than one full
        `cap`-token context (80% of the KV pool). CAC runs nothing else on the GPU."""
        if self.kv_capacity_tokens(gpu_mem_gb, 0.85) * 0.8 < cap:
            return 0.92
        return 0.85


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    ModelSpec("qwen3-4b", "Qwen/Qwen3-4B", 4.0, 4.0, 36, kv_kb_per_token=144),   # 36 x 8 KV heads x 128
    ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", 8.2, 8.2, 36, kv_kb_per_token=144),    # 36 x 8 KV heads x 128
    ModelSpec("qwen3-14b", "Qwen/Qwen3-14B", 14.8, 14.8, 40, kv_kb_per_token=160),  # 40 x 8 x 128
    ModelSpec("qwen3-32b", "Qwen/Qwen3-32B", 32.8, 32.8, 64, kv_kb_per_token=256),  # 64 x 8 x 128
    ModelSpec("gemma4-e4b", "google/gemma-4-E4B", 4.5, 8.0, 42),
    ModelSpec("gemma4-12b", "google/gemma-4-12B", 11.95, 11.95, 48),
    ModelSpec("gemma4-31b", "google/gemma-4-31B", 30.7, 30.7, 60),
]}


def model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"unknown model {key!r}; known: {sorted(MODELS)}") from None
