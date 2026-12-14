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
    embed_b: float = 0.0           # embedding + output-head parameters (stay 16-bit under NF4; compute.memory)

    @property
    def weights_gb(self) -> float:
        return self.weights_b * self.bytes_per_param

    def train_mem_gb(self) -> float:
        """Frozen bf16 base + activations for short sequences + small trainable side state."""
        return self.weights_gb * 1.15 + 3.0

    def vllm_mem_gb(self, tp: int = 1) -> float:
        """What vLLM needs on each GPU to start: its share of the weights, ~2 GB of runtime (activations, CUDA
        graphs), and its share of the KV cache for one 4k-token sequence, the floor of the context
        VLLMBackend fits (CAC prompts are about 3k tokens). The rest becomes the KV pool."""
        return (self.weights_gb + 4096 * self.kv_kb_per_token / 1e6) / tp + 2.0

    def kv_capacity_tokens(self, gpu_mem_gb: float, utilisation: float = 0.85, tp: int = 1) -> float:
        """Tokens vLLM can keep in flight across `tp` GPUs (tensor parallel): their share of memory minus the
        weights and ~2 GB of runtime on each."""
        return max(0.0, tp * (gpu_mem_gb * utilisation - 2.0) - self.weights_gb) * 1e6 / self.kv_kb_per_token

    def vllm_utilisation(self, gpu_mem_gb: float, cap: int = 16384, tp: int = 1) -> float:
        """The share of GPU memory vLLM is given; compounding.backends.VLLMBackend applies the same rule.
        0.85, or 0.92 when the model is big for the GPU and 0.85 would leave room for less than one full
        `cap`-token context (80% of the KV pool). CAC runs nothing else on the GPU."""
        if self.kv_capacity_tokens(gpu_mem_gb, 0.85, tp) * 0.8 < cap:
            return 0.92
        return 0.85

    def vllm_tp(self, gpu_mem_gb: float, gpus: int, cap: int = 16384, long_answers: bool = False) -> int:
        """GPUs vLLM splits the model over (tensor parallel); VLLMBackend applies the same rule. One, unless
        the model does not fit one GPU or would leave room for less than one full context there, and a
        second GPU is present (Kaggle gives two T4s): then two.

        long_answers (thinking mode, 4,096-token answers): two whenever a second GPU is present. Then the KV
        pool, not the weights, bounds throughput: on one T4 Qwen3-4B keeps ~22,600 tokens in flight, about 5
        reasoning answers at once, and the 9 Dec thinking gate was killed at Kaggle's limit (exit 137) after
        11.75 h with the second T4 idle. Split over both, ~100,800 tokens: about 24 answers at once."""
        one_fits = self.vllm_mem_gb(1) <= 0.92 * gpu_mem_gb
        roomy = self.kv_capacity_tokens(gpu_mem_gb, 0.92) * 0.8 >= cap
        if gpus < 2 or (one_fits and roomy and not long_answers):
            return 1
        return 2 if self.vllm_mem_gb(2) <= 0.92 * gpu_mem_gb else 1


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    # embed_b: vocabulary 151,936 x hidden size; Qwen3-4B ties its head to the embeddings, 8B and up do not
    ModelSpec("qwen3-4b", "Qwen/Qwen3-4B", 4.0, 4.0, 36, kv_kb_per_token=144, embed_b=0.39),     # 36 x 8 KV x 128
    ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", 8.2, 8.2, 36, kv_kb_per_token=144, embed_b=1.24),     # 36 x 8 KV x 128
    ModelSpec("qwen3-14b", "Qwen/Qwen3-14B", 14.8, 14.8, 40, kv_kb_per_token=160, embed_b=1.56),  # 40 x 8 x 128
    ModelSpec("qwen3-32b", "Qwen/Qwen3-32B", 32.8, 32.8, 64, kv_kb_per_token=256, embed_b=1.56),  # 64 x 8 x 128
    # Qwen's own 4-bit AWQ builds (Apache 2.0, like the bases): ~0.7 bytes a parameter with the fp16 embeddings
    # and scales. compute_b x1.5: dequantisation overhead where no Marlin kernel runs (T4); conservative elsewhere.
    *(ModelSpec(f"{k}-awq", f"{hf}-AWQ", b * 1.5, b, n, kv_kb_per_token=kv, bytes_per_param=0.7)
      for k, hf, b, n, kv in (("qwen3-4b", "Qwen/Qwen3-4B", 4.0, 36, 144), ("qwen3-8b", "Qwen/Qwen3-8B", 8.2, 36, 144),
                              ("qwen3-14b", "Qwen/Qwen3-14B", 14.8, 40, 160), ("qwen3-32b", "Qwen/Qwen3-32B", 32.8, 64, 256))),
    # two more 14B families for replication across lineages (expert iteration; compute.memory places them):
    # Qwen2.5-Coder-14B-Instruct (Apache 2.0; 48 layers, 8 KV heads x 128, vocabulary 152,064 x 5,120, untied)
    # and Phi-4 (MIT; 40 layers, 10 KV heads x 128, vocabulary 100,352 x 5,120, untied)
    ModelSpec("qwen25-coder-14b", "Qwen/Qwen2.5-Coder-14B-Instruct", 14.7, 14.7, 48, kv_kb_per_token=192,
              embed_b=1.56),
    ModelSpec("phi4-14b", "microsoft/phi-4", 14.7, 14.7, 40, kv_kb_per_token=200, embed_b=1.03),
    ModelSpec("gemma4-e4b", "google/gemma-4-E4B", 4.5, 8.0, 42),
    ModelSpec("gemma4-12b", "google/gemma-4-12B", 11.95, 11.95, 48),
    ModelSpec("gemma4-31b", "google/gemma-4-31B", 30.7, 30.7, 60),
]}


def model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"unknown model {key!r}; known: {sorted(MODELS)}") from None
