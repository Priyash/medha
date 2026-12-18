"""The size of each base model, as far as cost is concerned.

compute_b: parameters touched per token (sets FLOPs; for a mixture of experts, the ACTIVE parameters). weights_b:
parameters held in GPU memory (sets the memory floor and the bandwidth cost of each forward pass; for a mixture of
experts, ALL of them). layers: sets per-call kernel-launch overhead in eager PyTorch. Gemma 4 sizes and layer counts are
from the Gemma 4 model card (E4B: 4.5B effective, 8B with embeddings, 42 layers; 12B: 11.95B, 48; 31B: 30.7B, 60).

Large models (added 18 Dec 2026, for discovery arms on one or more H200 / A100 class GPUs). Numbers are from the model
cards and config.json files as remembered offline (no network when they were entered); each entry says where a number
is derived rather than read, and every one should be re-checked against config.json before a paid run (`hf_job.py
check` fetches the repo). weight_format is the checkpoint's own format: "16bit" (bf16), "fp8" (block-wise FP8 weights,
embeddings, output head and norms left in bf16, as Qwen's -FP8 and DeepSeek's checkpoints store them), "mxfp4" (the
MoE expert weights in OCP MXFP4: 4-bit values + an 8-bit scale per 32, so 4.25 bits; attention, router and embeddings in
bf16, as gpt-oss ships), "awq". compute.memory serves an fp8 / mxfp4 checkpoint only in its own format (no NF4 on top).

kv_kb_per_token = 2 (K and V) x layers x KV heads x head dim x 2 bytes / 1024. kv_heads (0: not recorded, legacy) lets
the planner charge vLLM's KV replication once tensor parallel exceeds the KV heads (each GPU then holds a full copy of
its head): Qwen3 MoE models have 4 KV heads, so at tp=8 the cache is stored twice. DeepSeek's MLA caches one latent
(512 + 64 rope dims) per layer that every tensor-parallel rank keeps whole: kv_heads=1.

max_tp: the largest tensor-parallel split vLLM placement considers first. 2 for every model registered before
18 Dec (their placements are pinned by tests; compute.memory still tries 4 and 8 for them when nothing fits on 2),
8 for the large models.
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
    weight_format: str = "16bit"   # the checkpoint's format: "16bit" | "awq" | "fp8" | "mxfp4"
    experts: int = 0               # routed experts a MoE layer has (0: dense)
    active_experts: int = 0        # routed experts each token uses
    kv_heads: int = 0              # KV heads (0: not recorded; no replication charged under tensor parallel)
    max_tp: int = 2                # largest tensor-parallel split tried first (module docstring)
    license: str = "apache-2.0"    # of the weights (medha.core.licenses gates loading on its own list)

    @property
    def weights_gb(self) -> float:
        return self.weights_b * self.bytes_per_param

    @property
    def moe(self) -> bool:
        return self.experts > 0

    def expert_share(self) -> float:
        """Share of the weight BYTES that sit in routed experts (0 for a dense model). Derived from total and active
        parameters: one expert holds e = (total - active) / (experts - active_experts) parameters, so the experts hold
        experts x e. The bf16 parts (attention, embeddings) are a little heavier per parameter than 4-bit experts;
        ignored (it makes the share slightly high, so small-batch reads slightly low)."""
        if not self.moe:
            return 0.0
        per_expert = (self.weights_b - self.compute_b) / (self.experts - self.active_experts)
        return min(1.0, self.experts * per_expert / self.weights_b)

    def weights_read_gb(self, batch: float) -> float:
        """Weight bytes one decode step reads with `batch` sequences in flight. Dense: all of them. MoE: the shared
        part plus the experts at least one token in the batch routes to, 1 - (1 - k/E)^batch of them on average (uniform
        routing; real routers are skewed, which touches fewer). At 64 sequences a Qwen3 MoE layer touches ~98% of its
        experts, so a big batch reads nearly everything while compute stays at the active parameters."""
        if not self.moe:
            return self.weights_gb
        touched = 1.0 - (1.0 - self.active_experts / self.experts) ** max(1.0, batch)
        s = self.expert_share()
        return self.weights_gb * ((1.0 - s) + s * touched)

    def kv_replication(self, tp: int) -> float:
        """How many copies of each KV head tensor parallel stores across its `tp` GPUs (1 when unknown)."""
        if not self.kv_heads or tp <= self.kv_heads:
            return 1.0
        return tp / self.kv_heads

    def train_mem_gb(self) -> float:
        """Frozen bf16 base + activations for short sequences + small trainable side state."""
        return self.weights_gb * 1.15 + 3.0

    def vllm_mem_gb(self, tp: int = 1) -> float:
        """What vLLM needs on each GPU to start: its share of the weights, ~2 GB of runtime (activations, CUDA
        graphs), and its share of the KV cache for one 4k-token sequence, the floor of the context
        VLLMBackend fits (CAC prompts are about 3k tokens). The rest becomes the KV pool."""
        r = self.kv_replication(tp)
        if r == 1.0:
            return (self.weights_gb + 4096 * self.kv_kb_per_token / 1e6) / tp + 2.0
        return (self.weights_gb + 4096 * self.kv_kb_per_token * r / 1e6) / tp + 2.0

    def kv_capacity_tokens(self, gpu_mem_gb: float, utilisation: float = 0.85, tp: int = 1) -> float:
        """Tokens vLLM can keep in flight across `tp` GPUs (tensor parallel): their share of memory minus the
        weights and ~2 GB of runtime on each (divided by the KV replication when tp exceeds the KV heads)."""
        pool = max(0.0, tp * (gpu_mem_gb * utilisation - 2.0) - self.weights_gb) * 1e6
        r = self.kv_replication(tp)
        return pool / self.kv_kb_per_token if r == 1.0 else pool / (self.kv_kb_per_token * r)

    def vllm_utilisation(self, gpu_mem_gb: float, cap: int = 16384, tp: int = 1) -> float:
        """The share of GPU memory vLLM is given; compounding.backends.VLLMBackend applies the same rule.
        0.85, or 0.92 when the model is big for the GPU and 0.85 would leave room for less than one full
        `cap`-token context (80% of the KV pool). CAC runs nothing else on the GPU."""
        if self.kv_capacity_tokens(gpu_mem_gb, 0.85, tp) * 0.8 < cap:
            return 0.92
        return 0.85

    def vllm_tp(self, gpu_mem_gb: float, gpus: int, cap: int = 16384, long_answers: bool = False,
                max_tp: int | None = None) -> int:
        """GPUs vLLM splits the model over (tensor parallel); VLLMBackend applies the same rule. One, unless
        the model does not fit one GPU or would leave room for less than one full context there, and a
        second GPU is present (Kaggle gives two T4s): then two.

        long_answers (thinking mode, 4,096-token answers): two whenever a second GPU is present. Then the KV
        pool, not the weights, bounds throughput: on one T4 Qwen3-4B keeps ~22,600 tokens in flight, about 5
        reasoning answers at once, and the 9 Dec thinking gate was killed at Kaggle's limit (exit 137) after
        11.75 h with the second T4 idle. Split over both, ~100,800 tokens: about 24 answers at once.

        max_tp (default: the model's own, 2 for every model registered before 18 Dec, so their splits are
        unchanged) > 2 also tries 4 and 8 (vLLM needs a power of two dividing the attention heads): the fewest
        GPUs that fit AND leave room for one full context, else the most that fit."""
        mt = self.max_tp if max_tp is None else max_tp
        one_fits = self.vllm_mem_gb(1) <= 0.92 * gpu_mem_gb
        roomy = self.kv_capacity_tokens(gpu_mem_gb, 0.92) * 0.8 >= cap
        if gpus < 2 or (one_fits and roomy and not long_answers):
            return 1
        if mt <= 2:
            return 2 if self.vllm_mem_gb(2) <= 0.92 * gpu_mem_gb else 1
        fit = [t for t in (2, 4, 8) if t <= min(gpus, mt) and self.vllm_mem_gb(t) <= 0.92 * gpu_mem_gb]
        if not fit:
            return 1
        room = [t for t in fit if self.kv_capacity_tokens(gpu_mem_gb, 0.92, t) * 0.8 >= cap]
        return room[0] if room else fit[-1]


def _fp8_bytes(weights_b: float, embed_b: float) -> float:
    """Bytes a parameter for a block-wise FP8 checkpoint: 1 byte (the per-128x128-block scales are negligible), with
    the embeddings and output head left in bf16."""
    return ((weights_b - embed_b) * 1.0 + 2.0 * embed_b) / weights_b


MODELS: dict[str, ModelSpec] = {m.key: m for m in [
    # embed_b: vocabulary 151,936 x hidden size; Qwen3-4B ties its head to the embeddings, 8B and up do not
    ModelSpec("qwen3-4b", "Qwen/Qwen3-4B", 4.0, 4.0, 36, kv_kb_per_token=144, embed_b=0.39),     # 36 x 8 KV x 128
    ModelSpec("qwen3-8b", "Qwen/Qwen3-8B", 8.2, 8.2, 36, kv_kb_per_token=144, embed_b=1.24),     # 36 x 8 KV x 128
    ModelSpec("qwen3-14b", "Qwen/Qwen3-14B", 14.8, 14.8, 40, kv_kb_per_token=160, embed_b=1.56),  # 40 x 8 x 128
    ModelSpec("qwen3-32b", "Qwen/Qwen3-32B", 32.8, 32.8, 64, kv_kb_per_token=256, embed_b=1.56),  # 64 x 8 x 128
    # Qwen's own 4-bit AWQ builds (Apache 2.0, like the bases): ~0.7 bytes a parameter with the fp16 embeddings
    # and scales. compute_b x1.5: dequantisation overhead where no Marlin kernel runs (T4); conservative elsewhere.
    *(ModelSpec(f"{k}-awq", f"{hf}-AWQ", b * 1.5, b, n, kv_kb_per_token=kv, bytes_per_param=0.7, weight_format="awq")
      for k, hf, b, n, kv in (("qwen3-4b", "Qwen/Qwen3-4B", 4.0, 36, 144), ("qwen3-8b", "Qwen/Qwen3-8B", 8.2, 36, 144),
                              ("qwen3-14b", "Qwen/Qwen3-14B", 14.8, 40, 160), ("qwen3-32b", "Qwen/Qwen3-32B", 32.8, 64, 256))),
    # two more 14B families for replication across lineages (expert iteration; compute.memory places them):
    # Qwen2.5-Coder-14B-Instruct (Apache 2.0; 48 layers, 8 KV heads x 128, vocabulary 152,064 x 5,120, untied)
    # and Phi-4 (MIT; 40 layers, 10 KV heads x 128, vocabulary 100,352 x 5,120, untied)
    ModelSpec("qwen25-coder-14b", "Qwen/Qwen2.5-Coder-14B-Instruct", 14.7, 14.7, 48, kv_kb_per_token=192,
              embed_b=1.56),
    ModelSpec("phi4-14b", "microsoft/phi-4", 14.7, 14.7, 40, kv_kb_per_token=200, embed_b=1.03, license="mit"),
    ModelSpec("gemma4-e4b", "google/gemma-4-E4B", 4.5, 8.0, 42),
    ModelSpec("gemma4-12b", "google/gemma-4-12B", 11.95, 11.95, 48),
    ModelSpec("gemma4-31b", "google/gemma-4-31B", 30.7, 30.7, 60),

    # ------------------------------------------------------------------ large models (18 Dec 2026; max_tp 8)
    # Qwen3-32B in Qwen's FP8 build: one L40S / RTX PRO 6000 / A100 instead of two (dense; 64 layers, 8 KV x 128)
    ModelSpec("qwen3-32b-fp8", "Qwen/Qwen3-32B-FP8", 32.8, 32.8, 64, kv_kb_per_token=256, embed_b=1.56,
              bytes_per_param=_fp8_bytes(32.8, 1.56), weight_format="fp8", kv_heads=8, max_tp=8),
    # Qwen2.5-Coder-32B-Instruct (Apache 2.0): 32.5B (31.0B without embeddings), 64 layers, 40 Q / 8 KV heads x 128,
    # vocabulary 152,064 x 5,120, untied: embed_b = 2 x 0.78
    ModelSpec("qwen25-coder-32b", "Qwen/Qwen2.5-Coder-32B-Instruct", 32.5, 32.5, 64, kv_kb_per_token=256,
              embed_b=1.56, kv_heads=8, max_tp=8),
    # DeepSeek-R1-Distill-Qwen-32B (MIT; Qwen2.5-32B architecture: 64 layers, 40 Q / 8 KV x 128, vocabulary 152,064 x
    # 5,120, untied). A reasoning model: it always thinks, so its answers are long (price it with thinking tokens)
    ModelSpec("r1-distill-qwen-32b", "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B", 32.8, 32.8, 64, kv_kb_per_token=256,
              embed_b=1.56, kv_heads=8, max_tp=8, license="mit"),
    # Qwen3-30B-A3B (Apache 2.0; MoE): 30.5B total, 3.3B active, 48 layers, 32 Q / 4 KV heads x 128, 128 experts with
    # 8 active, hidden 2,048, vocabulary 151,936, untied: embed_b = 2 x 0.31. KV 2 x 48 x 4 x 128 x 2 B = 96 KiB
    ModelSpec("qwen3-30b-a3b", "Qwen/Qwen3-30B-A3B", 3.3, 30.5, 48, kv_kb_per_token=96, embed_b=0.62,
              experts=128, active_experts=8, kv_heads=4, max_tp=8),
    ModelSpec("qwen3-30b-a3b-fp8", "Qwen/Qwen3-30B-A3B-FP8", 3.3, 30.5, 48, kv_kb_per_token=96, embed_b=0.62,
              bytes_per_param=_fp8_bytes(30.5, 0.62), weight_format="fp8", experts=128, active_experts=8, kv_heads=4,
              max_tp=8),
    # Qwen3-Coder-30B-A3B-Instruct (Apache 2.0): the same architecture as Qwen3-30B-A3B (30.5B / 3.3B, 48 layers,
    # 32 Q / 4 KV, 128 experts, 8 active), non-thinking only, 256k native context
    ModelSpec("qwen3-coder-30b-a3b", "Qwen/Qwen3-Coder-30B-A3B-Instruct", 3.3, 30.5, 48, kv_kb_per_token=96,
              embed_b=0.62, experts=128, active_experts=8, kv_heads=4, max_tp=8),
    ModelSpec("qwen3-coder-30b-a3b-fp8", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", 3.3, 30.5, 48, kv_kb_per_token=96,
              embed_b=0.62, bytes_per_param=_fp8_bytes(30.5, 0.62), weight_format="fp8", experts=128,
              active_experts=8, kv_heads=4, max_tp=8),
    # Qwen3-235B-A22B (Apache 2.0; MoE) in Qwen's FP8 build: 235B total, 22B active, 94 layers, 64 Q / 4 KV heads x
    # 128, 128 experts with 8 active, hidden 4,096, vocabulary 151,936, untied: embed_b = 2 x 0.62.
    # KV 2 x 94 x 4 x 128 x 2 B = 188 KiB. ~236 GB of weights: two H200s, not one
    ModelSpec("qwen3-235b-a22b-fp8", "Qwen/Qwen3-235B-A22B-FP8", 22.0, 235.0, 94, kv_kb_per_token=188, embed_b=1.24,
              bytes_per_param=_fp8_bytes(235.0, 1.24), weight_format="fp8", experts=128, active_experts=8,
              kv_heads=4, max_tp=8),
    # Qwen3-Coder-480B-A35B-Instruct (Apache 2.0; MoE) in Qwen's FP8 build: 480B total, 35B active, 62 layers,
    # 96 Q / 8 KV heads x 128, 160 experts with 8 active (model card). Hidden 6,144 and so embed_b = 2 x 151,936 x
    # 6,144 = 1.87B are from memory: UNVERIFIED offline. ~482 GB: four H200s at least
    ModelSpec("qwen3-coder-480b-a35b-fp8", "Qwen/Qwen3-Coder-480B-A35B-Instruct-FP8", 35.0, 480.0, 62,
              kv_kb_per_token=248, embed_b=1.87, bytes_per_param=_fp8_bytes(480.0, 1.87), weight_format="fp8",
              experts=160, active_experts=8, kv_heads=8, max_tp=8),
    # gpt-oss (Apache 2.0; MoE, MXFP4 experts), from OpenAI's model card table: 120b: 36 layers, 116.83B total,
    # 5.13B active, 128 experts with 4 active, checkpoint 60.8 GiB (= 65.3 GB); 20b: 24 layers, 20.91B total, 3.61B
    # active, 32 experts with 4 active, 12.8 GiB (= 13.7 GB). Both: hidden 2,880, 64 Q / 8 KV heads x 64, vocabulary
    # 201,088 (embedding + unembedding 1.16B). bytes_per_param = checkpoint bytes / parameters.
    # KV 2 x layers x 8 x 64 x 2 B = 2 KiB a layer, charged on every layer (conservative: half the layers use a
    # 128-token sliding window, which vLLM's hybrid allocator stores for the window only, ~half the cache at length).
    # MXFP4 runs natively on Hopper / Blackwell; on Ampere vLLM dequantises through Marlin kernels (UNVERIFIED speed);
    # gpt-oss always writes a reasoning channel first (reasoning effort low / medium / high): price its answers longer
    ModelSpec("gpt-oss-20b", "openai/gpt-oss-20b", 3.61, 20.91, 24, kv_kb_per_token=48, embed_b=1.16,
              bytes_per_param=12.8 * 1.073741824 / 20.91, weight_format="mxfp4", experts=32, active_experts=4,
              kv_heads=8, max_tp=8),
    ModelSpec("gpt-oss-120b", "openai/gpt-oss-120b", 5.13, 116.83, 36, kv_kb_per_token=72, embed_b=1.16,
              bytes_per_param=60.8 * 1.073741824 / 116.83, weight_format="mxfp4", experts=128, active_experts=4,
              kv_heads=8, max_tp=8),
    # DeepSeek-R1-0528 (MIT; MoE, FP8 checkpoint): 671B total (+14B multi-token-prediction module, not loaded), 37B
    # active, 61 layers (first 3 dense), 256 routed experts (+1 shared) with 8 active, MLA (latent 512 + rope 64 a
    # layer: 61 x 576 x 2 B = 68.6 KiB a token, kept whole on every tensor-parallel rank: kv_heads=1), hidden 7,168,
    # vocabulary 129,280, untied: embed_b = 2 x 0.93. Eight H200s; out of a $20-50 budget (docs/GPU_ON_HF_JOBS.md)
    ModelSpec("deepseek-r1", "deepseek-ai/DeepSeek-R1-0528", 37.0, 671.0, 61, kv_kb_per_token=68.6, embed_b=1.85,
              bytes_per_param=_fp8_bytes(671.0, 1.85), weight_format="fp8", experts=256, active_experts=8,
              kv_heads=1, max_tp=8, license="mit"),
]}

# the large models, for the cost table (docs/GPU_ON_HF_JOBS.md, compute.estimate.large_model_table)
LARGE = ("qwen3-32b-fp8", "qwen25-coder-32b", "r1-distill-qwen-32b", "qwen3-30b-a3b", "qwen3-30b-a3b-fp8",
         "qwen3-coder-30b-a3b", "qwen3-coder-30b-a3b-fp8", "gpt-oss-20b", "gpt-oss-120b", "qwen3-235b-a22b-fp8",
         "qwen3-coder-480b-a35b-fp8", "deepseek-r1")


def model(key: str) -> ModelSpec:
    try:
        return MODELS[key]
    except KeyError:
        raise ValueError(f"unknown model {key!r}; known: {sorted(MODELS)}") from None
