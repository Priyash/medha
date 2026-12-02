"""Ready-made configurations for each place the experiment runs."""

from __future__ import annotations

import dataclasses

from .loop import Config

PRESETS = {
    # pipeline check anywhere, no model download (results are NOT evidence)
    "smoke": Config(backend="scripted", cycles=6, train_per_cycle=12, validation_per_cycle=6, sealed_per_cycle=8,
                    samples=4, admission_samples=2),
    # Apple Silicon (M2 Max 32 GB): mlx-lm, 4-bit Qwen3-4B (the research's capability threshold: 4B class).
    "mac": Config(backend="mlx", model="mlx-community/Qwen3-4B-4bit", cycles=20, train_per_cycle=24,
                  validation_per_cycle=8, sealed_per_cycle=10, samples=8, admission_samples=4),
    # smaller and faster Mac pilot (likely below the threshold: check with scripts/cac_gate.py first)
    "mac-small": Config(backend="mlx", model="mlx-community/Qwen3-1.7B-4bit", cycles=20, train_per_cycle=24,
                        validation_per_cycle=8, sealed_per_cycle=10, samples=8, admission_samples=4),
    # Mac without mlx-lm: transformers on MPS (slower)
    "mac-hf": Config(backend="hf", model="Qwen/Qwen3-4B", cycles=20, train_per_cycle=16, validation_per_cycle=6,
                     sealed_per_cycle=8, samples=6, admission_samples=3),
    # GitHub Actions standard runner (private repo: 2 vCPU, 8 GB, no GPU): Qwen3-0.6B on CPU, sized to
    # finish one arm well inside the 6-hour job limit. Tests the PLUMBING only: 0.6B is below the capability
    # threshold (the first pilot solved 0/48), so its results cannot test the hypothesis.
    "actions-cpu": Config(backend="hf", model="Qwen/Qwen3-0.6B", cycles=8, train_per_cycle=12,
                          validation_per_cycle=4, sealed_per_cycle=6, sealed_depths=(1, 2), samples=4,
                          admission_samples=2, max_tokens=256),
    # Colab T4 (16 GB): transformers fp16 on CUDA
    "colab-t4": Config(backend="hf", model="Qwen/Qwen3-4B", cycles=20, train_per_cycle=24, validation_per_cycle=8,
                       sealed_per_cycle=10, samples=8, admission_samples=4),
    # Colab L4/A100 or a rented H100: vLLM, Qwen3-4B. The pre-registered main run.
    "colab": Config(backend="vllm", model="Qwen/Qwen3-4B", cycles=20, train_per_cycle=48, validation_per_cycle=12,
                    sealed_per_cycle=20, samples=16, admission_samples=6),
    # same, on Gemma 4 E4B (accept the license on Hugging Face first)
    "colab-gemma": Config(backend="vllm", model="google/gemma-4-E4B", cycles=20, train_per_cycle=48,
                          validation_per_cycle=12, sealed_per_cycle=20, samples=16, admission_samples=6),
}


def configure(preset: str, *, model: str | None = None, cycles: int | None = None, grammar: str = "latent",
              alias_check: bool = True, cac_r: bool = False, all_leads: bool = False) -> Config:
    """The run configuration scripts/run_cac.py builds from its flags (shared with the cost profiler)."""
    cfg = dataclasses.replace(PRESETS[preset], **{k: v for k, v in {"model": model, "cycles": cycles}.items() if v},
                              grammar=grammar, alias_check=alias_check)
    if cac_r:
        cfg = dataclasses.replace(cfg, amp_margin=4, mine_k=8, mine_hard_won=True, structure_gate=True)
    if all_leads:  # every lead that survived its compute-matched control, plus CAC-R
        cfg = dataclasses.replace(cfg, amp_margin=4, mine_k=8, mine_hard_won=True, structure_gate=True,
                                  search_channel=True, search_depth=4, search_budget=600)
    return cfg
