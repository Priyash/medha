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
    # smaller and faster Mac pilot (likely below the threshold: check with scripts/run/cac_gate.py first)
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
    # Kaggle's free T4 (16 GB, fp16 only): vLLM, Qwen3-4B, sized so three arms of one seed fit one 12-hour session
    "kaggle": Config(backend="vllm", model="Qwen/Qwen3-4B", cycles=20, train_per_cycle=24, validation_per_cycle=8,
                     sealed_per_cycle=12, samples=8, admission_samples=4),
    # same, on Gemma 4 E4B (accept the license on Hugging Face first)
    "colab-gemma": Config(backend="vllm", model="google/gemma-4-E4B", cycles=20, train_per_cycle=48,
                          validation_per_cycle=12, sealed_per_cycle=20, samples=16, admission_samples=6),
}


THINK_TOKENS, THINK_TEMPERATURE = 4096, 0.6


def with_thinking(cfg: Config) -> Config:
    """Qwen3's thinking mode: the model reasons before it answers. The answer limit must leave room for the
    reasoning (4,096 tokens; the plain limit of 384-512 would cut it off before any code), and Qwen recommends
    temperature 0.6 for thinking. Only real backends take the switch; the scripted double ignores it."""
    kwargs = {**cfg.backend_kwargs, "thinking": True} if cfg.backend in ("vllm", "hf", "mlx") else cfg.backend_kwargs
    return dataclasses.replace(cfg, backend_kwargs=kwargs, max_tokens=max(cfg.max_tokens, THINK_TOKENS),
                               temperature=THINK_TEMPERATURE)


def configure(preset: str, *, model: str | None = None, cycles: int | None = None, grammar: str = "latent",
              alias_check: bool = True, cac_r: bool = False, all_leads: bool = False,
              open_ended: bool = False, thinking: bool = False, conditioned: bool = False,
              examples: int | None = None) -> Config:
    """The run configuration scripts/run/run_cac.py builds from its flags (shared with the cost profiler).

    open_ended: the unboundedness test. The world keeps growing (grammar "growing": new routines built on the
    newest ones every cycle), the curriculum has no practical depth ceiling, and a sealed probe follows the
    frontier, so growth past the fixed sealed depths can be seen and a plateau is the learner's, not the test's."""
    cfg = dataclasses.replace(PRESETS[preset], **{k: v for k, v in {"model": model, "cycles": cycles}.items() if v},
                              grammar=grammar, alias_check=alias_check)
    if cac_r:
        cfg = dataclasses.replace(cfg, amp_margin=4, mine_k=8, mine_hard_won=True, structure_gate=True)
    if all_leads:  # every lead that survived its compute-matched control, plus CAC-R, plus the symbolic library
        # (mined from the search's own certified programs, admitted by the search; the policy is refit on all
        # history, because a 30-program window collapses onto the library's macros: CPU replay, 9 Dec)
        cfg = dataclasses.replace(cfg, amp_margin=4, mine_k=8, mine_hard_won=True, structure_gate=True,
                                  search_channel=True, search_depth=4, search_budget=600,
                                  symbolic_mining=True, search_window=0,
                                  # the amplification margin for the search: in replay (null LLM, honest depth,
                                  # 5 seeds) a 2x wake search gave late reach +2.08 [+1.08, +3.0] at about +9%
                                  # total evaluations (a better library makes sealed and probe search cheaper)
                                  search_wake_mult=2)
    if open_ended:   # depth is measured honestly: no task collapses to a shorter program (exact up to 5 steps)
        cfg = dataclasses.replace(cfg, grammar="growing", max_depth=max(cfg.max_depth, 32),
                                  frontier_probe=cfg.frontier_probe or max(6, cfg.sealed_per_cycle // 2),
                                  max_tokens=max(cfg.max_tokens, 512), irreducible=True, depth_cap=5,
                                  llm_primitives=True)   # the LLM composes primitives: it solved 1 of 519 without
    if examples:   # examples shown per task (Config.n_examples). Opt-in: every registered study runs with 4
        cfg = dataclasses.replace(cfg, n_examples=examples)
    if conditioned:   # learning from failures (conditioned.py); needs the search channel
        cfg = dataclasses.replace(cfg, conditioned_policy=True)
    if thinking:
        cfg = with_thinking(cfg)
    return cfg
