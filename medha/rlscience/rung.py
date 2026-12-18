"""The study's arms and the argv a runner executes for one arm and seed (the shape of medha.compute.plan.Step.argv).

Not wired into medha/compute/plan.py yet: a future Step(kind="rlscience", ...) returns `rung_argv(...)` and the Kaggle /
Colab / HF Jobs runners launch it unchanged. The pipeline subcommand trains (unless the arm is "base"), measures pass@k of
the base (cached per model and split seed, shared by every arm) and of the adapter in one process, and compares them.
"""

from __future__ import annotations

# The pre-registered arms (research/RL_SCIENCE_PLAN.md, "Arms"): they differ only in the advantage; KL, learning rate, LoRA,
# group size and updates are the same.
ARMS: dict[str, dict] = {
    "base": {},
    "grpo": {"advantage": "grpo"},
    "entropic": {"advantage": "entropic"},
}

DEFAULTS = {"steps": 200, "group": 8, "batch_tasks": 8, "lr": 2e-5, "kl": 0.001, "lora_rank": 16, "max_tokens": 384,
            "n": 256, "split_seed": 0, "n_eval": 128}


def out_dir(model: str, arm: str, seed: int) -> str:
    return f"results/rlscience/{model.split('/')[-1].lower()}-{arm}-s{seed}"


def rung_argv(model: str, arm: str, seed: int, backend: str = "torch", rollouts: str = "vllm", passk_backend: str = "vllm",
              out: str | None = None, extra: tuple[str, ...] = (), **over) -> list[str]:
    """python scripts/run/run_rlscience.py pipeline ... for one arm and seed. backend: the trainer ("torch" on CUDA, "mlx"
    on a Mac); rollouts: the torch trainer's sampler ("vllm" server or in-process "hf"); passk_backend: mlx | hf | vllm."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")
    s = {**DEFAULTS, **over}
    argv = ["python", "scripts/run/run_rlscience.py", "pipeline", "--model", model, "--arm", arm, "--seed", str(seed),
            "--backend", backend, "--passk-backend", passk_backend, "--steps", str(s["steps"]),
            "--group-size", str(s["group"]), "--batch-tasks", str(s["batch_tasks"]), "--lr", f"{s['lr']:g}",
            "--kl", f"{s['kl']:g}", "--lora-rank", str(s["lora_rank"]), "--max-tokens", str(s["max_tokens"]),
            "--n", str(s["n"]), "--split-seed", str(s["split_seed"]), "--n-eval", str(s["n_eval"]),
            "--out", out or out_dir(model, arm, seed)]
    if backend == "torch":
        argv += ["--rollouts", rollouts]
    return argv + list(extra)


__all__ = ["ARMS", "DEFAULTS", "out_dir", "rung_argv"]
