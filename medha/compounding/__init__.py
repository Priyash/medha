"""Certified Abstraction Compounding (CAC), Stage 1: does each new skill get cheaper to learn?

    dsl.py           procedural list-program tasks (hidden compositions, shown by examples; unbounded space)
    sandbox.py       the ground-truth verifier: static allow-list check + isolated, resource-limited process
    backends.py      completion providers: scripted (tests), Hugging Face (CUDA/MPS/CPU), MLX (Mac), vLLM (GPU)
    solver.py        write solve(xs) from examples, with library helpers; cost = tokens to first verified solve
    library.py       admitted abstractions with provenance, use counts, pruning and exact removal
    abstraction.py   sleep: mine helpers from verified solutions; admit only if they extend feasibility or cut cost
    loop.py          one run of one arm: wake -> sleep -> sealed evaluation, for N cycles
    metrics.py       pre-registered endpoints: cost slope beta (bootstrap CI), elasticity, non-saturation
    presets.py       configurations for smoke tests, Mac (MLX / MPS) and Colab (T4 / vLLM)

Pre-registration and how to run: docs/experiments/CAC_STAGE1.md
"""

from .loop import ARMS, CACRun, Config
from .presets import PRESETS

__all__ = ["CACRun", "Config", "ARMS", "PRESETS"]
