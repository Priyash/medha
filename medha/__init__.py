"""Medha: a research testbed for self-improving systems with an exact verifier (CAC, CPS, CSE).

The three lines of work and where they live:
  compounding/    CAC, Certified Abstraction Compounding: a solver (an LLM and a symbolic search) learns from verified
                  programs -- a library of routines (with or without parameters), a search policy, and expert iteration
                  into the model's weights -- and is judged on tasks it never saw, inside Medha's worlds and on an
                  external benchmark (benchmarks.py, BIG-bench list_functions)
  cortex/, hippocampus/, consolidation/, experiments/
                  CPS (certified, pattern-separated memory slots) and CSE (self-directed consolidation): writing facts
                  into a pretrained model's weights without damaging what it knew, measured by experiments/pretrained_stream
  compute/        what a run costs and where it runs: the model registry, the memory planner (16-bit or NF4 per model and
                  GPU), the cost model, the GPU rungs and the Kaggle / Colab runners
  stats.py        the statistics every verdict uses (bootstrap, sign-flip, sign test, Holm)

Supporting packages: autonomy/, curriculum/, evolution/, grounding/, verification/ (the self-evolution and verification
leads), safety/ and privacy/ (gates on every self-update), inference/, world/ (a synthetic fact world), utils/.
See README.md for the layout of the repository and research/FRONTIER_REVIEW.md for where the research stands.
"""

from .config import PRESETS, BrainConfig, CortexConfig, WriteConfig
from .tokenizer import BOS, EOS, PAD, VOCAB_SIZE, ByteTokenizer, decode, encode

__version__ = "0.1.0"

__all__ = ["PRESETS", "BrainConfig", "CortexConfig", "WriteConfig", "ByteTokenizer", "encode", "decode",
           "BOS", "EOS", "PAD", "VOCAB_SIZE", "__version__"]
