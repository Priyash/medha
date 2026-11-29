"""Medha: a small brain-like language model that keeps learning, stays private, and tests itself.

Components
  cortex/         the slow shared model: transformer blocks, sparse memory layer, fast weights
  hippocampus/    the episodic store: sharded by owner, with provenance and retrieval
  consolidation/  writing knowledge into weights: targets, objectives, replay, drift anchor
  inference/      decoding, evaluation, confidence
  safety/         the frozen test suite and versioned rollback
  privacy/        exposure tests, redaction, the outgoing-action privacy gate
  agent/          the agent loop: trusted planning, quarantined input, tools, approvals
  brain.py        Medha: wake (remember, recall) and sleep (consolidate, test, commit or roll back)
"""

from .config import PRESETS, BrainConfig, CortexConfig, WriteConfig
from .tokenizer import BOS, EOS, PAD, VOCAB_SIZE, ByteTokenizer, decode, encode

__version__ = "0.1.0"

__all__ = ["PRESETS", "BrainConfig", "CortexConfig", "WriteConfig", "ByteTokenizer", "encode", "decode",
           "BOS", "EOS", "PAD", "VOCAB_SIZE", "__version__"]
