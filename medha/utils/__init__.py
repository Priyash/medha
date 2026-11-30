"""Shared helpers.

    batching.py   (prompt, answer) pairs and text -> padded tensors with loss masks, for any tokenizer
    losses.py     masked cross-entropy, forward KL to a teacher, exact match
    device.py     device and dtype selection (CUDA, Apple MPS, CPU), parameter freezing
"""

from .batching import (
                       Batch,
                       answer_ids,
                       collate,
                       continuation_batch,
                       encode_continuation,
                       encode_pair,
                       encode_text,
                       model_batch,
                       pairs_to_batch,
)
from .device import TrainOnly, pick_device, pick_dtype
from .losses import exact_match, kl_to_teacher, per_sample_loss

__all__ = [
    "Batch", "answer_ids", "collate", "continuation_batch", "model_batch", "encode_continuation", "encode_pair", "encode_text", "pairs_to_batch",
    "TrainOnly", "pick_device", "pick_dtype", "exact_match", "kl_to_teacher", "per_sample_loss",
]
