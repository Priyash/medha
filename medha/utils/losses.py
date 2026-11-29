"""Masked losses and metrics."""

from __future__ import annotations

import torch.nn.functional as F


def per_sample_loss(logits, tgt, mask):
    """Mean cross-entropy over masked positions, one value per sequence."""
    B, T, V = logits.shape
    loss = F.cross_entropy(logits.reshape(-1, V), tgt.reshape(-1), reduction="none").view(B, T)
    m = mask.float()
    return (loss * m).sum(1) / m.sum(1).clamp(min=1)


def kl_to_teacher(student_logits, teacher_logits, mask):
    """Forward KL(teacher || student) over masked positions, one value per sequence."""
    s = F.log_softmax(student_logits, -1)
    t = F.log_softmax(teacher_logits, -1)
    kl = (t.exp() * (t - s)).sum(-1)
    m = mask.float()
    return (kl * m).sum(1) / m.sum(1).clamp(min=1)


def exact_match(logits, tgt, mask):
    """Teacher-forced exact match: every answer token right <=> greedy decoding reproduces it."""
    return ((logits.argmax(-1) == tgt) | (mask == 0)).all(1)
