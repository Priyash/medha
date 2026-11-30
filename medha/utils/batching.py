"""Turning (prompt, answer) pairs and text into padded tensors with loss masks."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from ..tokenizer import PAD, ByteTokenizer

BYTES = ByteTokenizer()


def answer_ids(tok, answer: str) -> list[int]:
    """The answer's token ids, EOS-terminated when the model is trained to end answers that way."""
    return tok.encode(answer) + ([tok.eos] if getattr(tok, "terminate_answers", True) else [])


def encode_pair(prompt: str, answer: str, tok=BYTES):
    """[BOS] prompt answer [EOS]; the mask (aligned to targets seq[1:]) covers answer + EOS."""
    p, a = tok.encode(prompt), answer_ids(tok, answer)
    return [tok.bos] + p + a, [0] * len(p) + [1] * len(a)


def encode_continuation(prompt: str, continuation: list[int], tok=BYTES):
    """[BOS] prompt + already-tokenised continuation; the mask covers the continuation."""
    p = tok.encode(prompt)
    return [tok.bos] + p + list(continuation), [0] * len(p) + [1] * len(continuation)


def encode_text(text: str, tok=BYTES):
    seq = [tok.bos] + tok.encode(text) + [tok.eos]
    return seq, [1] * (len(seq) - 1)


@dataclass
class Batch:
    inp: torch.Tensor
    tgt: torch.Tensor
    mask: torch.Tensor

    def __len__(self) -> int:
        return self.inp.shape[0]


def collate(seqs, masks, max_len: int, device: str, pad: int = PAD) -> Batch:
    T = min(max(len(s) for s in seqs) - 1, max_len)
    B = len(seqs)
    inp = torch.full((B, T), pad, dtype=torch.long)
    tgt = torch.full((B, T), pad, dtype=torch.long)
    msk = torch.zeros((B, T), dtype=torch.long)
    for i, (s, m) in enumerate(zip(seqs, masks)):
        if len(s) > T + 1:  # keep the end (the answer) if a sequence is too long
            s, m = s[-(T + 1):], m[-T:]
        n = len(s) - 1
        inp[i, :n] = torch.tensor(s[:-1])
        tgt[i, :n] = torch.tensor(s[1:])
        msk[i, :n] = torch.tensor(m[:n])
    return Batch(inp.to(device), tgt.to(device), msk.to(device))


def pairs_to_batch(pairs, max_len: int, device: str, tok=BYTES) -> Batch:
    enc = [encode_pair(p, a, tok) for p, a in pairs]
    return collate([e[0] for e in enc], [e[1] for e in enc], max_len, device, tok.pad)


def model_batch(model, pairs) -> Batch:
    """(prompt, answer) pairs as a batch for this model, with its own tokenizer and length limit."""
    return pairs_to_batch(pairs, model.cfg.max_len, model.device, model.tokenizer)


def continuation_batch(model, prompts, continuations) -> Batch:
    tok = model.tokenizer
    seqs, masks = zip(*[encode_continuation(p, c, tok) for p, c in zip(prompts, continuations)])
    return collate(list(seqs), list(masks), model.cfg.max_len, model.device, tok.pad)
