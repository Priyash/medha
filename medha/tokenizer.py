"""Byte-level tokenizer.

Every UTF-8 byte is a token, plus four specials: one fixed 260-symbol vocabulary for any
language (English, Bengali, code) that never needs retraining, which matters for a model that
keeps learning after deployment.
"""

from __future__ import annotations

PAD, BOS, EOS, SEP = 256, 257, 258, 259
VOCAB_SIZE = 260
SPECIALS = (PAD, BOS, EOS, SEP)


class ByteTokenizer:
    pad, bos, eos, sep = PAD, BOS, EOS, SEP
    vocab_size = VOCAB_SIZE
    terminate_answers = True   # answers end with EOS (the model is trained that way)
    stops: tuple = ()

    @staticmethod
    def encode(text: str) -> list[int]:
        return list(text.encode("utf-8"))

    @staticmethod
    def decode(ids) -> str:
        return bytes(int(i) for i in ids if 0 <= int(i) < 256).decode("utf-8", errors="replace")


encode = ByteTokenizer.encode
decode = ByteTokenizer.decode
