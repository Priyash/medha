"""Adapter that gives a Hugging Face tokenizer the small interface Medha's code uses."""

from __future__ import annotations


class HFTokenizer:
    """encode/decode plus the bos/eos/pad ids. Models without a BOS token (Qwen) start with EOS."""

    sep = None
    # A pretrained LM does not emit EOS after a short answer: answers are not EOS-terminated, and generation
    # stops at the end of the first clause or line instead.
    terminate_answers = False
    stops = ("\n", ".", "?", "!")

    def __init__(self, tok):
        self.tok = tok
        self.eos = tok.eos_token_id
        self.bos = tok.bos_token_id if tok.bos_token_id is not None else self.eos
        self.pad = tok.pad_token_id if tok.pad_token_id is not None else self.eos
        self.vocab_size = len(tok)
        self._special = {i for i in (self.bos, self.eos, self.pad) if i is not None}

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids) -> str:
        return self.tok.decode([int(i) for i in ids if int(i) not in self._special], skip_special_tokens=True)
