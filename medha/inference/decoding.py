"""Reading from a cortex: decoding, exact-match evaluation, losses and answer confidence."""

from __future__ import annotations

import torch

from ..cortex import Backbone, activate
from ..utils import model_batch, per_sample_loss


class Decoder:
    def __init__(self, model: Backbone, think_steps: int = 1, width: float = 1.0):
        self.model, self.think_steps, self.width = model, think_steps, width
        tok = model.tokenizer
        self.tok = tok
        # never emit padding/start/separator tokens (but EOS may share an id with padding)
        self.banned = sorted({t for t in (tok.pad, tok.bos, getattr(tok, "sep", None)) if t is not None} - {tok.eos})

    def _forward(self, inp):
        return self.model(inp, width=self.width, think_steps=self.think_steps)

    @torch.no_grad()
    def generate(self, prompts, extras=(), temperature: float = 0.0, max_new: int = 10) -> list[list[int]]:
        """Batched decoding. Right padding is harmless because attention is causal."""
        device = self.model.device
        seqs = [[self.tok.bos] + self.tok.encode(p) for p in prompts]
        lens = [len(s) for s in seqs]
        width = min(max(lens) + max_new, self.model.cfg.max_len)
        buf = torch.full((len(seqs), width), self.tok.pad, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            buf[i, : min(len(s), width)] = torch.tensor(s[:width])
        outs, done = [[] for _ in seqs], [False] * len(seqs)
        rows_idx = torch.arange(len(seqs), device=device)
        with activate(self.model, *extras):
            for _ in range(max_new):
                cur = max(lens)
                if cur >= width:
                    break
                logits = self._forward(buf[:, :cur])
                rows = logits[rows_idx, torch.tensor(lens, device=device) - 1]
                rows[:, self.banned] = -1e9
                if temperature > 0:
                    tok = torch.multinomial(torch.softmax(rows / temperature, -1), 1).squeeze(1)
                else:
                    tok = rows.argmax(-1)
                for i in range(len(seqs)):
                    if done[i]:
                        continue
                    t = int(tok[i])
                    outs[i].append(t)
                    buf[i, lens[i]] = t
                    lens[i] += 1
                    done[i] = t == self.tok.eos or self._stopped(outs[i])
                if all(done):
                    break
        return outs

    @torch.no_grad()
    def correct(self, pairs, extras=(), batch: int = 256) -> list[bool]:
        """Per-pair exact match, teacher-forced, computed in exactly the batches `evaluate` uses. In half
        precision the batch shape can flip a borderline answer, so scores that are compared (a base and a
        checkpoint) must come from the same list scored the same way: this is that way."""
        out: list[bool] = []
        with activate(self.model, *extras):
            for i in range(0, len(pairs), batch):
                b = self._batch(pairs[i : i + batch])
                out += [bool(x) for x in ((self._forward(b.inp).argmax(-1) == b.tgt) | (b.mask == 0)).all(1)]
        return out

    def evaluate(self, pairs, extras=(), batch: int = 256) -> float:
        """Exact-match accuracy, teacher-forced (identical to greedy decoding)."""
        if not pairs:
            return float("nan")
        hits = self.correct(pairs, extras, batch)
        return sum(hits) / len(hits)

    @torch.no_grad()
    def losses(self, pairs, extras=()) -> torch.Tensor:
        with activate(self.model, *extras):
            b = self._batch(pairs)
            return per_sample_loss(self._forward(b.inp), b.tgt, b.mask)

    @torch.no_grad()
    def answer(self, prompt: str, extras=(), max_new: int = 16):
        """Greedy answer plus a confidence: the lowest probability among the chosen tokens."""
        device = self.model.device
        seq = [self.tok.bos] + self.tok.encode(prompt)
        start, probs = len(seq), []
        with activate(self.model, *extras):
            for _ in range(max_new):
                x = torch.tensor([seq[-self.model.cfg.max_len:]], device=device)
                p = torch.softmax(self._forward(x)[0, -1], -1)
                p[self.banned] = 0
                tok = int(p.argmax())
                probs.append(float(p[tok]))
                if tok == self.tok.eos:
                    break
                seq.append(tok)
                if self._stopped(seq[start:]):
                    break
        return self._cut(self.tok.decode(seq[start:])), (min(probs) if probs else 0.0)

    def _stopped(self, ids) -> bool:
        stops = getattr(self.tok, "stops", ())
        return bool(stops) and any(s in self.tok.decode(ids) for s in stops)

    def _cut(self, text: str) -> str:
        """For models that do not end answers with EOS: keep the answer up to its first stop."""
        idx = [text.find(s) for s in getattr(self.tok, "stops", ()) if s in text]
        return text[: min(idx)] if idx else text

    def _batch(self, pairs):
        return model_batch(self.model, pairs)
