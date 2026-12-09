"""Certified pattern-separated slots (CPS): Medha's write target. See the class docstring and research/LEADS.md."""

from __future__ import annotations

import random
import re
import string

import torch
import torch.nn.functional as F

from ...cortex import activate
from ...utils import answer_ids, continuation_batch
from .base import ParameterTarget


class CertifiedSlotTarget(ParameterTarget):
    """Certified pattern-separated writes (research lead "CPS", research/LEADS.md).

    Each write appends side slots to the memory layer (cortex/side_slots.py) and trains only their values:
      1. find the answer offsets the model still gets wrong; other offsets need no slot,
      2. per offset, one key at the centroid of the new memory's whitened addresses across its
         phrasings. Its radius is just above the closest address in the bank of preserved sequences
         (background prompts, re-spelled "sibling" prompts, every earlier memory). If one of its own
         phrasings falls outside that radius, that phrasing gets its own key,
      3. add every position of the new memory to the bank, so later writes cannot touch it either.
    Certificate: read queries depend only on frozen layers, so no preserved sequence ever opens a side
    gate. Their outputs stay bit-identical across any number of writes, with no replay. Unseen inputs
    are protected only as far as the bank covers their neighbourhood.
    """

    default_lr = 1.0

    def __init__(self, background=(), delta: float = 0.02, siblings: int = 1, cover: str = "all",
                 conjunctive: bool = True, floor: float = 0.8, context: int = 1, key: str = "answer",
                 subject_floor: float = 0.3):
        """cover: "all" answer offsets (a write at one offset can change later offsets through attention)
        or only the offsets the model gets "wrong" before the write.
        conjunctive: later offsets open only after this memory's subject gate (stage 2 slots), with a
        radius of at least `floor`. Fewer accidental openings, better recall under new phrasings.
        key: where the subject gate is keyed.
          "answer"   the answer start (the last prompt token). Its address is tied to the phrasing: on Qwen3-4B
                     CPS answered 0% of facts under a phrasing it was not taught (facts-fair, 8 Dec).
          "subject"  the last token of the row's subject (QueryRow.subject), where a pretrained model retrieves
                     facts about it (mid-layer MLPs at the subject's last token: ROME / MEMIT). The gate is a
                     PURE gate (its value stays zero, so it never changes the next token after the subject);
                     every answer offset, the first included, gets a conditional slot that opens only after the
                     gate, with a radius of at least `subject_floor`: the gate already confines them to
                     sentences about this subject, so they can be wide enough for a new phrasing. Rows whose
                     subject cannot be located fall back to the answer key."""
        if key not in ("answer", "subject"):
            raise ValueError("key must be 'answer' or 'subject'")
        self.background, self.delta, self.siblings, self.cover = list(background), delta, siblings, cover
        self.conjunctive, self.floor, self.context = conjunctive, floor, context
        self.key, self.subject_floor = key, subject_floor
        self._pending: list = []  # memories consolidated before this target existed (e.g. after a reload)
        self.bank: torch.Tensor | None = None  # whitened addresses of everything preserved
        self.owner = 0
        self.touched: set = set()
        self._tensor, self._mask, self.stats = None, None, {}
        self.rows: dict = {}  # owner -> (start, end): the bank rows that write added

    def preserve(self, items) -> None:
        """Protect memories already in the weights (their sequences join the bank at the next write)."""
        self._pending.extend(items)

    # ----------------------------------------------------------------- target interface
    def tensor(self, model):
        return model.memory.side.values

    def parameters(self, model):
        self._tensor = self.tensor(model)
        return [self._tensor]

    def mask_gradients(self):
        if self._tensor is not None and self._tensor.grad is not None:
            self._tensor.grad.mul_(self._mask)

    def changed_params(self, model):
        side = model.memory.side
        return 0 if side is None else len(side) * (2 * side.keys.shape[1] + 1)

    def report(self):
        return dict(self.stats)

    # ----------------------------------------------------------------- reading queries
    @staticmethod
    def _read(model, prompts, continuations, extras):
        b = continuation_batch(model, prompts, continuations)
        with torch.no_grad(), model.record_slots() as mem, activate(model, *extras):
            logits = model(b.inp)
        return b, logits, mem.last_q

    def _queries(self, model, pairs, extras, side=None):
        """Read queries at every real position of these sequences: raw (flattened) or, given `side`, as addresses."""
        out = []
        for i in range(0, len(pairs), 256):
            chunk = pairs[i:i + 256]
            b, _, q = self._read(model, [p for p, _ in chunk], [c for _, c in chunk], extras)
            out.append((side.address(q) if side is not None else q)[b.inp != model.tokenizer.pad])
        return torch.cat(out) if out else None

    def _siblings(self, ctx, prompts):
        """Stand-ins for unseen subjects asked the same way: background prompts with their content words
        (runs of 3+ letters) re-spelled at random, answered by the model itself. (On a pretrained LM,
        samples of its own text play this role.)"""
        rng, out = random.Random(1234), []
        for _ in range(self.siblings):
            vs = [re.sub(r"[a-z]{3,}", lambda m: "".join(rng.choice(string.ascii_lowercase) for _ in m.group()), p)
                  for p in prompts]
            outs = ctx.student.generate(vs, ctx.student_extras, 0.0, 8)
            out += [(v, o) for v, o in zip(vs, outs) if o]
        return out

    @staticmethod
    def _subject_positions(tok, rows, inp) -> list:
        """Index in the batch input of each row's subject's last token (inp = [BOS] + prompt + answer), or None if
        the subject is missing from the prompt or cannot be aligned with its tokens."""
        out = []
        for i, r in enumerate(rows):
            subj = getattr(r, "subject", None)
            if not subj or subj not in r.prompt:
                out.append(None)
                continue
            end = r.prompt.rfind(subj) + len(subj)
            full, pre = list(tok.encode(r.prompt)), list(tok.encode(r.prompt[:end]))
            n = len(pre)
            if full[:n] != pre:   # the subject ends inside a subword: the first n tokens that cover it
                dec = getattr(tok, "decode", None)
                n = next((k for k in range(1, len(full) + 1) if dec and len(dec(full[:k])) >= end), None)
            ok = n is not None and 0 < n < inp.shape[1] and int(inp[i, n]) == int(full[n - 1])
            out.append(n if ok else None)
        return out

    # ----------------------------------------------------------------- one write
    def prepare(self, ctx, rows):
        model = ctx.model
        mem, tok = model.memory, model.tokenizer
        if mem is None:
            raise ValueError("certified targets need a cortex with a memory layer")
        side = mem.enable_side(self.context)
        if self.bank is None:
            pairs = [(p, answer_ids(tok, a)) for p, a in self.background]
            pairs += self._siblings(ctx, [p for p, _ in self.background]) if self.siblings else []
            if not pairs:
                raise ValueError("certified writes need a non-empty background bank (sequences to preserve)")
            side.fit_address(self._queries(model, pairs, ctx.student_extras))
            self.bank = self._queries(model, pairs, ctx.student_extras, side)
        if self._pending:
            pairs = [(p, answer_ids(tok, a)) for it in self._pending for p, a in it.queries]
            self.bank = torch.cat([self.bank, self._queries(model, pairs, ctx.student_extras, side)])
            self._pending = []
        conts = [r.teacher_tokens if r.teacher_tokens is not None else answer_ids(tok, r.answer) for r in rows]
        b, logits, q = self._read(model, [r.prompt for r in rows], conts, ctx.student_extras)
        a = side.address(q)
        wrong = b.mask.bool() & (logits.argmax(-1) != b.tgt)
        offset = b.mask.long().cumsum(1) - 1  # answer offset of every answer position
        cover = wrong if self.cover == "wrong" else b.mask.bool()
        answer = b.mask.bool()
        keys, thetas, stages = [], [], []
        rejected, uncovered = [0], []   # diagnostics only: candidate keys that failed, offsets left with no key

        def certified(sel, stage):
            added, cands = 0, self._keys_for(sel)
            for key, members in cands:
                theta = (self.bank @ key).max() + self.delta
                if bool(((members @ key) > theta).all()):
                    keys.append(key), thetas.append(theta), stages.append(stage)
                    added += 1
            rejected[0] += len(cands) - added
            return added

        offsets = sorted(set(offset[cover].tolist()))
        # subject gate: the answer-start key, certified against the bank
        subj_pos = self._subject_positions(tok, rows, b.inp) if self.key == "subject" and self.conjunctive else []
        subject_mode = bool(subj_pos) and all(p is not None for p in subj_pos)
        if subject_mode:   # the gate at the subject's last token of every phrasing, certified against the bank
            at_subject = a[torch.arange(a.shape[0], device=a.device), torch.tensor(subj_pos, device=a.device)]
            conjunctive = certified(at_subject, 1) > 0
        else:
            conjunctive = self.conjunctive and 0 in offsets and certified(a[(offset == 0) & answer], 1) > 0
        # Which phrasings did a gate key actually certify? Until 9 Dec one certified key was taken to gate them
        # all: a phrasing whose own key was rejected never opened its slots, its first answer token was skipped,
        # and the writer spent its steps on a target it could not reach (22 of 23 failed writes on Qwen3-4B,
        # facts-fair 8 Dec). A phrasing left without a gate now takes the unconditional path below.
        rows_gated = torch.ones(a.shape[0], dtype=torch.bool, device=a.device)
        if conjunctive:
            gates = [(k, t) for k, t, st in zip(keys, thetas, stages) if st == 1]
            first = (offset == 0) & answer
            for r in range(a.shape[0]):
                addr = a[r][subj_pos[r]][None] if subject_mode else a[r][first[r]]
                rows_gated[r] = bool(len(addr)) and any(bool(((addr @ k) > t).all()) for k, t in gates)
        gate_missing = [] if not conjunctive else [r for r in range(a.shape[0]) if not rows_gated[r]]
        ungated = ~rows_gated[:, None]
        for j in offsets:
            if conjunctive and gate_missing:   # the phrasings without a gate: keys certified against the bank
                sel = a[(offset == j) & answer & ungated]
                if len(sel) and certified(sel, 0) == 0:
                    uncovered.append(j)
            if j == 0 and conjunctive and not subject_mode:   # the answer-start gate emits the first token itself
                continue
            sel = a[(offset == j) & answer & (rows_gated[:, None] if conjunctive else answer)]
            if not len(sel):
                continue
            if conjunctive:  # opens only after this memory's subject gate: certify against its own other positions
                key = F.normalize(sel.mean(0), dim=-1)
                live = b.inp != tok.pad
                if subject_mode:   # a conditional slot can only open after its gate: earlier positions cannot
                    pos = torch.arange(b.inp.shape[1], device=a.device)[None, :]   # see it, so they set no radius
                    live = live & (pos >= torch.tensor(subj_pos, device=a.device)[:, None])
                others = a[live & ~((offset == j) & answer)]
                theta = torch.clamp((others @ key).max() + self.delta,
                                    min=self.subject_floor if subject_mode else self.floor)
                if bool(((sel @ key) > theta).all()):
                    keys.append(key), thetas.append(theta), stages.append(2)
                    continue
            if certified(sel, 0) == 0:
                uncovered.append(j)
        self.owner = max(self.owner, int(side.owner.max()) if len(side) else 0) + 1  # unique, also after a reload
        if keys:
            new = side.grow(torch.stack(keys), torch.stack(thetas), self.owner, torch.tensor(stages))
        else:
            new = torch.zeros(0, dtype=torch.long, device=ctx.device)
        self._mask = torch.zeros(len(side), 1, device=ctx.device)
        self._mask[new] = 1.0
        if subject_mode and len(new):   # subject gates are pure gates: their values are never trained (stay 0)
            self._mask[new[torch.tensor(stages, device=new.device) == 1]] = 0.0
        self.touched.update(new.tolist())
        start = int(self.bank.shape[0])
        self.bank = torch.cat([self.bank, a[b.inp != tok.pad]])  # this memory is preserved from now on
        self.rows[self.owner] = (start, int(self.bank.shape[0]))
        self.stats = {"offsets_wrong": len(set(offset[wrong].tolist())), "slots_added": len(keys),
                      "conditional": stages.count(2), "subject_gate": bool(conjunctive),
                      "keys_rejected": rejected[0], "offsets_uncovered": len(set(uncovered)),
                      "gate_missing": len(gate_missing), "gate_at": "subject" if subject_mode else "answer",
                      "first_uncovered": uncovered[0] if uncovered else -1,
                      "side_slots": len(side), "bank": int(self.bank.shape[0])}

    def release(self, model, owner: int) -> None:
        """Exactly undo one write: delete its slots, and stop preserving its sequences (so the subject
        can be learned again later). Other writes' slots and bank rows are untouched."""
        if model.memory.side is not None:
            model.memory.side.remove(owner)
        if owner in self.rows:
            s, e = self.rows.pop(owner)
            self.bank = torch.cat([self.bank[:s], self.bank[e:]])
            self.rows = {o: (a - (e - s), b - (e - s)) if a >= e else (a, b) for o, (a, b) in self.rows.items()}

    def _keys_for(self, sel: torch.Tensor):
        """One shared key at the centroid if every phrasing clears its radius, else one key per phrasing."""
        centroid = F.normalize(sel.mean(0), dim=-1)
        theta = (self.bank @ centroid).max() + self.delta
        if bool(((sel @ centroid) > theta).all()):
            return [(centroid, sel)]
        out = []
        for v in sel:
            key = v if bool((self.bank @ v).max() + self.delta < 1.0) else self._separate(v)
            out.append((key, v[None]))
        return out

    @torch.enable_grad()
    def _separate(self, v: torch.Tensor, steps: int = 200, tau: float = 0.02) -> torch.Tensor:
        """A key that its own address reads but whose closest preserved address is as far as possible."""
        near = self.bank[(self.bank @ v) > 0.5]
        k = v.clone().requires_grad_(True)
        opt = torch.optim.Adam([k], lr=0.02)
        for _ in range(steps):
            ku = F.normalize(k, dim=-1)
            loss = tau * torch.logsumexp((near @ ku) / tau, 0) - v @ ku
            opt.zero_grad()
            loss.backward()
            opt.step()
        return F.normalize(k.detach(), dim=-1)
