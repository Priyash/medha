"""Certified subject edits: a fact written into the subject's own representation, certified not to move what is
protected, and exactly reversible.

Why. On Qwen3-4B (12 Dec, facts-subject), CPS memories keyed on the subject were learned under their taught
phrasings (98-100%) with zero damage, but answered 0 of 120 phrasings they were never taught. The answer was stored
where the taught *sentences* produce it. Facts that generalise live elsewhere: a mid-layer MLP at the subject's last
token writes the subject's attributes into the residual stream, and later attention carries them to wherever any
phrasing asks (ROME / MEMIT, Meng et al. 2022-23). WISE (NeurIPS 2024) finds activation-keyed side memories reliable
and local but poor at generalising, which is CPS's pattern.

What. One fact (subject s, taught prompts P, answer a) is one rank-one change to the down projection of layer L's MLP:

    key   k* = mean over P (and a few neutral prefixes) of the down projection's input at s's last token
    delta  d = the change to that MLP's output at s's last token that makes the model say a after every prompt in P
              (optimised on the frozen model; weight decay, a norm clamp, and a KL that keeps "s is a" unchanged)
    edit  dW = d (P0 k*)^T / (k*^T P0 k*), where P0 projects out the span of every protected key

so dW k* = d exactly, and dW k0 = 0 for every protected key k0 (AlphaEdit's null-space constraint, Fang et al., ICLR
2025). The protected keys are the down projection's inputs at every position of the background (the known facts
that anchor the bank, and plain text) and of every fact written so far. The edit changes no layer's input up to and
including layer L, so those keys never move. Every protected position's MLP output is unchanged in exact arithmetic,
so the model's output on the protected texts is unchanged: certified, as CPS's writes are certified on their bank.
In fp16 the rounding of the edited weights is the only difference.

Rollback is exact: the layer's fp32 master weights are kept, every edit is a stored (owner, u, v), and the weights
are always recomputed as master + sum of the edits still in force.
"""

from __future__ import annotations

import random

import torch
import torch.nn.functional as F

PREFIXES = ("", "Note: ", "In short, ", "Fact: ", "Here is a fact. ")


class SubjectEditWriter:
    name = "edit"

    def __init__(self, model, background=(), layer: int | None = None, steps: int = 30, lr: float = 0.5,
                 decay: float = 1e-3, kl: float = 0.0625, clamp: float = 4.0, prefixes=PREFIXES,
                 rank_tol: float = 1e-6, min_kept: float = 0.05):
        self.cortex = model
        self.lm, self.tok = model.lm, model.tokenizer
        # the writer never trains the model: only the delta is optimised (a 4B model's own gradients would not fit)
        for prm in self.lm.parameters():
            prm.requires_grad_(False)
        layers = self.lm.model.layers
        self.layer = len(layers) // 4 if layer is None else layer
        self.mlp = layers[self.layer].mlp
        self.down = self.mlp.down_proj
        self.master = self.down.weight.detach().float().clone()          # [d_model, d_ff], never changed
        self.edits: list[tuple[str, torch.Tensor, torch.Tensor]] = []     # (owner, u [d_model], v [d_ff])
        self.steps, self.lr, self.decay, self.kl, self.clamp = steps, lr, decay, kl, clamp
        self.prefixes, self.rank_tol, self.min_kept = tuple(prefixes), rank_tol, min_kept
        texts = [p + a for p, a in background if (p + a).strip()]
        self.protected = self._keys(texts) if texts else self.master.new_zeros(0, self.master.shape[1])
        self._refresh_basis()

    # ------------------------------------------------------------------ keys
    @property
    def device(self):
        return self.down.weight.device

    def _forward(self, ids):
        """Logits through the cortex when there is one (so the cost profiler counts this work; right padding
        under causal attention leaves every real position as it is), else through the model."""
        if callable(self.cortex) and hasattr(self.cortex, "lm"):
            return self.cortex(ids)
        return self.lm(input_ids=ids).logits.float()

    def _ids(self, text: str) -> list[int]:
        if hasattr(self.tok, "tok"):                 # Medha's HFTokenizer (what a PretrainedCortex carries)
            return list(self.tok.encode(text))
        return list(self.tok.encode(text, add_special_tokens=False))

    def _decode(self, ids) -> str:
        if hasattr(self.tok, "tok"):
            return self.tok.decode(ids)
        return self.tok.decode(ids, skip_special_tokens=True)

    @property
    def _pad(self) -> int:
        pad = getattr(self.tok, "pad", None) if hasattr(self.tok, "tok") else getattr(self.tok, "pad_token_id", None)
        return 0 if pad is None else int(pad)

    @torch.no_grad()
    def _keys(self, texts: list[str], batch: int = 16) -> torch.Tensor:
        """The down projection's input at every real position of every text: [n, d_ff] fp32."""
        out, grab = [], {}
        hook = self.down.register_forward_pre_hook(lambda m, a: grab.__setitem__("x", a[0]))
        try:
            for i in range(0, len(texts), batch):
                seqs = [self._ids(t) for t in texts[i:i + batch]]
                seqs = [s for s in seqs if s]
                if not seqs:
                    continue
                n = max(map(len, seqs))
                pad = self._pad
                ids = torch.tensor([s + [pad] * (n - len(s)) for s in seqs], device=self.device)
                mask = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=self.device)
                self._forward(ids)
                x = grab["x"].float()
                out.append(x[mask.bool()])
        finally:
            hook.remove()
        return torch.cat(out) if out else self.master.new_zeros(0, self.master.shape[1])

    def _refresh_basis(self):
        """An orthonormal basis of the protected keys' span (directions below rank_tol of the largest dropped)."""
        k = self.protected
        if k.shape[0] == 0:
            self.basis = k.new_zeros(k.shape[1], 0)
            return
        u, s, _ = torch.linalg.svd(k.T, full_matrices=False)
        self.basis = u[:, s > self.rank_tol * s.max()]

    def project(self, k: torch.Tensor) -> torch.Tensor:
        """k with every protected direction removed."""
        return k - self.basis @ (self.basis.T @ k)

    def subject_position(self, text: str, subject: str | None) -> int:
        """Index of the subject's last token in `text` (the text's last token when the subject is not found)."""
        ids = self._ids(text)
        at = text.rfind(subject) if subject else -1
        if at < 0:
            return len(ids) - 1
        end = at + len(subject)
        for i in range(len(ids)):        # the first token whose prefix decodes past the subject's end
            if len(self._decode(ids[:i + 1])) >= end:
                return i
        return len(ids) - 1

    # ------------------------------------------------------------------ one fact
    def _rows(self, item):
        rows = []
        for prefix in self.prefixes:
            for prompt, answer in item.queries:
                text = prefix + prompt
                p, a = self._ids(text), self._ids(answer)
                if p and a:
                    rows.append((p, a, self.subject_position(text, item.subject)))
        return rows

    def _delta(self, item, rows) -> tuple[torch.Tensor, float, float]:
        """The MLP-output change at the subject's last token that makes every taught prompt say its answer."""
        dev = self.device
        n = max(len(p) + len(a) for p, a, _ in rows)
        pad = self._pad
        ids = torch.tensor([p + a + [pad] * (n - len(p) - len(a)) for p, a, _ in rows], device=dev)
        mask = torch.tensor([[1] * (len(p) + len(a)) + [0] * (n - len(p) - len(a)) for p, a, _ in rows], device=dev)
        pos = torch.tensor([s for *_, s in rows], device=dev)
        tgt = torch.full((len(rows), n), -100, device=dev)
        for r, (p, a, _) in enumerate(rows):
            tgt[r, len(p) - 1:len(p) - 1 + len(a)] = torch.tensor(a, device=dev)
        essence = self._ids(f"{item.subject} is a") if item.subject else []
        ess_pos = self.subject_position(f"{item.subject} is a", item.subject) if essence else 0
        delta = torch.zeros(self.master.shape[0], device=dev, requires_grad=True)
        state = {"rows": pos, "on": True}

        def add(module, args, output):
            if not state["on"]:
                return output
            out = output.clone()
            idx = torch.arange(out.shape[0], device=dev)
            out[idx, state["rows"]] = out[idx, state["rows"]] + delta.to(out.dtype)
            return out

        hook = self.mlp.register_forward_hook(add)
        try:
            with torch.no_grad():
                state["on"] = False
                norm = self._mlp_norm(ids, mask, pos)
                base_ess = None
                if essence:
                    e = torch.tensor([essence], device=dev)
                    base_ess = self._forward(e)[0, -1].log_softmax(-1)
                state["on"] = True
            opt = torch.optim.Adam([delta], lr=self.lr)
            first = last = float("nan")
            for step in range(self.steps):
                state["rows"] = pos
                logits = self._forward(ids)
                nll = F.cross_entropy(logits.transpose(1, 2), tgt, ignore_index=-100)
                loss = nll + self.decay * delta.pow(2).sum()
                if base_ess is not None and self.kl > 0:
                    state["rows"] = torch.tensor([ess_pos], device=dev)
                    lp = self._forward(torch.tensor([essence], device=dev))[0, -1].log_softmax(-1)
                    loss = loss + self.kl * F.kl_div(lp, base_ess, log_target=True, reduction="sum")
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():            # ROME's clamp: the change stays a few times the output's size
                    cap = self.clamp * norm
                    if delta.norm() > cap:
                        delta.mul_(cap / delta.norm())
                first = float(nll.detach()) if step == 0 else first
                last = float(nll.detach())
        finally:
            hook.remove()
        return delta.detach(), first, last

    @torch.no_grad()
    def _mlp_norm(self, ids, mask, pos) -> float:
        grab = {}
        h = self.mlp.register_forward_hook(lambda m, a, o: grab.__setitem__("o", o))
        try:
            self._forward(ids)
        finally:
            h.remove()
        o = grab["o"].float()
        return float(o[torch.arange(o.shape[0], device=o.device), pos].norm(dim=-1).mean())

    def _apply(self):
        w = self.master.clone()
        for _, u, v in self.edits:
            w.add_(torch.outer(u, v))
        self.down.weight.data.copy_(w.to(self.down.weight.dtype))

    # ------------------------------------------------------------------ the writer's surface
    def write(self, model, items, rng: random.Random | None = None, owner: str | None = None) -> dict:
        stats = {}
        for item in items:
            rows = self._rows(item)
            if not rows:
                stats.update(written=False, reason="no taught prompt")
                continue
            with torch.no_grad():
                keys = self._keys_at_positions(rows)
            k = keys.mean(0)
            pk = self.project(k)
            kept = float(pk.norm() / k.norm().clamp(min=1e-12))
            if kept < self.min_kept:     # the protected keys already span this subject: no room to edit it
                stats.update(written=False, reason="no room", kept=round(kept, 4))
                continue
            delta, first, last = self._delta(item, rows)
            v = pk / (pk @ k)
            self.edits.append((owner or item.context, delta.float(), v))
            self._apply()
            # this fact's own keys are protected from every later edit: every position of its taught prompts with
            # their answers, and its subject key (not the prefixed copies: they would fill the space with near
            # duplicates, about 250 keys a fact, and leave no room for later edits)
            texts = [prompt + answer for prompt, answer in item.queries]
            self.protected = torch.cat([self.protected, self._keys(texts), k[None]])
            self._refresh_basis()
            stats.update(written=True, layer=self.layer, kept=round(kept, 4), loss_first=round(first, 4),
                         loss_last=round(last, 4), delta_norm=round(float(delta.norm()), 3),
                         protected=int(self.protected.shape[0]), rank=int(self.basis.shape[1]))
        return stats

    @torch.no_grad()
    def _keys_at_positions(self, rows) -> torch.Tensor:
        grab, out = {}, []
        hook = self.down.register_forward_pre_hook(lambda m, a: grab.__setitem__("x", a[0]))
        try:
            for p, _a, s in rows:
                self._forward(torch.tensor([p], device=self.device))
                out.append(grab["x"][0, s].float())
        finally:
            hook.remove()
        return torch.stack(out)

    def release(self, owner: str) -> int:
        """Undo every edit `owner` wrote; the weights become exactly what they would be without them."""
        before = len(self.edits)
        self.edits = [e for e in self.edits if e[0] != owner]
        if len(self.edits) != before:
            self._apply()
        return before - len(self.edits)
