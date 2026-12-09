"""The compile step (CEI-LCG / CAC-G SLEEP-B), with CAC-R's reach-preserving rules.

Turns what the amplified system (weights + library + search) found into the weights themselves, without
the failure the simulator measured: a maximum-likelihood compile fits only past successes, so the newest
structure gets no mass, is never solved, and never gets mass (an absorbing state).

    CompileCorpus            C3 tracking: recent cycles weigh most, hard-won solutions more, a fixed
                             anchor share of ordinary text against collapse; helpers are INLINED, so the
                             student must solve without the library
    ReachPreservingDistiller restart from base each generation; CE on the corpus + KL(base || student)
                             (mass-covering: the student keeps what the base could reach, C2) + an
                             entropy floor
    GenerationGate           promote the student only if, on sealed tasks, no-library pass@1 improves by a
                             margin, the compilation ratio holds, anchored benchmarks hold, and the
                             CollapseGuard (eta, diversity, capability, pass@k COVERAGE) is silent;
                             otherwise keep the previous weights (checkpoint) and log why
"""

from __future__ import annotations

import copy
import math
import re
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F

from .compile_metrics import CollapseGuard, EtaEstimate


@dataclass
class Trace:
    prompt: str          # the task as the student will see it (WITHOUT the library listing)
    target: str          # the verified, self-contained solution
    cycle: int
    samples: int = 1     # samples the amplified system needed: more = hard-won


def self_contained(solution: str, library_entries: dict) -> str:
    """Inline every helper the solution calls (transitively), so the target needs no library."""
    used, frontier = [], [solution]
    while frontier:
        src = frontier.pop()
        for name, entry in library_entries.items():
            if name not in used and re.search(rf"\b{re.escape(name)}\s*\(", src):
                used.append(name)
                frontier.append(entry.code)
    return "\n".join([library_entries[n].code.rstrip() for n in reversed(used)] + [solution.rstrip()]) + "\n"


class CompileCorpus:
    def __init__(self, window: int | None = 4, decay: float = 0.5, hard_won: float = 0.5, anchor_share: float = 0.2,
                 per_task_cap: int = 10):
        """window=None: ACCUMULATE over the whole certified ledger (Gerstgrasser et al.: accumulating data
        bounds test error across iterations; replacing it collapses). per_task_cap: ReST-EM's cap."""
        self.window, self.decay, self.hard_won = window, decay, hard_won
        self.anchor_share, self.cap = anchor_share, per_task_cap

    def weight(self, t: Trace, current: int) -> float:
        if self.window is None:                                # accumulate: every certified trace counts
            return 1 + self.hard_won * math.log2(max(1, t.samples))
        age = max(0, current - t.cycle - self.window + 1)      # 0 inside the recency window
        return self.decay ** age * (1 + self.hard_won * math.log2(max(1, t.samples)))

    def build(self, traces, current: int, anchors=()) -> list[tuple[str, str, float]]:
        """-> [(prompt, target, weight)], weights summing to 1 (anchors get `anchor_share` of the mass)."""
        seen: dict = {}
        rows = []
        for t in traces:
            if seen.get(t.prompt, 0) >= self.cap:
                continue
            seen[t.prompt] = seen.get(t.prompt, 0) + 1
            rows.append((t.prompt, t.target, self.weight(t, current)))
        total = sum(w for *_, w in rows) or 1.0
        share = 1.0 - (self.anchor_share if anchors else 0.0)
        out = [(p, y, share * w / total) for p, y, w in rows]
        out += [("", a, self.anchor_share / len(anchors)) for a in anchors]
        return out


@dataclass
class DistillReport:
    steps: int
    loss_first: float
    loss_last: float
    kl_last: float
    history: list = field(default_factory=list)


class ReachPreservingDistiller:
    """encode(text) -> list[int]. The base model is never modified (restart-from-base: each generation
    trains a fresh copy, so a failed generation costs nothing to undo)."""

    def __init__(self, base, encode, kl: float = 0.1, entropy_floor: float = 0.0, lr: float = 1e-4,
                 steps: int = 100, batch: int = 8, seed: int = 0, reference=None, kl_top: float | None = None,
                 lora: dict | None = None):
        """reference: the KL anchor (default: the base). It is moved forward only by `ReferenceReset`.
        kl_top: if set, apply the KL only on that fraction of target tokens where the student has moved
        most above the anchor (log p_student - log p_ref on the target token): the covariance-targeted
        alternative to a global penalty (Cui et al. 2025 touch 1e-4..1e-3 of tokens)."""
        self.base, self.encode = base.eval(), encode
        self.reference = (reference or base).eval()
        self.kl_top = kl_top
        self.kl, self.floor, self.lr, self.steps, self.batch, self.seed = kl, entropy_floor, lr, steps, batch, seed
        # lora: peft LoraConfig arguments. The student is the frozen base plus adapters (no second copy of the
        # weights: a 4B model's full fine-tune does not fit a free 16 GB T4), and the KL anchor is the same
        # model with its adapters disabled. The base's weights are never changed; the adapters hold the update.
        self.lora = lora

    def _batch(self, rows, device):
        seqs, masks = [], []
        for p, y, _ in rows:
            a, b = self.encode(p), self.encode(y)
            seqs.append(a + b)
            masks.append([0] * len(a) + [1] * len(b))
        n = max(map(len, seqs))
        ids = torch.tensor([s + [0] * (n - len(s)) for s in seqs], device=device)
        m = torch.tensor([k + [0] * (n - len(k)) for k in masks], device=device, dtype=torch.float)
        real = torch.tensor([[1] * len(s) + [0] * (n - len(s)) for s in seqs], device=device, dtype=torch.float)
        return ids, m, real

    def distil(self, corpus) -> tuple[torch.nn.Module, DistillReport]:
        g = torch.Generator().manual_seed(self.seed)
        if self.lora is not None:
            from peft import LoraConfig, get_peft_model
            for p in self.base.parameters():
                p.requires_grad_(False)
            torch.manual_seed(self.seed)
            student = get_peft_model(self.base, LoraConfig(**self.lora)).train()
        else:   # a full copy keeps the base's trainable flags; then the base itself is frozen
            student = copy.deepcopy(self.base).train()
            for p in self.base.parameters():
                p.requires_grad_(False)
        opt = torch.optim.AdamW([p for p in student.parameters() if p.requires_grad], lr=self.lr)
        weights = torch.tensor([w for *_, w in corpus], dtype=torch.float)
        device = next(student.parameters()).device
        hist = []
        for step in range(self.steps):
            pick = torch.multinomial(weights, self.batch, replacement=True, generator=g).tolist()
            ids, m, real = self._batch([corpus[i] for i in pick], device)
            logits = student(input_ids=ids).logits[:, :-1].float()
            tgt, m, real = ids[:, 1:], m[:, 1:], real[:, 1:]
            ce = (F.cross_entropy(logits.transpose(1, 2), tgt, reduction="none") * m).sum() / m.sum().clamp(min=1)
            logp = logits.log_softmax(-1)
            with torch.no_grad():
                if self.lora is not None and self.reference is self.base:
                    with student.disable_adapter():     # the base itself: adapters off
                        base_logp = student(input_ids=ids).logits[:, :-1].float().log_softmax(-1)
                else:
                    base_logp = self.reference(input_ids=ids).logits[:, :-1].float().log_softmax(-1)
            # KL(ref || student): mass-covering, keeps what the anchor could reach (CAC-R C2)
            per_tok = (base_logp.exp() * (base_logp - logp)).sum(-1)
            where = real
            if self.kl_top is not None:
                with torch.no_grad():
                    lift = (logp - base_logp).gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
                    lift = lift.masked_fill(m == 0, float("-inf"))
                    n = max(1, int(self.kl_top * int(m.sum())))
                    idx = lift.flatten().topk(n).indices
                    where = torch.zeros_like(real).flatten()
                    where[idx] = 1.0
                    where = where.view_as(real)
            kl = (per_tok * where).sum() / where.sum().clamp(min=1)
            ent = (-(logp.exp() * logp).sum(-1) * real).sum() / real.sum().clamp(min=1)
            loss = ce + self.kl * kl + (F.relu(self.floor - ent) if self.floor > 0 else 0.0)
            opt.zero_grad()
            loss.backward()
            opt.step()
            hist.append((float(ce.detach()), float(kl.detach())))
        student.eval()
        return student, DistillReport(self.steps, hist[0][0], hist[-1][0], hist[-1][1], hist)


class ReferenceReset:
    """Move the KL anchor forward (ProRL-style reset) ONLY when a sealed A/B shows the candidate anchor has
    more pass@k coverage than the current one (lower bound of the paired difference > 0); otherwise keep
    anchoring to the base, so a narrowed student can never become the new definition of reach."""

    def decide(self, coverage_diff_lower: float) -> bool:
        return coverage_diff_lower > 0


@dataclass
class GateDecision:
    promote: bool
    reasons: list


class GenerationGate:
    """All inputs are MEASURED on sealed tasks at the deployed budget (never on training tasks)."""

    def __init__(self, margin: float = 0.02, ratio: float = 0.9, token_ratio: float = 0.5, anchor_drop: float = 0.01,
                 guard: CollapseGuard | None = None):
        self.margin, self.ratio, self.token_ratio, self.anchor_drop = margin, ratio, token_ratio, anchor_drop
        self.guard = guard or CollapseGuard()

    def decide(self, prev_nolib: float, student_nolib: float, prev_lib: float, prev_lib_tokens: float,
               student_tokens: float, anchor_before: float, anchor_after: float, eta: EtaEstimate,
               diversity_before: float, diversity_after: float, pass_at_64: float,
               coverage_before: float, coverage_after: float) -> GateDecision:
        reasons = []
        if student_nolib - prev_nolib < self.margin:
            reasons.append(f"no-library pass@1 {prev_nolib:.3f} -> {student_nolib:.3f} (< +{self.margin})")
        if student_nolib < self.ratio * prev_lib or student_tokens > self.token_ratio * prev_lib_tokens:
            reasons.append("compilation ratio: the student does not match the library-assisted system cheaply")
        if anchor_before - anchor_after > self.anchor_drop:
            reasons.append(f"anchored benchmarks fell {anchor_before:.3f} -> {anchor_after:.3f}")
        reasons += self.guard.check(eta, diversity_before, diversity_after, pass_at_64, coverage_before, coverage_after)
        return GateDecision(not reasons, reasons)
