"""Reinforcement learning from verifiable rewards: GRPO on the sandbox's verdicts (14 Dec).

Until now the only learner was supervised fine-tuning on verified programs (expert iteration): it learns from successes
only, and research/FRONTIER_REVIEW.md item 5 asks for what the systems that worked use. GRPO (DeepSeekMath, DeepSeek-R1):

  for each task, G sampled answers get rewards r_1..r_G (here the graded verifier reward: the share of examples and
  hidden tests passed, so a near miss counts);  advantage A_i = (r_i - mean r) / (std r + eps), shared by every token of
  answer i;  loss = - sum_tokens A_i log pi(token) / tokens   +   beta * KL(pi || pi_ref)  (the k3 estimator per token)

A group whose answers all score the same carries no signal and is skipped (DAPO's dynamic sampling). The reference is
the same model with its LoRA adapters switched off (no second copy of the weights: a 14B model in NF4 on two T4s has room
for one), as in the expert-iteration distiller this replaced. One gradient step per batch of fresh rollouts, so the policy that
sampled is the policy updated (the importance ratio is 1 and clipping is moot); `epochs` > 1 would need the ratio, and
is refused rather than silently wrong.

    group_advantages   per-group normalised rewards (None for a group with no spread)
    GRPOTrainer        LoRA policy, reference = adapters off, one step per call; returns what it did
    logits_at          next-token logits only at selected positions (memory: the head runs on those alone)
    lora_targets       the attention projections LoRA adapts, by this model's own module names
"""

from __future__ import annotations

import math
from dataclasses import dataclass



def group_advantages(rewards: list[float], eps: float = 1e-4) -> list[float] | None:
    if len(rewards) < 2:
        return None
    m = sum(rewards) / len(rewards)
    sd = math.sqrt(sum((r - m) ** 2 for r in rewards) / len(rewards))
    if sd < 1e-9:
        return None
    return [(r - m) / (sd + eps) for r in rewards]


@dataclass
class StepReport:
    loss: float
    pg: float
    kl: float
    groups: int            # groups with signal (used)
    skipped: int           # groups with no spread in reward
    tokens: int
    reward_mean: float
    entropy: float = 0.0   # mean policy entropy (nats) over the answer tokens trained on: collapse shows here first
    grad_norm: float = 0.0   # total gradient norm before clipping
    nonfinite: bool = False  # the gradient or loss was inf/NaN: the optimiser step was skipped (fp16 has no loss scaling)


class GRPOTrainer:
    def __init__(self, model, tok, lr: float = 1e-5, beta: float = 0.04, lora: dict | None = None,
                 checkpointing: bool = True, clip: float | None = 1.0, micro: int = 4, max_len: int = 2048,
                 epochs: int = 1):
        if epochs != 1:
            raise ValueError("epochs > 1 reuses stale rollouts and needs the importance ratio; not implemented")
        import torch

        self.tok, self.beta, self.clip, self.micro, self.max_len = tok, beta, clip, micro, max_len
        if hasattr(model, "disable_adapter"):          # already a PEFT model (a student continuing)
            self.model = model
        else:
            from peft import LoraConfig, get_peft_model
            self.model = get_peft_model(model, LoraConfig(**(lora or {"r": 16, "lora_alpha": 32, "lora_dropout": 0.0,
                                                                     "target_modules": ["q_proj", "k_proj", "v_proj",
                                                                                        "o_proj"],
                                                                     "task_type": "CAUSAL_LM"})))
        if checkpointing:
            inner = self.model.get_base_model() if hasattr(self.model, "get_base_model") else self.model
            if hasattr(inner, "gradient_checkpointing_enable"):
                inner.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        self._entropy_sum, self._entropy_n = 0.0, 0
        self.opt = torch.optim.AdamW(self.params, lr=lr)
        self.steps = 0

    def _encode(self, prompt: str, answer: str) -> tuple[list[int], int]:
        p = self.tok(prompt, add_special_tokens=False)["input_ids"]
        a = self.tok(answer, add_special_tokens=False)["input_ids"] + ([self.tok.eos_token_id]
                                                                      if self.tok.eos_token_id is not None else [])
        ids = (p + a)[: self.max_len]
        return ids, min(len(p), len(ids))

    def _token_logps(self, model, ids, starts):
        """log pi(token) at every answer position, as a flat tensor, and the per-sequence counts."""
        import torch

        n = max(len(x) for x in ids)
        pad = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0
        dev = next(self.model.parameters()).device
        t = torch.tensor([x + [pad] * (n - len(x)) for x in ids], device=dev)
        sel = torch.zeros(len(ids), n - 1, dtype=torch.bool, device=dev)
        for i, (x, s) in enumerate(zip(ids, starts)):
            sel[i, max(s - 1, 0):len(x) - 1] = True
        logits = logits_at(model, t, sel)
        targets = t[:, 1:][sel]
        logsm = torch.log_softmax(logits, dim=-1)
        logp = logsm.gather(-1, targets[:, None]).squeeze(-1)
        with torch.no_grad():
            self._entropy_sum += float(-(logsm.exp() * logsm).sum(-1).sum())
            self._entropy_n += int(targets.numel())
        return logp, sel.sum(1).tolist()

    def step(self, groups: list[tuple[str, list[str], list[float]]]) -> StepReport:
        """One update from fresh rollouts: groups of (prompt, answers, rewards)."""
        import torch

        rows, skipped, rewards = [], 0, []
        for prompt, answers, rs in groups:
            rewards += rs
            adv = group_advantages(rs)
            if adv is None:
                skipped += 1
                continue
            rows += [(prompt, a, x) for a, x in zip(answers, adv)]
        reward_mean = sum(rewards) / max(1, len(rewards))
        if not rows:
            return StepReport(0.0, 0.0, 0.0, 0, skipped, 0, reward_mean)
        self.model.train()
        self._entropy_sum, self._entropy_n = 0.0, 0
        encoded = [self._encode(p, a) for p, a, _ in rows]
        total_tokens = sum(len(ids) - s for ids, s in encoded) or 1
        self.opt.zero_grad(set_to_none=True)
        pg_sum = kl_sum = 0.0
        for i in range(0, len(rows), self.micro):
            chunk, enc = rows[i:i + self.micro], encoded[i:i + self.micro]
            ids, starts = [e[0] for e in enc], [e[1] for e in enc]
            logp, counts = self._token_logps(self.model, ids, starts)
            ent = (self._entropy_sum, self._entropy_n)              # the policy's entropy only, not the reference's
            with torch.no_grad(), self.model.disable_adapter():
                ref, _ = self._token_logps(self.model, ids, starts)
            self._entropy_sum, self._entropy_n = ent
            adv = torch.cat([torch.full((c,), float(a), device=logp.device) for (_, _, a), c in zip(chunk, counts)])
            pg = -(adv * logp).sum() / total_tokens
            d = ref - logp
            kl = (torch.exp(d) - d - 1).sum() / total_tokens          # k3: unbiased, non-negative
            (pg + self.beta * kl).backward()
            pg_sum += float(pg.detach())
            kl_sum += float(kl.detach())
        # one inf gradient through clip_grad_norm_ and AdamW makes every weight NaN, and on a T4 (fp16, no loss scaling) it
        # can happen: check the norm and the loss, and skip the step rather than poison the adapter (14 Dec pre-mortem)
        norm = float(torch.nn.utils.clip_grad_norm_(self.params, self.clip or float("inf")))
        nonfinite = not (math.isfinite(norm) and math.isfinite(pg_sum) and math.isfinite(kl_sum))
        if nonfinite:
            self.opt.zero_grad(set_to_none=True)
        else:
            self.opt.step()
        self.model.eval()
        self.steps += 1
        return StepReport(pg_sum + self.beta * kl_sum, pg_sum, kl_sum, len(groups) - skipped, skipped, total_tokens,
                          reward_mean, self._entropy_sum / max(1, self._entropy_n), norm, nonfinite)


def logits_at(model, ids, sel):
    """Next-token logits [N, V] only at the positions `sel` [B, T-1] selects. Full-vocabulary fp32 logits at
    every position cost 151,936 x 4 bytes a token on Qwen3 (1.7 GB a tensor for 4 x 700 tokens, and the
    loss makes several); the hidden states are selected first and only those go through the output layer.
    Models without the usual (body, output layer) split, or that transform logits after the output layer
    (final soft-capping), take the plain path."""
    inner = model.get_base_model() if hasattr(model, "get_base_model") else model
    try:
        from transformers import PreTrainedModel
        hf = isinstance(inner, PreTrainedModel)
    except ImportError:
        hf = False
    body = getattr(inner, "model", None) if hf else None
    head = inner.get_output_embeddings() if hf else None
    capped = getattr(getattr(inner, "config", None), "final_logit_softcapping", None)
    if body is None or head is None or capped:
        return model(input_ids=ids).logits[:, :-1][sel].float()
    h = body(input_ids=ids, use_cache=False).last_hidden_state[:, :-1]
    return head(h[sel]).float()


ATTENTION_TARGETS = (["q_proj", "k_proj", "v_proj", "o_proj"],    # Qwen, Llama, Gemma (every 4B study)
                     ["qkv_proj", "o_proj"])                        # Phi-3/Phi-4: one fused projection


def lora_targets(model) -> list[str]:
    """The attention projections LoRA adapts, by the names this model actually has (Phi-4 fuses q, k and v into
    qkv_proj; adapting only o_proj there would be a silently different, weaker student)."""
    if model is None:
        return ATTENTION_TARGETS[0]
    names = {n.rsplit(".", 1)[-1] for n, _ in model.named_modules()}
    for targets in ATTENTION_TARGETS:
        if all(t in names for t in targets):
            return targets
    raise ValueError(f"no known attention projections among {sorted(names)[:20]}...")


__all__ = ["GRPOTrainer", "StepReport", "group_advantages", "logits_at", "lora_targets"]
