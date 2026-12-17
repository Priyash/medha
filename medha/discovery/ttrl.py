"""Test-time RL (DISCOVERY_PLAN session 3): the proposing model is LoRA-trained on its own search between generations.

TTT-Discover (research/digests/ttt_discover.md): each generation's groups of children share a start state (one parent,
one prompt, LoopConfig.group_size answers); their exact fitnesses give the entropic advantage (core/rl.py), one GRPO step
with a KL penalty to the base updates the adapter, and the rollout server serves the new adapter for the next
generation. The loop still returns the best construction it found, not the policy.

    TestTimeRL(backend, trainer, adapter_dir)     a Proposer with observe(): plugs into discovery.loop unchanged

The backend is core.rollout_server.ServerBackend: it applies the chat template client side, and the trainer scores
exactly that text, so the policy that is trained is the policy that sampled.
"""

from __future__ import annotations

import time
from pathlib import Path

from ..gateway.client import Proposal


class TestTimeRL:
    __test__ = False                         # not a pytest class

    def __init__(self, backend, trainer, adapter_dir, max_tokens: int = 2048, temperature: float = 1.0,
                 name: str = "ttrl", log=print, train: bool = True):
        """train=False: the frozen arm. Same groups, sampling and server, no update, so training is the only difference."""
        self.backend, self.trainer, self.dir, self.train = backend, trainer, Path(adapter_dir), train
        self.max_tokens, self.temperature, self.name, self.log = max_tokens, temperature, name, log
        self.steps: list[dict] = []

    def propose(self, prompts: list[str]) -> list[Proposal]:
        t0 = time.time()
        comps = self.backend.generate_batch(prompts, 1, self.max_tokens, self.temperature)
        each = (time.time() - t0) / max(1, len(prompts))
        return [Proposal(c[0].text, self.name, c[0].prompt_tokens + c[0].output_tokens, each) for c in comps]

    def observe(self, rows: list[tuple[int, str, str, float]]) -> dict | None:
        """One update from a generation: rows of (group, prompt, answer, fitness), fitness -inf when invalid."""
        groups: dict[int, tuple[str, list[str], list[float]]] = {}
        for g, prompt, answer, fit in rows:
            if not answer:                   # dropped before the model was asked (an LLM-call cap)
                continue
            _, answers, rewards = groups.setdefault(g, (self.backend._text(prompt), [], []))
            answers.append(answer)
            rewards.append(fit)
        groups = {g: v for g, v in groups.items() if len(v[1]) >= 2}
        if not groups or not self.train:
            return None
        t0 = time.time()
        rep = self.trainer.step(list(groups.values()))
        row = {"step": self.trainer.steps, "groups": rep.groups, "skipped": rep.skipped, "loss": round(rep.loss, 6),
               "kl": round(rep.kl, 6), "entropy": round(rep.entropy, 4), "grad_norm": round(rep.grad_norm, 4),
               "nonfinite": rep.nonfinite, "tokens": rep.tokens, "seconds": round(time.time() - t0, 1)}
        if rep.groups and not rep.nonfinite:
            path = self.dir / f"adapter-{self.trainer.steps % 2}"     # alternate two folders: the server reads one
            self.trainer.model.save_pretrained(str(path))
            row["adapter"] = self.backend.server.load_adapter(str(path))
        self.steps.append(row)
        self.log(f"[ttrl] step {row['step']}: {rep.groups} groups ({rep.skipped} flat), kl {row['kl']}, "
                 f"entropy {row['entropy']}, {row['seconds']} s")
        return row


__all__ = ["TestTimeRL"]
