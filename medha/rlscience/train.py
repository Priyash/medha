"""GRPO on the train split, one loop for both trainers (MLX on a Mac, PyTorch on CUDA) (18 Dec).

Each update: draw `batch_tasks` training tasks (a seeded shuffle, epoch by epoch), sample `group` answers a task from the
CURRENT policy (the backend shares the trainer's weights, or a vLLM server that receives every new adapter), score every
answer with the exact verifier, and take one trainer.step on the groups. `reward` "binary" pays 1 for an answer that passes
every example and hidden test and 0 otherwise (the pass@k criterion itself); "graded" adds partial credit on the hidden
tests (medha.tasks.reward.graded_reward, the selfplay study's reward). Everything is appended to steps.jsonl as it
happens; the adapter is saved every `save_every` updates and at the end, whatever stopped the loop.
"""

from __future__ import annotations

import dataclasses
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

from .passk import Verifier, task_prompt


@dataclass
class TrainConfig:
    steps: int = 200
    batch_tasks: int = 8
    group: int = 8
    max_tokens: int = 384
    temperature: float = 1.0
    reward: str = "binary"          # "binary" | "graded"
    minutes: float = 0.0            # wall-clock limit (0: none); the adapter is saved when it is reached
    save_every: int = 25
    nonfinite_run: int = 5          # stop after this many skipped (non-finite) updates in a row
    primitives: bool = False
    seed: int = 0


def save_adapter(trainer, path) -> str:
    """MLXGRPOTrainer.save_adapter, or the PEFT model's save_pretrained (rl.GRPOTrainer)."""
    path = Path(path)
    if hasattr(trainer, "save_adapter"):
        return trainer.save_adapter(path)
    trainer.model.save_pretrained(str(path))
    return str(path)


def train(trainer, backend, tasks, cfg: TrainConfig, out_dir, verifier: Verifier | None = None, on_update=None,
          log=print) -> dict:
    """The loop. on_update(trainer): after every update that changed the weights (the torch path hands the adapter to its
    vLLM server here). Returns the summary also written to <out_dir>/train.json."""
    if cfg.reward not in ("binary", "graded"):
        raise ValueError("reward must be 'binary' or 'graded'")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    verifier = verifier or Verifier(primitives=cfg.primitives)
    rng = random.Random(55_000 + cfg.seed)
    tasks = list(tasks)
    order: list = []
    seen_text = getattr(backend, "_text", None)
    t0 = time.time()
    stopped, nonfinite, rows = "", 0, []
    for step in range(cfg.steps):
        if cfg.minutes and time.time() - t0 > cfg.minutes * 60:
            stopped = f"time limit ({cfg.minutes:g} min)"
            break
        batch = []
        while len(batch) < min(cfg.batch_tasks, len(tasks)):
            if not order:
                order = tasks[:]
                rng.shuffle(order)
            batch.append(order.pop())
        prompts = [task_prompt(t, cfg.primitives) for t in batch]
        ts = time.time()
        comps = backend.generate_batch(prompts, cfg.group, cfg.max_tokens, cfg.temperature)
        sample_s = time.time() - ts
        groups, passes = [], []
        for t, p, cs in zip(batch, prompts, comps):
            texts = [c.text for c in cs]
            graded = [verifier.reward(t, x) for x in texts]
            ok = [r >= 1.0 for r in graded]
            rs = [float(x) for x in ok] if cfg.reward == "binary" else graded
            groups.append((seen_text(p) if seen_text else p, texts, rs))
            passes.append(sum(ok))
        ts = time.time()
        rep = trainer.step(groups)
        train_s = time.time() - ts
        changed = rep.groups > 0 and not rep.nonfinite
        if changed and on_update is not None:
            on_update(trainer)
        nonfinite = nonfinite + 1 if rep.nonfinite else 0
        row = {"step": step + 1, "seconds": round(time.time() - t0, 1), "sample_s": round(sample_s, 2),
               "train_s": round(train_s, 2), "tasks": [t.uid for t in batch], "passes": passes,
               "pass_rate": sum(passes) / max(1, cfg.group * len(batch)), **dataclasses.asdict(rep),
               "output_tokens": sum(c.output_tokens for cs in comps for c in cs)}
        rows.append(row)
        with open(out / "steps.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        log(f"[train] step {step + 1}/{cfg.steps}: pass {row['pass_rate']:.3f}, reward {rep.reward_mean:.3f}, "
            f"groups {rep.groups}/{rep.groups + rep.skipped}, kl {rep.kl:.4f}, entropy {rep.entropy:.3f}, "
            f"sample {sample_s:.1f} s, train {train_s:.1f} s")
        if cfg.save_every and (step + 1) % cfg.save_every == 0:
            save_adapter(trainer, out / "adapter")
        if nonfinite >= cfg.nonfinite_run:
            stopped = f"non-finite gradients in {nonfinite} updates in a row"
            break
    path = save_adapter(trainer, out / "adapter")
    finite = [r for r in rows if math.isfinite(r["loss"])]
    summary = {"config": dataclasses.asdict(cfg), "updates": len(rows), "stopped": stopped, "adapter": path,
               "seconds": round(time.time() - t0, 1), "sandbox_runs": verifier.runs,
               "pass_rate_first": _mean([r["pass_rate"] for r in rows[:10]]),
               "pass_rate_last": _mean([r["pass_rate"] for r in rows[-10:]]),
               "kl_last": finite[-1]["kl"] if finite else None,
               "informative_updates": sum(1 for r in rows if r["groups"] > 0),
               "skipped_nonfinite": sum(1 for r in rows if r["nonfinite"])}
    (out / "train.json").write_text(json.dumps(summary, indent=1))
    return summary


def _mean(xs) -> float | None:
    return sum(xs) / len(xs) if xs else None


__all__ = ["TrainConfig", "save_adapter", "train"]
