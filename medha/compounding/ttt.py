"""Test-time training: learn on the one hard task in front of you, from its own examples only (14 Dec).

AlphaProof's strongest single ingredient was test-time RL on variants of the problem it was stuck on; on ARC, Akyürek et
al. (2024) fine-tune per task on leave-one-out versions of its demonstrations. Here: a task shows E examples; each
leave-one-out variant shows E - 1 of them and hides the last as its test. The policy samples answers to the variants,
the verifier scores them on the variant's hidden example (graded), a few GRPO steps run on a fresh LoRA adapter, and only
then is the real task attempted. Nothing of the task's own hidden tests is ever used before the final attempt, and the
adapter is thrown away after each task (the base is never changed). The compute it spends is returned with the result,
so a comparison with plain sampling can be made at matched compute (more samples instead).

    leave_one_out     the variants of a task, from its shown examples
    test_time_solve   per-task adaptation then the attempt; the base model is unchanged afterwards
"""

from __future__ import annotations

from dataclasses import dataclass

from .dsl import Task
from .library import Library


def leave_one_out(task: Task) -> list[Task]:
    ex = list(task.examples)
    if len(ex) < 3:
        return []
    return [Task(f"{task.uid}~loo{i}", (), ex[:i] + ex[i + 1:], [ex[i]], {"ttt_of": task.uid}) for i in range(len(ex))]


@dataclass
class TTTResult:
    solved: bool
    steps: int                 # GRPO steps taken on the variants
    variant_samples: int       # answers sampled for the variants (the extra compute)
    variant_reward: float      # mean graded reward on the variants over the adaptation
    final_samples: int


def test_time_solve(model, tok, make_solver, task: Task, k: int = 8, g: int = 8, steps: int = 2, lr: float = 1e-4,
                    beta: float = 0.0, lora: dict | None = None) -> TTTResult:
    """Adapt a fresh LoRA adapter on the task's leave-one-out variants (GRPO, `steps` rounds of `g` answers per variant),
    attempt the task with k samples, then remove the adapter. `make_solver(model)` builds a Solver over a model in memory
    (scripts pass HFBackend.from_model). beta 0: no KL anchor, the adapter is discarded anyway."""
    from .rl import GRPOTrainer, rollout

    if hasattr(model, "disable_adapter"):
        raise ValueError("test-time training starts from a plain model (its adapter is dropped afterwards); merge a "
                         "student into its base first (backends.merge_adapter), or judge the base")
    variants = leave_one_out(task)
    trainer = GRPOTrainer(model, tok, lr=lr, beta=beta, lora=lora, checkpointing=False)
    peft = trainer.model
    sampled, rewards, done = 0, [], 0
    try:
        for _ in range(steps if variants else 0):
            groups = rollout(make_solver(peft), variants, g)
            sampled += sum(len(a) for _, a, _ in groups)
            rewards += [r for _, _, rs in groups for r in rs]
            trainer.step(groups)
            done += 1
        solver = make_solver(peft)
        at = solver.attempt(task, Library(), samples=k)
        return TTTResult(at.solved, done, sampled, sum(rewards) / max(1, len(rewards)), k)
    finally:
        if hasattr(peft, "unload"):              # the base back as it was: the adapter is dropped, not merged
            peft.unload()


__all__ = ["leave_one_out", "test_time_solve", "TTTResult"]
