"""Task sets for the RL-science study: a train split and evaluation splits with HELD-OUT compositions (18 Dec).

The question (research/RL_SCIENCE_PLAN.md) is whether GRPO teaches a model to solve tasks the base model never solves at
large k, or only raises the probability of what the base already samples (Yue et al. 2025). Yuan et al. 2025 ("From f(x)
and g(x) to f(g(x))") found that the answer depends on the evaluation: aggregate pass@k over mixed difficulty hides skill
acquisition, which shows on compositions unseen in training. So the evaluation here is split by HOW a task is composed:

    train      depths in `train_depths` (default 1-3), no held-out operator pair anywhere in the program
    id         the same distribution as train, different tasks (no behaviour shared with any training task)
    ood-pair   depth >= 2 within the train depths, containing at least one held-out ordered operator pair (a then b)
    ood-depth  deeper programs (`ood_depths`, default 4-5) built only from pairs seen in training

Every task is a medha.tasks.dsl program (exact ground truth, hidden tests), irreducible up to `depth_cap` steps (no shorter
DSL program computes the same function, depth.FunctionTable), so a depth label means what it says. Held-out pairs are
drawn from the operator pairs whose composition is usually irreducible (sort-then-sort is just sort and would not be a
new composition). The split is a function of the seed alone: Mac and cloud runs build identical sets, and
`task_fingerprint` names them. `save_split` / `load_split` write and read the exact tasks as JSON for the record.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from ..tasks.depth import probe_inputs, run_fast, table
from ..tasks.dsl import PRIMITIVES, Step, Task, TaskGenerator
from ..tasks.judge import task_fingerprint

SPLITS = ("id", "ood-pair", "ood-depth")


def op_pairs(steps) -> set[tuple[str, str]]:
    """The ordered operator pairs (a, b) of adjacent steps: a program's compositions."""
    return {(a.op, b.op) for a, b in zip(steps, steps[1:])}


def _behaviour(steps) -> tuple:
    return tuple(tuple(run_fast(steps, xs)) for xs in probe_inputs())


def composable_pairs(threshold: float = 0.5) -> list[tuple[str, str]]:
    """Ordered pairs of different operators whose composition is irreducible (needs both steps) for at least
    `threshold` of their parameter choices: the candidates for held-out compositions."""
    tab = table(2)
    out = []
    for a in sorted(PRIMITIVES):
        for b in sorted(PRIMITIVES):
            if a == b:
                continue
            combos = [(Step(a, ka), Step(b, kb)) for ka in PRIMITIVES[a][0] for kb in PRIMITIVES[b][0]]
            share = sum(1 for c in combos if tab.min_depth(c) == 2) / len(combos)
            if share >= threshold:
                out.append((a, b))
    return out


class _Constrained(TaskGenerator):
    """An iid-grammar generator whose programs avoid (need=False) or contain (need=True) a held-out pair."""

    def __init__(self, seed: int, banned: set, need: bool, depth_cap: int):
        super().__init__(seed, grammar="iid", irreducible=True, depth_cap=depth_cap)
        self.banned, self.need = banned, need

    def _steps(self, depth: int) -> tuple:
        for _ in range(100_000):
            s = tuple(self._step() for _ in range(depth))
            hit = bool(op_pairs(s) & self.banned)
            if hit == self.need:
                return s
        raise RuntimeError(f"no depth-{depth} program with need={self.need} after 100,000 draws")


@dataclass
class TaskSplit:
    train: list[Task]
    eval: list[Task]                         # each task's meta["split"] is one of SPLITS
    heldout_pairs: list[tuple[str, str]]
    spec: dict = field(default_factory=dict)

    def by_split(self, name: str) -> list[Task]:
        return [t for t in self.eval if t.meta.get("split") == name]

    def fingerprints(self) -> dict:
        return {"train": task_fingerprint(self.train), "eval": task_fingerprint(self.eval),
                **{s: task_fingerprint(self.by_split(s)) for s in SPLITS}}


def build_split(seed: int = 0, n_train: int = 256, n_id: int = 64, n_ood_pair: int = 64, n_ood_depth: int = 64,
                train_depths=(1, 2, 3), ood_depths=(4, 5), n_heldout_pairs: int = 16, depth_cap: int = 3) -> TaskSplit:
    """The study's task sets, deterministic in `seed`. Depths cycle evenly within each split. No evaluation task computes
    the same function (on the probe inputs) as any training task or any other evaluation task."""
    train_depths, ood_depths = tuple(sorted(train_depths)), tuple(sorted(ood_depths))
    if not train_depths or not ood_depths or min(ood_depths) <= max(train_depths):
        raise ValueError("ood_depths must all be deeper than every train depth")
    pair_depths = tuple(d for d in train_depths if d >= 2) or (2,)
    rng = random.Random(90_000 + seed)
    cands = composable_pairs()
    held = sorted(rng.sample(cands, min(n_heldout_pairs, len(cands))))
    banned = set(held)
    seen: set = set()          # behaviours already used by an evaluation task or by training

    def draw(gen, depths, n, split, distinct: bool) -> list[Task]:
        out, i, tries = [], 0, 0
        while len(out) < n:
            tries += 1
            if tries > 200 * max(1, n):
                raise RuntimeError(f"could not draw {n} distinct {split} tasks (got {len(out)})")
            d = depths[i % len(depths)]
            t = gen.task(d)
            fp = _behaviour(t.steps)
            if distinct and fp in seen:
                continue
            if distinct:
                seen.add(fp)
            i += 1
            t.uid = f"{split}-s{seed}-{len(out)}"
            t.meta.update(split=split, depth=t.depth, pairs=sorted(f"{a}>{b}" for a, b in op_pairs(t.steps)),
                          program=" | ".join(str(s) for s in t.steps), behaviour=hash(fp))
            out.append(t)
        seen.update(_behaviour(t.steps) for t in out)
        return out

    base = 1_000_003 * (seed + 1)
    # training may repeat a function with new examples (there are only 23 one-step functions); evaluation never repeats
    # one, and never asks for a function training saw. The id split is therefore drawn at depth >= 2.
    train = draw(_Constrained(base + 1, banned, False, depth_cap), train_depths, n_train, "train", False)
    ev = (draw(_Constrained(base + 2, banned, False, depth_cap), pair_depths, n_id, "id", True)
          + draw(_Constrained(base + 3, banned, True, depth_cap), pair_depths, n_ood_pair, "ood-pair", True)
          + draw(_Constrained(base + 4, banned, False, depth_cap), ood_depths, n_ood_depth, "ood-depth", True))
    spec = {"seed": seed, "n_train": n_train, "n_id": n_id, "n_ood_pair": n_ood_pair, "n_ood_depth": n_ood_depth,
            "train_depths": list(train_depths), "ood_depths": list(ood_depths), "n_heldout_pairs": len(held),
            "depth_cap": depth_cap, "candidate_pairs": len(cands)}
    split = TaskSplit(train, ev, held, spec)
    split.spec["fingerprints"] = split.fingerprints()
    return split


def subset(split: TaskSplit, per_split: int) -> TaskSplit:
    """The first `per_split` tasks of train and of each evaluation split (smoke runs); 0 keeps everything."""
    if not per_split:
        return split
    ev = [t for s in SPLITS for t in split.by_split(s)[:per_split]]
    out = TaskSplit(split.train[:per_split], ev, split.heldout_pairs, {**split.spec, "subset": per_split})
    out.spec["fingerprints"] = out.fingerprints()
    return out


def _task_json(t: Task) -> dict:
    return {"uid": t.uid, "steps": [[s.op, s.k] for s in t.steps], "examples": t.examples, "tests": t.tests,
            "meta": t.meta}


def _task_from(d: dict) -> Task:
    return Task(d["uid"], tuple(Step(op, k) for op, k in d["steps"]), [tuple(map(list, e)) for e in d["examples"]],
                [tuple(map(list, e)) for e in d["tests"]], d.get("meta", {}))


def save_split(split: TaskSplit, path) -> None:
    with open(path, "w") as f:
        json.dump({"spec": split.spec, "heldout_pairs": [list(p) for p in split.heldout_pairs],
                   "train": [_task_json(t) for t in split.train], "eval": [_task_json(t) for t in split.eval]}, f)


def load_split(path) -> TaskSplit:
    with open(path) as f:
        d = json.load(f)
    return TaskSplit([_task_from(t) for t in d["train"]], [_task_from(t) for t in d["eval"]],
                     [tuple(p) for p in d["heldout_pairs"]], d.get("spec", {}))


__all__ = ["SPLITS", "TaskSplit", "build_split", "composable_pairs", "load_split", "op_pairs", "save_split", "subset"]
