"""Closing the loop through the weights: expert iteration on the system's own verified programs.

Until 9 Dec nothing in any real run changed the model: the LLM's weights were the same in cycle 20 as in cycle 1,
and the parts that learned were a bigram over 25 symbols and memory slots. compile.py (the CAC-G compile step:
CompileCorpus, ReachPreservingDistiller) existed but no script called it. This module and scripts/run_compile.py
run one generation:

  1. traces_from_record   every verified TRAINING solve of a CAC run as (the solver's prompt without a library,
                          a self-contained solution). A solve the symbolic search found is rendered as a
                          composition of primitives when the run's LLM had them, so the model learns to write
                          what the amplified system found (expert iteration, ExIt / STaR with a verifier).
  2. distil               ReachPreservingDistiller with LoRA: cross-entropy on the corpus, KL to the base
                          (mass-covering, so the student keeps what the base could reach), restart from the base.
  3. evaluate             no-library pass@k on a FRESH sealed stream of the run's final world, base vs student.
  4. promote              only if the student beats the base by `margin` overall and loses no depth by more than
                          `depth_drop`; otherwise the base stays (the adapter is not saved).
"""

from __future__ import annotations

import hashlib
import random
from collections import Counter
from dataclasses import dataclass, field

from .compile import CompileCorpus, Trace
from .dsl import PRIMITIVES, Task, TaskGenerator
from .library import Library
from .symbolic import parse_step


def render_program(program, primitives: bool) -> str:
    """A verified step program as `solve`: nested primitive calls if the model has them, else one line a step."""
    steps = [parse_step(s) for s in program]
    if primitives:
        expr = "xs"
        for st in steps:
            expr = f"{st.op}({expr})" if PRIMITIVES[st.op][0] == (None,) else f"{st.op}({expr}, {st.k})"
        return f"def solve(xs):\n    return {expr}\n"
    body = "\n".join(f"    xs = {st.code()}" for st in steps)
    return f"def solve(xs):\n{body}\n    return xs\n"


def traces_from_record(record: dict, solver, primitives: bool | None = None) -> list[Trace]:
    """(prompt without a library, verified solution) for every verified training solve of a CAC run record."""
    if primitives is None:
        primitives = bool(record.get("config", {}).get("llm_primitives"))
    empty, out = Library(), []
    for v in record.get("verified", []):
        task = Task("v", (), [tuple(map(list, e)) for e in v["examples"]], [])
        code = render_program(v["program"], primitives) if v.get("program") else v["code"]
        out.append(Trace(solver.prompt(task, empty), f"```python\n{code}```", v["cycle"], max(1, v["samples"])))
    return out


def replay_record(out, cycles: int = 20, seed: int = 0, preset: str = "kaggle", world_offset: int = 0,
                  arm: str = "reference") -> dict:
    """A CAC run with no LLM (NullBackend) on a CPU: the open-ended configuration with every lead, i.e. the
    `open` rung's cac arm. Its verified training solves are what the symbolic search and library found and the
    model never wrote (on 8 Dec the model solved 1 of 519): the corpus that tests whether the system's own
    experience can flow into the weights. Written to <out>/cac__s<seed>.json."""
    from .backends import NullBackend
    from .leads import lead_config
    from .loop import CACRun

    cfg = lead_config(arm, cycles, preset)     # arm: one of the four leads switched (medha/compounding/leads.py)
    if world_offset:
        import dataclasses
        cfg = dataclasses.replace(cfg, world_offset=world_offset)
    random.seed(seed)
    return CACRun(cfg, "cac", seed, out, backend=NullBackend()).run(log=lambda *_: None)


def _length(v: dict) -> int:
    """Steps of the verified program (its task's depth when only code was kept)."""
    return len(v["program"]) if v.get("program") else v["depth"]


def dream_tasks(record: dict, stream: int = 7) -> list[Task]:
    """One task per verified solve, of the same length, from the DSL's prior (grammar "iid": each step drawn
    independently, none of the run's world routines), on a stream the run never used."""
    cfg = record["config"]
    gen = TaskGenerator(1000 * record["seed"] + stream, grammar="iid", irreducible=cfg.get("irreducible", False),
                        depth_cap=cfg.get("depth_cap", 4))
    return [gen.task(_length(v)) for v in record.get("verified", [])]


def dream_traces(record: dict, solver, primitives: bool | None = None, stream: int = 7) -> list[Trace]:
    """The control corpus for expert iteration: dream_tasks' programs with the same cycle and sample weights as
    the solves they stand for, shown and rendered exactly as the experience corpus is. Distilling it measures
    what the model gains from learning the DSL as such; the experience corpus beats it only if what the system
    found at its frontier (the world's routines) teaches more than random programs of equal length."""
    if primitives is None:
        primitives = bool(record.get("config", {}).get("llm_primitives"))
    empty, out = Library(), []
    for v, task in zip(record.get("verified", []), dream_tasks(record, stream)):
        shown = Task("d", (), task.examples, [])
        code = render_program([str(s) for s in task.steps], primitives)
        out.append(Trace(solver.prompt(shown, empty), f"```python\n{code}```", v["cycle"], max(1, v["samples"])))
    return out


def corpus_lengths(record: dict) -> dict[int, int]:
    """How many verified programs the corpus holds at each length."""
    return dict(sorted(Counter(_length(v) for v in record.get("verified", [])).items()))


def task_fingerprint(tasks) -> str:
    """Names an evaluation set, so a base score measured once is reused only on exactly the same tasks."""
    h = hashlib.sha256()
    for t in tasks:
        h.update(repr((t.depth, t.examples, t.tests)).encode())
    return h.hexdigest()[:16]


def final_world(record: dict, stream: int = 5) -> TaskGenerator:
    """A fresh sealed stream (`1000 * seed + stream`, never used by the run) of the run's world, grown to its
    last cycle, so the student is judged on tasks it never saw, at the world's final structure."""
    cfg, seed = record["config"], record["seed"]
    gen = TaskGenerator(1000 * seed + stream, grammar=cfg["grammar"], grammar_seed=seed,
                        irreducible=cfg.get("irreducible", False), depth_cap=cfg.get("depth_cap", 4),
                        n_examples=cfg.get("n_examples", 4))
    if cfg["grammar"] == "growing":
        for _ in range(cfg.get("world_offset", 0) + max(0, len(record.get("cycles", [])) - 1)):
            gen.grow()
    return gen


def merge_records(records: list[dict]) -> dict:
    """Several runs' verified solves as one corpus (expert iteration trains each generation from the base on
    everything gathered so far). Cycles are renumbered run after run, so recency weighting still favours the
    latest generation; the world, depths and seed are the last run's (the student is judged where the system
    now is)."""
    if not records:
        raise ValueError("no records")
    last = records[-1]
    if len(records) == 1:
        return last
    verified, offset = [], 0
    for r in records:
        verified += [{**v, "cycle": v["cycle"] + offset} for v in r.get("verified", [])]
        offset += len(r.get("cycles", []))
    return {**last, "verified": verified, "merged_from": len(records)}


def pass_at_k(solver, tasks, k: int) -> dict:
    """Share of tasks solved within k samples, per depth and overall (no library), and each task's outcome in
    order (`solved`), so two students judged on the same tasks can be compared task by task."""
    by_depth: dict[int, list[int]] = {}
    solved = []
    for t, at in zip(tasks, solver.attempt_many(tasks, Library(), samples=k)):
        by_depth.setdefault(t.depth, []).append(int(at.solved))
        solved.append(int(at.solved))
    per = {d: sum(v) / len(v) for d, v in sorted(by_depth.items())}
    return {"by_depth": per, "overall": sum(solved) / max(1, len(solved)), "solved": solved}


def covered(tasks, record: dict) -> list[bool]:
    """Whether some verified program of the run already computes each task (on its shown examples and its hidden
    tests): a student that solves only covered tasks recalls what it was taught; solving uncovered ones is
    generalisation to compositions it never saw."""
    from .depth import run_fast

    progs = {tuple(v["program"]) for v in record.get("verified", []) if v.get("program")}
    steps = [[parse_step(s) for s in p] for p in progs]
    out = []
    for t in tasks:
        pairs = list(t.examples) + list(t.tests)
        out.append(any(all(run_fast(st, list(xs)) == list(ys) for xs, ys in pairs) for st in steps))
    return out


def split_by(result: dict, flags: list[bool]) -> dict:
    """pass@k on the tasks a flag marks and on the rest."""
    yes = [s for s, f in zip(result["solved"], flags) if f]
    no = [s for s, f in zip(result["solved"], flags) if not f]
    return {"covered": sum(yes) / len(yes) if yes else None, "n_covered": len(yes),
            "uncovered": sum(no) / len(no) if no else None, "n_uncovered": len(no)}


@dataclass
class Promotion:
    promote: bool
    reasons: list = field(default_factory=list)


def promote(base: dict, student: dict, margin: float = 0.02, depth_drop: float = 0.1) -> Promotion:
    reasons = []
    if student["overall"] - base["overall"] < margin:
        reasons.append(f"no-library pass@k {base['overall']:.3f} -> {student['overall']:.3f} (< +{margin})")
    for d, b in base["by_depth"].items():
        s = student["by_depth"].get(d, 0.0)
        if b - s > depth_drop:
            reasons.append(f"depth {d} fell {b:.2f} -> {s:.2f}")
    return Promotion(not reasons, reasons)


def corpus_rows(traces, current: int, chat=None, eos: str = "") -> list[tuple[str, str, float]]:
    """CompileCorpus weighting (recent cycles and hard-won solves weigh most); `chat` formats a prompt the way
    the model sees it at generation time, `eos` ends each target."""
    rows = CompileCorpus(window=None).build(traces, current)
    return [((chat(p) if chat else p), y + eos, w) for p, y, w in rows]


# ---------------------------------------------------------------- generations: the judge (12 Dec)

def model_reach(by_depth: dict, bar: float = 0.5) -> int:
    """The deepest depth up to which every depth is solved at pass@k >= bar (0: not even depth 1)."""
    reach = 0
    for d in sorted(int(x) for x in by_depth):
        if by_depth.get(d, by_depth.get(str(d), 0.0)) < bar:
            break
        reach = d
    return reach


def judge(models, tasks, k: int) -> dict:
    """Every model on the same tasks. `models`: (name, make_solver) pairs, made one at a time, so a GPU holds
    one adapter at a time. Returns each model's pass@k (overall, by depth, task by task) and its reach."""
    out = {}
    for name, make in models:
        r = pass_at_k(make(), tasks, k)
        r["reach"] = model_reach(r["by_depth"])
        out[name] = r
    return out


def selfteach_verdict(scores: dict, generations: list[str], margin: float = 0.05) -> dict:
    """The pre-registered rules for a multi-generation run, judged on one fresh task set of the final world.
    growth: the last generation's student beats the first by >= margin overall. compounding: the last student
    beats the frozen control (the same generations of experience gathered by the search alone, in the same
    worlds, distilled the same way) by >= margin. PASS needs both."""
    first, last = scores[generations[0]]["overall"], scores[generations[-1]]["overall"]
    frozen = scores["frozen"]["overall"] if "frozen" in scores else None
    growth = last >= first + margin
    compounding = frozen is not None and last >= frozen + margin
    return {"growth": growth, "compounding": compounding, "pass": growth and compounding,
            "overall": {n: scores[n]["overall"] for n in scores}, "reach": {n: scores[n]["reach"] for n in scores},
            "monotone": all(scores[a]["overall"] <= scores[b]["overall"] + 1e-9
                            for a, b in zip(generations, generations[1:]))}
