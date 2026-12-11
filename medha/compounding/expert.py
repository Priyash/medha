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


def final_world(record: dict, stream: int = 5) -> TaskGenerator:
    """A fresh sealed stream (`1000 * seed + stream`, never used by the run) of the run's world, grown to its
    last cycle, so the student is judged on tasks it never saw, at the world's final structure."""
    cfg, seed = record["config"], record["seed"]
    gen = TaskGenerator(1000 * seed + stream, grammar=cfg["grammar"], grammar_seed=seed,
                        irreducible=cfg.get("irreducible", False), depth_cap=cfg.get("depth_cap", 4),
                        n_examples=cfg.get("n_examples", 4))
    if cfg["grammar"] == "growing":
        for _ in range(max(0, len(record.get("cycles", [])) - 1)):
            gen.grow()
    return gen


def pass_at_k(solver, tasks, k: int) -> dict:
    """Share of tasks solved within k samples, per depth and overall (no library)."""
    by_depth: dict[int, list[int]] = {}
    for t, at in zip(tasks, solver.attempt_many(tasks, Library(), samples=k)):
        by_depth.setdefault(t.depth, []).append(int(at.solved))
    per = {d: sum(v) / len(v) for d, v in sorted(by_depth.items())}
    allv = [x for v in by_depth.values() for x in v]
    return {"by_depth": per, "overall": sum(allv) / max(1, len(allv))}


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
