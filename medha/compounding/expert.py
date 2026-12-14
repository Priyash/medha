"""Closing the loop through the weights: expert iteration on the system's own verified programs.

Until 9 Dec nothing in any real run changed the model: the LLM's weights were the same in cycle 20 as in cycle 1,
and the parts that learned were a bigram over 25 symbols and memory slots. compile.py (the CAC-G compile step:
CompileCorpus, ReachPreservingDistiller) existed but no script called it. This module and scripts/run/run_compile.py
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
    library = {k: v for r in records for k, v in r.get("library", {}).items()}   # every record's helpers
    return {**last, "verified": verified, "library": library, "merged_from": len(records)}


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


def covered(tasks, record: dict, executor=None) -> list[bool]:
    """Whether some verified program of the run already computes each task (on its shown examples and its hidden
    tests): a student that solves only covered tasks recalls what it was taught; solving uncovered ones is
    generalisation to compositions it never saw. A solve the model wrote (code, no step program) is run in the
    sandbox on every task's inputs at once (`executor`, made if needed), so what the student itself wrote in an
    earlier generation counts as taught too."""
    from .depth import run_fast

    verified = record.get("verified", [])
    progs = {tuple(v["program"]) for v in verified if v.get("program")}
    steps = [[parse_step(s) for s in p] for p in progs]
    out = []
    for t in tasks:
        pairs = list(t.examples) + list(t.tests)
        out.append(any(all(run_fast(st, list(xs)) == list(ys) for xs, ys in pairs) for st in steps))
    codes = sorted({v["code"] for v in verified if not v.get("program") and v.get("code")})
    if codes and not all(out):
        from .sandbox import Executor
        from .solver import PRIMITIVE_SOURCE
        executor = executor or Executor(timeout=30.0)
        # a model-written solve may call the DSL's primitives and the run's library helpers: run it with both
        # (the helpers every merged record ended with; one retired before the end is missing, which can only
        # make a task look uncovered, never covered)
        prelude = PRIMITIVE_SOURCE + "\n" + "\n".join(e["code"] for e in record.get("library", {}).values()
                                                     if isinstance(e, dict) and e.get("code"))
        open_ = [i for i, c in enumerate(out) if not c]
        for code in (prelude + "\n" + c for c in codes):
            if not open_:
                break
            open_ = _code_open(executor, code, tasks, open_)
        still = set(open_)
        out = [c or i not in still for i, c in enumerate(out)]
    return out


def _code_computes(executor, code: str, tasks) -> list[bool]:
    """For each task, whether `code` (a solve()) maps every example and test input to its output."""
    pairs = [list(t.examples) + list(t.tests) for t in tasks]
    outs = executor.run(code, [list(xs) for ps in pairs for xs, _ in ps])
    if outs is None:
        return [False] * len(tasks)
    res, i = [], 0
    for ps in pairs:
        res.append(all(o == list(y) for o, (_, y) in zip(outs[i:i + len(ps)], ps)))
        i += len(ps)
    return res


def _code_open(executor, code: str, tasks, open_: list[int]) -> list[int]:
    """The tasks of `open_` that `code` does not compute: all at once, task by task if the batch fails (one
    crashing input must not hide the tasks the code does compute)."""
    sub = [tasks[i] for i in open_]
    pairs = [list(t.examples) + list(t.tests) for t in sub]
    if executor.run(code, [list(xs) for ps in pairs for xs, _ in ps]) is None:
        return [i for i in open_ if not _code_computes(executor, code, tasks[i:i + 1])[0]]
    return [i for i, ok in zip(open_, _code_computes(executor, code, sub)) if not ok]


def select_judge_tasks(gen, depths, record: dict, uncovered: int, covered_n: int, pool: int, executor=None):
    """The judge's tasks for the generalisation test: per depth, `pool` fresh tasks drawn in order from `gen`,
    then the first `uncovered` that no verified program of `record` computes and the first `covered_n` that one
    does (fewer if the pool has fewer). Fixed before any student is scored (it depends on the corpora and the
    world only), so a depth where the world repeats itself contributes few uncovered tasks rather than none being
    looked for. Returns (tasks, covered flags), depth by depth in the order given."""
    tasks, flags = [], []
    for d in depths:
        drawn = [gen.task(d) for _ in range(pool)]
        cov = covered(drawn, record, executor)
        unc = [t for t, c in zip(drawn, cov) if not c][:uncovered]
        cv = [t for t, c in zip(drawn, cov) if c][:covered_n]
        tasks += unc + cv
        flags += [False] * len(unc) + [True] * len(cv)
    return tasks, flags


def contribution(record: dict) -> dict:
    """Who found a run's verified training solves: the model (code) or the symbolic search (a step program).
    Records written before 14 Dec carry no source; their solves are counted by whether a program was kept."""
    n = Counter(v.get("source") or ("symbolic" if v.get("program") else "llm") for v in record.get("verified", []))
    llm = [v["depth"] for v in record.get("verified", []) if (v.get("source") or ("symbolic" if v.get("program")
                                                                                   else "llm")) == "llm"]
    return {"llm": n.get("llm", 0), "symbolic": n.get("symbolic", 0), "llm_max_depth": max(llm, default=0)}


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


def selfteach_verdict(scores: dict, generations: list[str], margin: float = 0.05, covered_flags=None) -> dict:
    """The pre-registered rules for a multi-generation run, judged on one fresh task set of the final world.
    growth: the last generation's student beats the first by >= margin overall. compounding: the last student
    beats the frozen control (the same generations of experience gathered by the search alone, in the same
    worlds, distilled the same way) by >= margin. PASS needs both.

    With `covered_flags` (14 Dec, the generalisation study) the same rules are also read on the tasks no program
    of any corpus computes (`uncovered`), and against the random-program control (`dreams`) if it was judged:
    pass_uncovered needs growth and compounding there (and beating dreams, when present). The 12 Dec selfteach
    run passed overall while its students solved 1-2 of the 30 uncovered tasks: overall pass mostly measures
    recall of what the search had already found, so the uncovered reading is the one the 14 Dec study decides on
    (pooled over seeds by scripts/eval/selfteach_report.py)."""
    first, last = scores[generations[0]]["overall"], scores[generations[-1]]["overall"]
    frozen = scores["frozen"]["overall"] if "frozen" in scores else None
    growth = last >= first + margin
    compounding = frozen is not None and last >= frozen + margin
    out = {"growth": growth, "compounding": compounding, "pass": growth and compounding,
           "overall": {n: scores[n]["overall"] for n in scores}, "reach": {n: scores[n]["reach"] for n in scores},
           "monotone": all(scores[a]["overall"] <= scores[b]["overall"] + 1e-9
                           for a, b in zip(generations, generations[1:]))}
    if covered_flags is not None and any(not c for c in covered_flags):
        unc = {n: _uncovered_rate(s["solved"], covered_flags) for n, s in scores.items() if "solved" in s}
        f, l = unc.get(generations[0]), unc.get(generations[-1])
        g = f is not None and l is not None and l >= f + margin
        c = "frozen" in unc and l is not None and l >= unc["frozen"] + margin
        d = "dreams" not in unc or (l is not None and l >= unc["dreams"] + margin)
        out.update({"uncovered": unc, "n_uncovered": sum(not x for x in covered_flags), "growth_uncovered": g,
                    "compounding_uncovered": c, "beats_dreams_uncovered": d, "pass_uncovered": g and c and d})
    return out


def _uncovered_rate(solved, flags) -> float:
    xs = [s for s, f in zip(solved, flags) if not f]
    return sum(xs) / len(xs)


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
