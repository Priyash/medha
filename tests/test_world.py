"""The world must keep growing, depth must be honest, and a failed capability gate must stop a rung.

8 Dec: the "growing" world stopped growing after cycle 5 (a child cut to 6 steps was a copy of its parent);
23 of 30 nominal depth-6 tasks had an equivalent program of at most 4 steps, so the reach plateau at 6 was the
search's depth limit; and the open rung ran CAC although its gate was below the pre-registered floor.
"""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from medha.compounding.depth import FAST, FunctionTable, run_fast
from medha.compounding.dsl import PRIMITIVES, Step, TaskGenerator, run_steps, viable
from medha.compounding.sandbox import Executor
from medha.compute.plan import RUNGS, gated
from medha.compute.plan import Step as PlanStep

ROOT = Path(__file__).resolve().parents[1]

# streams of the committed (pre-9-Dec) generator, for TaskGenerator(3, grammar=..., grammar_seed=1), depths 2-4
OLD = {
    "iid": ["reverse add(3) | ([1, 1, 9, 8, 0], [3, 11, 12, 4, 4])",
            "dedupe keep_gt(2) sort | ([3, 1, 0, 8, 3, 5, 9], [3, 5, 8, 9])",
            "cumsum drop(2) dedupe mul(3) | ([4, 3, 4, 9, 8], [33, 60, 84])"],
    "latent": ["sort square | ([0, 1, 1, 9, 8, 0, 3], [0, 0, 1, 1, 9, 64, 81])",
               "sort square take(4) | ([9, 7, 4, 3, 1, 0], [0, 1, 9, 16])",
               "cumsum keep_odd square cumsum | ([0, 7, 9, 6, 0, 4], [49])"],
    "growing": ["sort square | ([9, 7, 9, 1, 9, 0, 7], [0, 1, 49, 49, 81, 81, 81])",
                "sort square cumsum | ([0, 1, 1, 9, 8, 0, 3], [0, 0, 1, 2, 11, 75, 156])",
                "sort square cumsum keep_odd | ([5, 3, 9, 7, 4], [9, 25, 99])"],
}


def _sig(gen):
    return [" ".join(str(s) for s in t.steps) + " | " + str(t.examples[0]) for t in gen.batch([2, 3, 4])]


def test_preregistered_streams_are_unchanged():
    for grammar in ("iid", "latent"):
        assert _sig(TaskGenerator(3, grammar=grammar, grammar_seed=1)) == OLD[grammar], grammar
    old = TaskGenerator(3, grammar="growing", grammar_seed=1, growth="truncate")
    old.grow(), old.grow()
    assert _sig(old) == OLD["growing"]          # the old rule is kept, only to reproduce old runs


def test_fast_ops_match_the_dsl():
    rng = random.Random(0)
    cases = [[], [5], [3, 3, 3], list(range(12, 0, -1))] + [[rng.randint(0, 9) for _ in range(rng.randint(1, 9))]
                                                            for _ in range(40)]
    for op, (ks, _) in PRIMITIVES.items():
        for k in ks:
            for xs in cases:
                assert FAST[op](list(xs), k) == run_steps((Step(op, k),), list(xs)), (op, k, xs)


def test_function_table_finds_the_collapses():
    t = FunctionTable(3)
    S = Step
    assert t.min_depth((S("reverse"), S("reverse"))) == 0
    assert t.min_depth((S("sort"), S("sort"))) == 1
    assert t.min_depth((S("add", 1), S("add", 2))) == 1
    assert t.min_depth((S("take", 2), S("take", 4))) == 1
    assert t.min_depth((S("square"), S("cumsum"))) == 2
    assert t.lower_bound((S("cumsum"),) * 5) >= 4          # beyond the table: a lower bound
    w = t.chunk_for_outputs([run_fast((S("sort"), S("sort")), xs) for xs in t.inputs])
    assert w == (S("sort"),)                               # the witness is a shortest program


def test_the_growing_world_keeps_growing():
    for seed in range(5):
        g = TaskGenerator(1, grammar="growing", grammar_seed=seed)
        added = [len(g.grow()) for _ in range(30)]
        assert sum(added[-10:]) >= 15, (seed, added)        # still growing after 30 cycles
        assert all(viable(r) for r in g.routines[8:])
        for i in range(8, len(g.routines)):                 # every child is a real composition of earlier ones
            r, earlier = g.routines[i], g.routines[:i]
            assert any(r[:j] in earlier and r[j:] in earlier for j in range(1, len(r))), (seed, i)
    old = TaskGenerator(1, grammar="growing", grammar_seed=0, growth="truncate")
    assert sum(len(old.grow()) for _ in range(5)) > 0 and sum(len(old.grow()) for _ in range(15)) == 0


def test_streams_of_one_grammar_seed_grow_identically():
    a = TaskGenerator(101, grammar="growing", grammar_seed=4)
    b = TaskGenerator(202, grammar="growing", grammar_seed=4)
    for _ in range(10):
        assert a.grow() == b.grow()
    assert a.routines == b.routines


@pytest.mark.parametrize("grammar", ["iid", "growing"])
def test_irreducible_tasks_are_as_deep_as_they_say(grammar):
    gen = TaskGenerator(5, grammar=grammar, grammar_seed=2, irreducible=True, depth_cap=3)
    if grammar == "growing":
        for _ in range(4):
            gen.grow()
    ex = Executor()
    table = gen.depth_table()
    for d in (1, 2, 3, 4, 5):
        for t in gen.batch([d] * 5):
            lb = table.lower_bound(t.steps)
            assert t.meta["min_depth_lb"] == lb
            assert lb >= min(d, 4), (d, t.steps, lb)       # exact up to the cap, a lower bound beyond it
            assert t.meta["min_depth"] == (lb if lb <= 3 else None)
        assert ex.verify(t.reference_code(), t.examples + t.tests).ok


def test_open_rungs_run_cac_only_after_their_gate_passes():
    open_rung = RUNGS["open"]
    gate, cac = open_rung.steps
    assert gate.out.endswith("gate_kaggle_open.json")
    assert "--irreducible" in gate.argv() and gate.argv()[gate.argv().index("--grammar") + 1] == "growing"
    assert "--primitives" in gate.argv()                    # the gate measures the solver the run uses
    argv = cac.argv()
    assert argv[argv.index("--require-gate") + 1] == gate.out
    for name, r in RUNGS.items():                           # every cac step after a gate on its model is gated
        seen = set()
        for s in r.steps:
            if s.kind == "gate":
                seen.add((s.model, s.thinking))
            elif s.kind == "cac" and (s.model, s.thinking) in seen:
                assert s.require_gate, name
    lone = gated([PlanStep("cac", "qwen3-4b")])[0]          # no gate before it: nothing to require
    assert lone.require_gate == ""


def _run_cac(tmp_path, verdict):
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"verdict": verdict}))
    return subprocess.run([sys.executable, "scripts/run_cac.py", "--preset", "smoke", "--cycles", "1", "--arms", "cac",
                           "--require-gate", str(gate), "--out", str(tmp_path / "out")],
                          cwd=ROOT, capture_output=True, text=True, timeout=300, check=False)


def test_run_cac_refuses_when_the_gate_did_not_pass(tmp_path):
    r = _run_cac(tmp_path, "RECALIBRATE the task suite")
    assert r.returncode == 75 and "RECALIBRATE" in r.stdout, r.stdout + r.stderr
    assert not (tmp_path / "out").exists()
    r = _run_cac(tmp_path, "PROCEED")
    assert r.returncode == 0 and (tmp_path / "out" / "cac__s0.json").exists(), r.stdout + r.stderr


def test_deep_square_chains_never_crash_printing_and_prompts_abbreviate_only_the_huge():
    """12 Dec: seed 145 of the amplification confirmation died in Solver.prompt on a 4,300+ digit integer
    (13 `square`s), because Python >= 3.11 refuses int -> str past 4,300 digits."""
    from medha.compounding.solver import shown_list

    big = run_steps([Step("square")] * 13, [9, 3])[0]
    assert len(str(big)) > 4300 and json.loads(json.dumps([big]))[0] == big   # prints, and JSON records round-trip
    assert shown_list([1, -2, 30]) == str([1, -2, 30]) and shown_list([]) == "[]"
    edge = 10 ** 4299                                      # 4,300 digits: printable before, so shown as before
    assert shown_list([edge]) == str([edge])
    assert shown_list([7, big, -big]) == f"[7, <{len(str(big))}-digit integer>, <-{len(str(big))}-digit integer>]"


def _filler(steps, routines):
    """Steps of `steps` that no tiling by whole routines can cover: the fewest lone primitives that complete it."""
    n = len(steps)
    best = [0] + [10 ** 9] * n
    for i in range(n):
        if best[i] >= 10 ** 9:
            continue
        best[i + 1] = min(best[i + 1], best[i] + 1)                    # a lone primitive
        for r in routines:
            if steps[i:i + len(r)] == tuple(r):
                best[i + len(r)] = min(best[i + len(r)], best[i])      # a whole routine
    return best[n]


def test_the_whole_world_shows_complete_routines_at_exactly_the_depth_asked():
    """13 Dec: whole=True builds a task from complete routines whose lengths sum to the depth. A lone primitive appears
    only to fill a single remaining step (or a gap no routine fits), so a tiling needs at most a couple."""
    whole = TaskGenerator(7, grammar="growing", grammar_seed=2, whole=True, p_primitive=0.0)
    cut = TaskGenerator(7, grammar="growing", grammar_seed=2, whole=False, p_primitive=0.0)
    for _ in range(12):
        whole.grow(), cut.grow()
    assert whole.routines == cut.routines                  # the same world; only how it is shown differs
    fill_whole = fill_cut = 0
    for depth in (4, 9, 15, 22, 30):
        for _ in range(6):
            t, u = whole.task(depth), cut.task(depth)
            assert t.depth == u.depth == depth
            fill_whole += _filler(t.steps, whole.routines)
            fill_cut += _filler(u.steps, cut.routines)
    assert fill_whole <= 30                                # at most a filler a task on average
    # (a cut task is not far from tileable either: a routine is a + b, so its first steps are the whole routine a.
    # What the cut world hides is the tail of the newest routine, which no tiling by older routines can cover.)
    assert fill_cut >= fill_whole


def test_the_whole_world_is_off_by_default_and_changes_no_earlier_stream():
    a = TaskGenerator(3, grammar="growing", grammar_seed=1)
    b = TaskGenerator(3, grammar="growing", grammar_seed=1, whole=False)
    for _ in range(3):
        a.grow(), b.grow()
    assert [str(s) for s in a.task(9).steps] == [str(s) for s in b.task(9).steps]
