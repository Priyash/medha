"""Problem 6.60 as a policy search (problems/no_five_sphere_policy.py): the fixed engine's exact incremental bookkeeping
(block, pair counts / swap deltas, block_gain) against brute force, the combined program in the sandbox, refusal of
engine tampering, the seed policies, certification and record saving, and the loop's framed-problem hooks.

MEDHA_SLOW=1 also runs the 20 s check that the tabu seed reaches 31 at n = 12 in the sandbox."""

from __future__ import annotations

import itertools
import json
import os
import re
import time
from pathlib import Path

import numpy as np
import pytest

from medha.core.runner import ProgramRunner
from medha.discovery import prompt as prompts
from medha.discovery.evaluate import Evaluator, defines_entry
from medha.discovery.loop import Loop, LoopConfig
from medha.discovery.novelty import NoveltyFilter
from medha.discovery.problem import SEARCH_ENTRY
from medha.discovery.problems import PROBLEMS, get
from medha.discovery.problems.no_five_sphere import degenerate_quintuples
from medha.discovery.problems.no_five_sphere_policy import (END, POLICY_PROMPT_LINES, START, NoFiveSpherePolicy660,
                                                            certify)
from medha.discovery.propose import ControlProposer, MutationProposer, ScriptedProposer, tunable_constants
from medha.discovery.state import Program

DATA = Path(__file__).resolve().parents[1] / "data" / "constructions"


def published(n):
    return json.loads((DATA / f"6.60_alphaevolve_n{n}.json").read_text())["construction"]


def engine_ns(problem):
    ns = {"__name__": "__engine_test__"}
    exec(compile(problem.seed_program(), "<6.60p>", "exec"), ns)    # our own engine + seed policy
    return ns


def new_state(ns, n):
    return ns["State"](n, time.time(), time.time() + 1e6)


def violations(xyz, cells):
    return degenerate_quintuples([xyz[c].tolist() for c in cells])[0] if len(cells) >= 5 else 0


def brute_block(st, xyz):
    S = list(st.points())
    base = violations(xyz, S)
    out = np.zeros(st.ncell, dtype=np.int64)
    for c in range(st.ncell):
        out[c] = base - violations(xyz, [p for p in S if p != c]) if c in S else violations(xyz, S + [c]) - base
    return out


def structured_sets(n):
    """Sets that reach every branch of the exact sphere finder: generic spheres, planes z = const (c != 0), vertical
    planes (c = 0), and cocircular / collinear quadruples (K = 0, every cell on "the sphere")."""
    cell = lambda x, y, z: (x * n + y) * n + z                                          # noqa: E731
    return [
        [cell(x, y, 0) for x, y in [(0, 0), (1, 0), (0, 1), (2, 3), (3, 1)]] + [cell(1, 1, 2), cell(2, 0, 3)],
        [cell(x, x, z) for x, z in [(0, 0), (1, 2), (2, 1), (3, 3)]] + [cell(0, 3, 1), cell(2, 2, 0)],   # plane x = y
        [cell(1, 0, 1), cell(1, 2, 1), cell(0, 1, 1), cell(2, 1, 1), cell(3, 3, 0), cell(0, 2, 3)],   # a circle
        [cell(0, 0, 0), cell(1, 1, 1), cell(2, 2, 2), cell(3, 3, 3), cell(0, 1, 3), cell(3, 0, 1)],   # a line
        [cell(*p) for p in [(1, 1, 3), (1, 3, 1), (3, 1, 1), (1, 1, 1 + 0), (2, 2, 2), (0, 2, 3), (3, 0, 2)]],
    ]


# ---------------------------------------------------------------- engine against brute force
@pytest.mark.parametrize("n", [4, 5, 6])
def test_engine_block_violations_and_swap_deltas_agree_with_brute_force(n):
    p = NoFiveSpherePolicy660(n)
    ns = engine_ns(p)
    rng = np.random.default_rng(n)
    sets = [list(rng.choice(n ** 3, int(rng.integers(5, 12)), replace=False)) for _ in range(4)] + structured_sets(n)
    for cells in sets:
        st = new_state(ns, n)
        xyz = st.coords
        for c in cells:
            st._add(int(c))
        for c in list(rng.choice(cells, 2, replace=False)):                         # removals keep it exact too
            st._remove(int(c))
        st._add(int(cells[0])) if int(cells[0]) not in st.points() else None
        assert st.violations == violations(xyz, list(st.points()))
        assert (st.block == brute_block(st, xyz)).all()
        assert set(st.free_cells()) == {c for c in range(st.ncell) if not st.in_set[c] and st.block[c] == 0}
        before = st.violations
        for q in list(st.points())[:3]:
            d = st.swap_deltas(int(q))
            rest = [x for x in st.points() if x != q]
            for c in rng.choice([c for c in range(st.ncell) if not st.in_set[c]], 6, replace=False):
                want = violations(xyz, rest + [int(c)]) - before
                assert d[c] == want == st.swap_delta(int(q), int(c))
            assert (d[st.points()] >= 1 << 40).all()
        pts, D = st.swap_matrix()
        assert all((D[i] == st.swap_deltas(int(q))).all() for i, q in enumerate(pts))


@pytest.mark.parametrize("n", [4, 5, 6])
def test_block_gain_matches_brute_force_and_is_refreshed_after_every_change(n):
    p = NoFiveSpherePolicy660(n)
    ns = engine_ns(p)
    rng = np.random.default_rng(10 + n)
    sets = [list(rng.choice(n ** 3, int(rng.integers(4, 9)), replace=False)) for _ in range(3)] + structured_sets(n)
    for cells in sets:
        st = new_state(ns, n)
        xyz = st.coords
        for c in cells:
            st._add(int(c))
        for step in range(3):
            S = list(st.points())
            free = [int(f) for f in st.free_cells()]
            outside = [c for c in range(st.ncell) if not st.in_set[c]]
            for c in [int(c) for c in rng.choice(outside, 5, replace=False)]:
                with_c = violations(xyz, S + [c])
                want = sorted(f for f in free if f != c and violations(xyz, S + [c, f]) > with_c)
                got = st.blocks_if_added(c)
                assert list(got) == want and st.block_gain(c) == len(want) and st.blocks_if_added(c) is got
            assert st.block_gain(int(S[0])) == 0                                   # points of S: nothing to add
            if step == 0:
                st._add(int(outside[0]))                                            # every change refreshes it
            else:
                st._remove(int(rng.choice(list(st.points()))))
            assert st.violations == violations(xyz, list(st.points()))


def test_compound_moves_and_undo_restore_the_state_exactly():
    p = NoFiveSpherePolicy660(6)
    ns = engine_ns(p)
    st = new_state(ns, 6)
    rng = np.random.default_rng(1)
    for c in rng.choice(216, 9, replace=False):
        st._add(int(c))
    snap = (st.block.copy(), sorted(st.points()), st.violations)
    pts = list(st.points())
    out = [c for c in range(216) if not st.in_set[c]]
    move = [("swap", int(pts[0]), out[0]), ("remove", int(pts[1])), ("add", out[1])]
    st._apply(move, lambda m, delta, s, r: False, rng)                            # rejected: everything undone
    assert (st.block == snap[0]).all() and sorted(st.points()) == snap[1] and st.violations == snap[2]
    st._apply(move, lambda m, delta, s, r: True, rng)                             # accepted: exact afterwards
    assert st.violations == violations(st.coords, list(st.points()))
    assert (st.block == brute_block(st, st.coords)).all()
    rest = [x for x in st.points() if x != st.points()[0]]
    for c in [c for c in range(216) if not st.in_set[c]][:20]:                    # pair counts survive undo too
        assert st.swap_delta(int(st.points()[0]), c) == violations(st.coords, rest + [c]) - st.violations
    bad = st.bad_moves
    st._apply(("add", int(st.points()[0])), None, rng)                            # impossible: ignored, counted
    st._apply("nonsense", None, rng)
    assert st.bad_moves == bad + 2


def test_engine_loads_the_published_n12_set_without_violations_and_blocks_every_other_cell_exactly():
    p = get("6.60p12")
    ns = engine_ns(p)
    st = new_state(ns, 12)
    st._load(published(12))
    assert st.size == 33 and st.violations == 0 and len(st.free_cells()) == 0        # maximal: nothing can be added
    xyz, S = st.coords, list(st.points())
    for c in np.random.default_rng(0).choice([c for c in range(st.ncell) if not st.in_set[c]], 5, replace=False):
        assert st.block[c] == violations(xyz, S + [int(c)])


# ---------------------------------------------------------------- the engine's safe helpers (small-model robustness)
def test_the_engine_helpers_are_safe_read_only_and_allowed_but_not_redefinable():
    p = NoFiveSpherePolicy660(6)
    ns = engine_ns(p)
    st = new_state(ns, 6)
    rng = np.random.default_rng(0)
    assert p.engine_helpers == {"bounded", "cell_mask", "random_point", "random_free_cell", "pick_min", "best_swap"}
    assert ns["random_point"](st, rng) is None and ns["best_swap"](st, rng) is None
    cells = [int(c) for c in rng.choice(216, 9, replace=False)]
    for c in cells[:4]:
        st._add(c)
    free = sorted(st.free_cells().tolist())
    assert len(free) > 2
    assert ns["random_free_cell"](st, rng, avoid=free[:-1]) == free[-1]
    assert ns["random_free_cell"](st, rng, avoid=ns["cell_mask"](st, free)) is None
    for c in cells[4:]:
        st._add(c)
    snap = (st.block.copy(), sorted(st.points()), st.violations)
    assert ns["bounded"](999, 216) == 215 and ns["bounded"](-3, 30) == 0 and ns["bounded"](4.7, 30) == 4
    m = ns["cell_mask"](st, [3, 5, 10 ** 6, -1])
    assert m.shape == (216,) and m.sum() == 2 and m[3] and m[5]
    assert st.in_set[ns["random_point"](st, rng)]
    D = np.array([[3.0, 1.0, np.inf], [1.0, 2.0, 5.0]])
    assert ns["pick_min"](D, rng) in [(0, 1), (1, 0)] and ns["pick_min"](np.array([np.inf]), rng) is None
    assert ns["pick_min"]([4, 2, 9], rng) == 1
    assert st.violations > 0
    mv = ns["best_swap"](st, rng)
    pts, Dm = st.swap_matrix()
    assert mv[0] == "swap" and st.in_set[mv[1]] and not st.in_set[mv[2]]
    assert st.swap_delta(mv[1], mv[2]) == Dm[st.conflicts() > 0][:, ~st.in_set].min()
    assert (st.block == snap[0]).all() and sorted(st.points()) == snap[1] and st.violations == snap[2]   # read-only
    seed = p.seed_program()
    uses = seed.replace(SEED_LINE, SEED_LINE + "    c = random_free_cell(state, rng, avoid=cell_mask(state))\n"
                        "    k = bounded(pick_min(state.block, rng) or 0, state.ncell)\n")
    assert p.check_program(uses) is None                         # calling the engine's helpers is allowed
    redefine = seed.replace(END, "def bounded(i, n):\n    return i\n" + END)
    assert "redefines the engine's bounded" in p.check_program(redefine)


def test_the_driver_calls_init_once_before_the_first_proposal_without_the_policy_calling_it():
    p = NoFiveSpherePolicy660(6)
    policy = ("import numpy as np\n\n\ndef init(state, rng):\n    state.memory['calls'] = state.memory.get('calls', 0) + 1\n"
              "    state.memory['first_step'] = state.step\n\n\n"
              "def propose_move(state, rng):\n    assert state.memory['calls'] == 1 and state.memory['first_step'] == 0\n"
              "    c = random_free_cell(state, rng)\n    return None if c is None else ('add', c)\n")
    code = p.compose(policy)
    assert p.check_program(code) is None
    ns = {"__name__": "__init_test__"}
    exec(compile(code, "<init>", "exec"), ns)
    out = ns["search"](p.baseline(), 0.5, 0)                     # the assert in propose_move would raise otherwise
    assert p.evaluate(out).valid and out["stats"]["moves"] > 0


# ---------------------------------------------------------------- the combined program
def test_the_combined_program_passes_the_sandbox_and_the_seed_policy_reaches_a_valid_set():
    p = get("6.60p11")
    code = p.seed_program()
    assert p.check_program(code) is None and defines_entry(code) == ""
    out = ProgramRunner().call(code, SEARCH_ENTRY, [p.baseline(), 2.0, 0], budget_s=2.0)
    assert out.ok, out.reason
    s = p.evaluate(out.value)
    assert s.valid and s.value >= 20 and certify(out.value) == s.value              # 20+ points in 2 s from 4
    assert {"moves", "moves_per_s", "best_at_move"} <= set(s.detail) and "proposals" in p.diagnostics(out.value)


def test_the_seed_policy_from_the_record_never_returns_less_than_it_started_with():
    p = NoFiveSpherePolicy660(8)
    out = engine_ns(p)["search"](published(8), 1.0, 3)
    assert p.evaluate(out).valid and len(out["construction"]) >= 23


# ---------------------------------------------------------------- the step budget (graded mode's deterministic cases)
OLD_STAT_KEYS = {"moves", "moves_per_s", "accept_share", "best_at_move", "best_at_s", "final_size", "final_violations",
                 "bad_moves", "resets"}


def test_without_a_step_budget_the_driver_runs_on_wall_time_as_before():
    p = NoFiveSpherePolicy660(6)
    for start in (p.baseline(), {"construction": []}, {"construction": [], "max_steps": True},
                  {"construction": [], "max_steps": -5}, {"construction": [], "max_steps": "50"},
                  {"construction": [], "max_steps": 0}):
        t = time.time()
        out = engine_ns(p)["search"](start, 0.4, 0)
        assert time.time() - t >= 0.25                              # ran to its time budget (0.9 * 0.4 - 0.05 s)
        assert set(out["stats"]) == OLD_STAT_KEYS                   # no step-budget keys: the stats are as before
        assert p.evaluate(out).valid
    ns = engine_ns(p)
    st = new_state(ns, 6)                                           # the old 3-argument State: wall clocks
    assert 0 <= st.elapsed() < 1 and st.time_left() > 1e5 and st._max_steps == 0


def test_a_step_budget_stops_the_driver_after_exactly_that_many_policy_calls():
    p = NoFiveSpherePolicy660(7)
    t = time.time()
    out = engine_ns(p)["search"]({"construction": [], "max_steps": 60}, 600.0, 1)
    st = out["stats"]
    assert time.time() - t < 60 and st["moves"] == 60 and st["max_steps"] == 60 and st["time_capped"] == 0
    s = p.evaluate(out)
    assert s.valid and s.detail["max_steps"] == 60 and "step budget 60" in p.diagnostics(out)
    capped = engine_ns(p)["search"]({"construction": [], "max_steps": 10 ** 9}, 0.3, 1)   # the time cap still holds
    assert capped["stats"]["time_capped"] == 1 and capped["stats"]["moves"] < 10 ** 9


def test_under_a_step_budget_a_run_is_the_same_whatever_the_speed():
    p = NoFiveSpherePolicy660(7)
    policy = p.seed_policy() + ("\n\ndef accept(move, delta, state, rng):\n"
                                "    state.memory.setdefault('clock', []).append(round(state.elapsed(), 9))\n"
                                "    state.memory.setdefault('left', []).append(round(state.time_left(), 9))\n"
                                "    return True\n")
    runs = []
    for pause in (0.0, 0.004):                                      # the second run is several times slower
        ns = {"__name__": "__speed__"}
        exec(compile(p.compose(policy), "<speed>", "exec"), ns)
        fast = ns["propose_move"]
        seen = {}

        def slow(state, rng, fast=fast, seen=seen):
            seen["memory"] = state.memory
            time.sleep(pause)
            return fast(state, rng)

        ns["propose_move"] = slow
        out = ns["search"]({"construction": [], "max_steps": 150}, 60.0, 5)
        runs.append((out, seen["memory"]))
    (a, ma), (b, mb) = runs
    assert a["construction"] == b["construction"] and a["stats"]["moves"] == b["stats"]["moves"] == 150
    assert {k: v for k, v in a["stats"].items() if k != "moves_per_s"} == \
        {k: v for k, v in b["stats"].items() if k != "moves_per_s"}
    assert a["stats"]["moves_per_s"] > 2 * b["stats"]["moves_per_s"]
    assert ma["clock"] == mb["clock"] and ma["left"] == mb["left"]  # the policy's clocks run on steps
    assert ma["clock"][-1] <= 0.9 * 60.0                             # step clock: share of steps x the time budget


def test_the_plateau_seed_is_kept_as_a_reference_variant():
    p = NoFiveSpherePolicy660(7)
    old = p.seed_program("plateau")
    assert old != p.seed_program() and "P_REMOVE" in old and p.check_program(old) is None
    ns = {"__name__": "__plateau__"}
    exec(compile(old, "<plateau>", "exec"), ns)
    assert p.evaluate(ns["search"](p.baseline(), 1.0, 0)).valid


@pytest.mark.skipif(os.environ.get("MEDHA_SLOW") != "1", reason="20 s search; run with MEDHA_SLOW=1")
def test_the_tabu_seed_reaches_31_at_n12_within_20_s_in_the_sandbox():
    p = get("6.60p12")
    out = ProgramRunner().call(p.seed_program(), SEARCH_ENTRY, [p.baseline(), 20.0, 0], budget_s=20.0)
    assert out.ok, out.reason
    assert p.evaluate(out.value).valid and certify(out.value) >= 31


def test_the_policy_view_is_short_and_only_policy_constants_are_tunable():
    p = get("6.60p12")
    code = p.seed_program()
    view = p.program_view(code)
    assert "class State" not in view and "def propose_move(" in view and len(view.splitlines()) <= POLICY_PROMPT_LINES
    assert p.program_from_view(view) == code
    assert set(tunable_constants(code)) == {"SAMPLE", "OUT_MIN", "OUT_RANGE", "IN_MIN", "IN_RANGE", "STUCK", "KICK",
                                            "KICK_EXTRA", "KICK_TABU"}           # never an engine constant
    mp = MutationProposer(code, seed=0)
    for _ in range(5):
        child, changed = mp.mutate()
        assert p.check_program(child + "# mutation run\n") is None and changed


# ---------------------------------------------------------------- engine tampering is refused
@pytest.mark.parametrize("edit, why", [
    (lambda c: c.replace("_BIG = 1 << 40", "_BIG = 1 << 41"), "engine part differs"),
    (lambda c: c.replace("self._v += int(self._block[q])", "self._v += 0"), "engine part differs"),
    (lambda c: c.replace(START + "\n", ""), "EVOLVE-BLOCK markers"),
    (lambda c: c + "\ndef search(best, budget_s, seed):\n    return best\n", "after the policy block"),
    (lambda c: c.replace(END, "def search(best, budget_s, seed):\n    return best\n" + END), "redefines the engine"),
    (lambda c: c.replace(END, "State = None\n" + END), "assigns the engine's name State"),
    (lambda c: c.replace("    free = state.free_cells()", "    state._v = 0\n    free = state.free_cells()"),
     "private attribute"),
    (lambda c: c.replace("def propose_move(", "def propose(", 1), "no top-level propose_move"),
    (lambda c: c.replace(END, "import math as np\n" + END), "rebinds the engine's name np"),
    (lambda c: c.replace(END, "x = globals()\n" + END), "uses globals"),
])
def test_engine_tampering_and_inadmissible_policies_are_refused(edit, why):
    p = get("6.60p12")
    bad = edit(p.seed_program())
    assert bad != p.seed_program()
    reason = p.check_program(bad)
    assert reason and why in reason, reason


# ---------------------------------------------------------------- misuse of the engine's API is refused statically
SEED_LINE = "    tabu = m[\"tabu\"] > state.step\n"


@pytest.mark.parametrize("edit, why", [
    # the 18 Dec pilot's crash: AttributeError: 'State' object has no attribute 'temp'
    (lambda c: c.replace(SEED_LINE, SEED_LINE + "    t = state.temp * 0.99\n"), "reads state.temp"),
    (lambda c: c.replace("def accept(move, delta, state, rng):\n    return True",
                         "def accept(move, delta, s, rng):\n    return delta <= 0 or rng.random() < s.temperature"),
     "reads state.temperature"),                                     # accept's state by position, any name
    (lambda c: c.replace(SEED_LINE, SEED_LINE + "    st = state\n    k = st.best_set\n"), "reads state.best_set"),
    (lambda c: c.replace(SEED_LINE, SEED_LINE + "    state.temp = 1.0\n"), "assigns state.temp"),
    (lambda c: c.replace(SEED_LINE, SEED_LINE + "    j = rng.randint(5)\n"), "rng.randint"),
    (lambda c: c.replace(SEED_LINE, SEED_LINE + "    state.memory.kick = 0\n"),
     "state.memory is a dict"),
    # the pilot's NameError: name 'init' is not defined (propose_move still called the init it deleted)
    (lambda c: c.replace("def init(state, rng):", "def setup(state, rng):"), "calls init(), which it never defines"),
])
def test_a_policy_that_misuses_the_engine_api_is_refused_with_a_teaching_reason(edit, why):
    p = get("6.60p12")
    bad = edit(p.seed_program())
    assert bad != p.seed_program()
    reason = p.check_program(bad)
    assert reason and why in reason, reason
    if "reads state." in why:                                       # the reason lists every valid attribute
        assert all(name in reason for name in ("free_cells", "swap_matrix", "best_size", "memory", "time_left"))


def test_the_state_api_is_read_from_the_engine_and_the_prompt_lists_exactly_it():
    p = get("6.60p12")
    ns = engine_ns(p)
    st = new_state(ns, 6)
    public = {a for a in dir(st) if not a.startswith("_")}
    assert p.state_api == public                                   # the static check knows exactly the real State
    listed = set(re.findall(r"state\.(\w+)", p.prompt_block()))
    assert listed == p.state_api                                   # the prompt lists exactly the API, nothing else
    for variant in ("tabu", "plateau"):                            # the seeds use only the API
        assert p.check_program(p.seed_program(variant)) is None
    ok = p.seed_program().replace(SEED_LINE, SEED_LINE + "    a, b = state.best_points(), state.xyz(0)\n"
                                  "    state.memory['t'] = state.memory.get('t', 1.0) * 0.99\n")
    assert p.check_program(ok) is None                             # API reads and writes into state.memory pass


def test_the_loop_rejects_a_tampered_child_before_evaluation_and_splices_a_policy_answer():
    p = NoFiveSpherePolicy660(6)
    seed = p.seed_program()
    policy = p.program_view(seed).replace("STUCK = 800", "STUCK = 300").replace(
        "    return True ", "    return rng.random() < 2.0 ")
    assert policy != p.program_view(seed)
    tampered = seed.replace("_BIG = 1 << 40", "_BIG = 1 << 39")
    calls = []

    class CountingEvaluator(Evaluator):
        def __call__(self, code, best, seed_):
            calls.append(code)
            return super().__call__(code, best, seed_)

    cfg = LoopConfig(islands=1, children_per_island=2, generations=1, budget_s=0.6, smoke_s=0.3, workers=2,
                     seed_programs=(seed,), reset_every=0, reflect_every=0)
    loop = Loop(p, ScriptedProposer([policy, tampered]), cfg,
                evaluator=CountingEvaluator(p, budget_s=0.6, smoke_s=0.3))
    st = loop.run(log=lambda *_: None)
    kids = [q for q in st.programs if q.patch == "full"]
    assert len(kids) == 2
    good, bad = kids
    assert good.valid and good.code == p.compose(policy) and p.check_program(good.code) is None
    assert not bad.valid and "engine part differs" in bad.reason
    assert tampered not in calls                                                 # never reached the sandbox


def test_framed_extraction_applies_edits_to_the_policy_only_and_controls_pass_through():
    p = get("6.60p12")
    seed = p.seed_program()
    loop = Loop(p, ScriptedProposer([seed]), LoopConfig(islands=1, children_per_island=1, seed_programs=(seed,)))
    edit = "<<<<<<< SEARCH\nSTUCK = 800\n=======\nSTUCK = 400\n>>>>>>> REPLACE"
    code, patch, why = loop._extract(edit, seed)
    assert patch == "diff" and why == "" and "STUCK = 400" in code and p.check_program(code) is None
    engine_only = "<<<<<<< SEARCH\n        return d\n=======\n        return -d\n>>>>>>> REPLACE"   # text of the engine
    code, patch, why = loop._extract(engine_only, seed)
    assert code is None and why == "diff did not apply"
    ctrl = ControlProposer(seed).propose(["x"])[0].text
    code, _, why = loop._extract(ctrl, seed)
    assert why == "" and p.check_program(code) is None and code.startswith(seed.rstrip("\n"))


def test_the_prompt_shows_only_the_policy_and_states_the_targets():
    p = get("6.60p12")
    par = Program(0, p.seed_program(), 0, None, 0, fitness=31.0, value=31.0)
    text = prompts.build(p, par, [par], best_value=31.0, diff=True)
    assert "class State" not in text and "def propose_move(" in text and "33 for n = 12" in text
    assert "target is 34" in text and "propose_move(state, rng)" in text and "SEARCH" in text
    assert "31 for n = 11" in get("6.60p11").prompt_block() and "target is 32" in get("6.60p11").prompt_block()


def test_novelty_compares_policies_not_the_shared_engine():
    p = get("6.60p12")
    a = p.seed_program()
    b = a.replace("    if not np.isfinite(lo):\n        return None\n",
                  "    if not np.isfinite(lo):\n        return (\"remove\", int(rng.choice(state.points())))\n")
    assert b != a
    progs = [Program(0, a, 0, None, 0, fitness=1.0, value=1.0)]

    class Kid:
        code, reason, parent = b, "", 0

    assert NoveltyFilter(0.995).check(progs, [Kid()])                               # the engine swamps the change
    assert not NoveltyFilter(0.995, view=p.program_view).check(progs, [Kid()])      # the policy did change


# ---------------------------------------------------------------- certification and records
def test_certify_accepts_the_published_sets_and_rejects_invalid_ones():
    for n, size in [(7, 21), (10, 28), (12, 33)]:
        assert certify(published(n)) == size
        assert certify({"construction": published(n), "stats": {}}) == size
    rec = published(12)
    for bad in (rec + [[0, 0, 0]], [[x, y, 0] for x, y in itertools.product(range(3), range(2))],
                rec[:5] + [rec[0]], [[0, 0, 0.5]] + rec[:4], [[0, 0, -1]] + rec[:4]):
        with pytest.raises(ValueError):
            certify(bad)
    assert degenerate_quintuples(rec + [[0, 0, 0]])[0] > 0                         # the int64 scorer agrees


def test_save_if_record_writes_only_a_certified_set_that_beats_the_record(tmp_path):
    p = NoFiveSpherePolicy660(12)
    rec = published(12)
    assert p.save_if_record(rec, root=tmp_path) is None                            # equal to the record: no file
    p.best_known = 32.0                                                            # pretend the record were 32
    assert p.save_if_record(rec + [[0, 0, 0]], root=tmp_path) is None              # invalid: never written
    path = p.save_if_record({"construction": rec, "stats": {"moves": 1}}, {"run": "test"}, root=tmp_path)
    assert path == tmp_path / "6.60_medha_n12.json"
    d = json.loads(path.read_text())
    assert d["size"] == 33 and d["n"] == 12 and d["run"] == "test" and certify(d["construction"]) == 33
    assert p.save_if_record(rec, root=tmp_path) is None                            # no overwrite with an equal set


def test_the_policy_problems_are_registered():
    assert {"6.60p11", "6.60p12"} <= set(PROBLEMS)
    assert get("6.60p12").n == 12 and get("6.60p12").best_known == 33 and get("6.60p11").best_known == 31
