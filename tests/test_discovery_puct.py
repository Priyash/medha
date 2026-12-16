"""TTT-Discover's PUCT parent selection (select.puct_*) on hand-built archives, and the loop with selection="puct"."""

import math

import pytest

from medha.discovery import select
from medha.discovery.loop import LoopConfig
from medha.discovery.state import Program, RunState

from test_discovery_graph import P62, _cfg, _small_problem_loop

BAD = -math.inf


def _state(rows, islands=1):
    """rows: (parent, fitness[, patch]) in id order; parent None is a seed."""
    st = RunState("t", 0, islands)
    for i, row in enumerate(rows):
        par, fit, patch = (row + ("full",))[:3]
        st.programs.append(Program(i, f"code{i}", 0, par, 0, fit, patch="seed" if par is None else patch))
    return st


# A(0) seed 0.0 -> B(1) 1.0, C(2) 0.9;  B -> D(3) 0.1, E(4) broken
TREE = [(None, 0.0), (0, 1.0), (0, 0.9), (1, 0.1), (1, BAD)]


def test_the_score_follows_the_formula_on_a_small_archive():
    st = _state(TREE)
    # archive A B C D (E is invalid); T = 4; n: A 4, B 2; m: A 1.0, B 0.1; scale 1.0; ranks B0 C1 D2 A3, prior (4-r)/10
    r5 = math.sqrt(5)
    want = {0: 1.0 + 0.1 * r5 / 5, 1: 0.1 + 0.4 * r5 / 3, 2: 0.9 + 0.3 * r5, 3: 0.1 + 0.2 * r5}
    got = select.puct_scores(st)
    assert got.keys() == want.keys() and all(got[i] == pytest.approx(w) for i, w in want.items())
    # the best program (B, 1.0) comes last: its children were poor and it has been visited twice
    assert [p.id for p in select.puct_parents(st, 1)] == [2]


def test_visits_backpropagate_to_every_ancestor_and_count_every_expansion():
    # chain 0 -> 1 -> 2 -> 3, a sibling 4 of 1, a broken child 5 of 3, and a migrant 6 of 2 (not an expansion)
    st = _state([(None, 0.0), (0, 1.0), (1, 2.0), (2, 3.0), (0, 0.5), (3, BAD), (2, 2.0, "migrant")])
    n, m, t = select.puct_stats(st)
    assert t == 5                                              # 1, 2, 3, 4, 5; not the seed, not the migrant
    assert (n[0], n[1], n[2], n[3], n.get(4, 0)) == (5, 3, 2, 1, 0)
    assert m == {0: 1.0, 1: 2.0, 2: 3.0}                       # 3's only child is broken: no m, so Q(3) = R(3)


def test_q_is_the_best_direct_child_not_the_mean_and_not_a_grandchild():
    st = _state([(None, 0.0), (0, 0.2), (0, 0.8), (1, 5.0)])
    _, m, _ = select.puct_stats(st)
    assert m[0] == 0.8 and m[1] == 5.0                         # max, not the mean 0.5; the paper's m(p) is one step
    sc = select.puct_scores(st)
    n0, t, scale = 3, 3, 5.0
    assert sc[0] == pytest.approx(0.8 + scale * (1 / 10) * math.sqrt(1 + t) / (1 + n0))   # seed is rank 3 of 4


def test_a_batch_takes_no_two_parents_from_one_lineage_while_it_can():
    st = _state(TREE)
    # scores: C 1.57 > A 1.04 > D 0.55 > B 0.40. C blocks its ancestor A, so D comes second, not A
    assert [p.id for p in select.puct_parents(st, 2)] == [2, 3]
    # D blocks B and A: the archive is exhausted, so the batch fills with the unpicked ones by score, then repeats
    assert [p.id for p in select.puct_parents(st, 3)] == [2, 3, 0]
    assert [p.id for p in select.puct_parents(st, 6)] == [2, 3, 0, 1, 2, 0]
    assert select.lineage(st, 1) == {0, 1, 3, 4}


def test_the_archive_cap_keeps_the_best_and_every_seed_and_skips_retired_islands():
    st = _state([(None, 0.0), (0, 3.0), (0, 2.0), (0, 1.0), (0, 5.0)])
    st.programs[4].island = -1                                 # retired by an island reset
    assert [p.id for p in select.archive(st, cap=2)] == [1, 2, 0]
    assert set(select.puct_scores(st, cap=2)) == {0, 1, 2}


def test_the_default_is_the_weighted_selector_and_bad_names_are_refused():
    assert LoopConfig().selection == "weighted"
    with pytest.raises(ValueError):
        LoopConfig(selection="ucb")


def test_the_loop_with_puct_improves_on_the_baseline_with_distinct_lineages_per_generation():
    lp = _small_problem_loop(_cfg(selection="puct"))
    st = lp.run(log=lambda *_: None)
    assert st.generation == 3 and st.best_value < 2.0                         # the constant start scores 2
    assert P62.evaluate(st.best_construction).value == pytest.approx(st.best_value)
    kids = [p for p in st.programs if p.patch == "full"]
    assert len(kids) == 3 * 2 * 2 and st.ledger.llm_calls == 12
    first = [p.parent for p in kids if p.generation == 0]
    assert len(first) == 4 and len(set(first)) == 2                           # two seeds, so the batch must repeat them
    assert all(st.by_id(p.parent).island == p.island for p in kids)           # a child joins its parent's island


def test_the_discovery_script_records_the_selection(tmp_path):
    import json
    import subprocess
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, str(root / "scripts/run/run_discovery.py"), "--problem", "6.2", "--scripted", "--generations",
           "1", "--islands", "2", "--children", "2", "--budget-s", "0.2", "--smoke-s", "0.1", "--driver", "plain",
           "--selection", "puct", "--out", str(tmp_path)]
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["selection"] == "puct" and rep["config"]["selection"] == "puct" and rep["generations"] == 1
