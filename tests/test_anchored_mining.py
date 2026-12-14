"""symbolic.mine_anchored: chunks that start where a program starts (or a known macro ends) and stop where the continuations
scatter. A task is a concatenation of routines from its start, cut at its depth."""
import dataclasses
import random

from medha.compounding.leads import ARMS, lead_config
from medha.compounding.loop import Config
from medha.compounding.symbolic import mine_anchored, mine_chunks

R1 = ("sort", "square", "cumsum", "keep_gt(0)")
R2 = ("add(1)", "mul(2)", "dedupe")
R3 = ("reverse", "take(3)", "add(2)", "square", "sort")
PRIMS = ["drop(1)", "keep_odd", "keep_even", "mul(3)", "add(5)"]


def _corpus(routines, weights, n=80, seed=0, p_prim=0.2):
    rng, out = random.Random(seed), []
    for _ in range(n):
        p, cut = [], rng.randint(3, 14)
        while len(p) < cut:
            p += [rng.choice(PRIMS)] if rng.random() < p_prim else list(rng.choices(routines, weights)[0])
        out.append(tuple(p[:cut]))
    return out


def test_it_proposes_the_routines_themselves():
    progs = _corpus([R1, R2, R3], [0.5, 0.3, 0.2])
    out = mine_anchored(progs, k=8)
    assert {R1, R2, R3} <= set(out)
    # everything else it proposes is a run of whole routines, cut at the end (a composition, not a piece of one)
    for c in out:
        rest = c
        while rest:
            hit = next((r for r in (R1, R2, R3) if rest[:len(r)] == r), None)
            if hit is None:
                assert any(r[:len(rest)] == rest for r in (R1, R2, R3)) or all(x in PRIMS for x in rest), c
                break
            rest = rest[len(hit):]


def test_a_task_cut_short_is_not_a_boundary_the_chain_runs_to_the_deepest_point_the_data_reaches():
    long = ("sort", "square", "cumsum", "keep_gt(0)", "reverse", "take(3)", "add(2)", "dedupe")
    progs = [long[:j] for j in (4, 4, 5, 5, 6, 6, 7, 7)]
    assert mine_anchored(progs, k=4, min_count=3) == [long[:6]]       # 4 programs reach 6 steps, 2 reach 7


def test_continuations_that_scatter_mark_the_end_of_a_routine():
    progs = [R1 + R2, R1 + R3, R1 + R2, R1 + R3, R1 + ("drop(1)",), R1 + R2, R1 + R3, R1 + R2]
    out = mine_anchored(progs, k=8, min_count=3)
    assert R1 in out and (R1 + R2) in out and (R1 + R3) in out


def test_known_macros_are_peeled_so_the_routine_that_follows_is_anchored_too():
    rng = random.Random(1)
    progs = [R1 + (R2 if rng.random() < 0.5 else R3) for _ in range(30)]
    out = mine_anchored(progs, k=8, min_count=3, known=[R1])
    assert R1 not in out and R2 in out and R3 in out
    without = mine_anchored(progs, k=8, min_count=3)
    assert (R1 + R2) in without and (R1 + R3) in without             # unpeeled, the same data read as long chunks


def test_what_the_flat_miner_calls_best_is_not_what_this_one_proposes():
    progs = _corpus([R1, R2, R3], [0.5, 0.3, 0.2], n=120, seed=3)
    flat, anchored = mine_chunks(progs, k=6), mine_anchored(progs, k=6)
    assert any(c not in (R1, R2, R3) and len(c) < 4 for c in flat)       # interior pieces and prefixes
    assert all(c[0] == R1[0] or c[0] == R2[0] or c[0] == R3[0] for c in anchored)   # each starts where a routine starts


def test_it_is_off_unless_asked_and_the_arms_differ_from_cond_topk_only_there():
    assert Config().anchored_mining is False and Config().mine_min_count == 3
    base = lead_config("cond-topk", 40)
    diff = lambda arm: {f.name for f in dataclasses.fields(base)   # noqa: E731
                        if getattr(lead_config(arm, 40), f.name) != getattr(base, f.name)}
    assert diff("cond-topk-anchored") == {"anchored_mining"}
    assert diff("cond-topk-prefix-anchored") == {"anchored_mining", "search_prefix"}
    assert "anchored_mining" not in ARMS["cond-topk"] and "anchored_mining" not in ARMS["reference"]
