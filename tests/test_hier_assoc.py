"""symbolic.mine_token_chunks(assoc=...): pairs that stick together are kept, pairs that merely stand next to each other are not."""

from medha.compounding.symbolic import mine_token_chunks

BODIES = {"A": ("a1", "a2"), "B": ("b1", "b2"), "X": ("x1", "x2"), "Y": ("y1", "y2")}


def _programs():
    progs = [["A", "B", f"p{i}"] for i in range(5)]                 # A is always followed by B: a + b
    progs += [["X", f"q{i % 3}", "Y"] for i in range(15)]           # X and Y are both common ...
    progs += [["X", "Y", f"r{i}"] for i in range(5)]                # ... and stand next to each other 5 times by chance
    return progs


def test_without_the_filter_both_pairs_are_proposed():
    out = mine_token_chunks(_programs(), BODIES, k=8)
    assert ("a1", "a2", "b1", "b2") in out and ("x1", "x2", "y1", "y2") in out


def test_the_filter_keeps_the_pair_that_sticks_and_drops_the_chance_one():
    out = mine_token_chunks(_programs(), BODIES, k=8, assoc=2.0)
    assert ("a1", "a2", "b1", "b2") in out
    assert ("x1", "x2", "y1", "y2") not in out


def test_the_filter_is_off_by_default_and_a_weak_threshold_changes_nothing():
    base = mine_token_chunks(_programs(), BODIES, k=8)
    assert mine_token_chunks(_programs(), BODIES, k=8, assoc=0.0) == base
    assert mine_token_chunks(_programs(), BODIES, k=8, assoc=0.5) == base


def test_the_config_arm_exists_and_turns_it_on():
    from medha.compounding.leads import lead_config
    assert lead_config("cond-topk-prefix-hier-assoc", 10).hier_assoc == 2.0
    assert lead_config("cond-topk-prefix-hier", 10).hier_assoc == 0.0
