"""The signal census (scripts/eval/census.py): how many training groups a base gives any gradient, measured before an 8.5-hour arm is launched."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("census", ROOT / "scripts/eval/census.py")
census = importlib.util.module_from_spec(spec)
spec.loader.exec_module(census)


def test_a_group_with_equal_rewards_is_flat_and_the_share_counts_groups_of_eight():
    assert census.flat([0.0] * 8) and census.flat([1.0] * 8) and not census.flat([0.0] * 7 + [0.25])
    assert census.informative_share([[0.0] * 8 + [0.0] * 7 + [1.0]]) == 0.5       # one task, 16 answers: two groups
    assert census.informative_share([[0.0] * 7]) == 0.0 and census.informative_share([]) == 0.0   # no full group: nothing to count


def test_the_depth_rule_is_exactly_the_one_the_training_loop_uses():
    from medha.compounding.selfplay import SelfPlay, arm_config

    for rates in ({}, {1: .9, 2: .7, 3: .4, 4: .2, 5: .05}, {1: .95, 2: .9}, {d: 0.0 for d in range(1, 6)}, {1: .3}, {3: .1, 4: .5}):
        sp = SelfPlay.__new__(SelfPlay)
        sp.rates, sp.cfg = {d: [p] for d, p in rates.items()}, arm_config("grpo-anchored")
        assert census.loop_depths(rates) == sp._depths(), rates


def test_the_verdict_lines_and_the_world_verdict():
    assert [census.verdict(x) for x in (0.0, 0.29, 0.30, 0.49, 0.50, 1.0)] == ["STARVED", "STARVED", "MARGINAL", "MARGINAL", "OK", "OK"]
    dead = {d: [[0.0] * 16 for _ in range(4)] for d in range(1, 11)}                # nothing ever passes: every group flat
    v = census.world_verdict(census.world_table(dead))
    assert v["verdict"] == "STARVED" and v["i_loop"] == 0.0 and v["i_best"] == 0.0
    mixed = [[1.0] * 5 + [0.0] * 11 for _ in range(4)]                               # depth 3: one informative group of two
    rewards = {1: [[1.0] * 16] * 4, 2: [[1.0] * 16] * 4, 3: mixed, **{d: [[0.0] * 16] * 4 for d in range(4, 11)}}
    v = census.world_verdict(census.world_table(rewards))
    assert v["loop_depths"] == [2, 3] and v["i_loop"] == 0.25 and v["verdict"] == "STARVED" and v["i_best"] == 0.5


def test_list_functions_summary_splits_dev_and_test_and_counts_the_learnable_share():
    assert census.split_of("c001") == "dev" and census.split_of("c002") == "test" and census.split_of("c249") == "dev"
    rewards = {"c001": [0.0] * 16, "c002": [1.0] * 16, "c003": [1.0] * 4 + [0.0] * 12, "c004": [1.0] * 8 + [0.0] * 8}
    parsed = {u: 1.0 for u in rewards}
    dev, test = census.listfn_summary(rewards, parsed, "dev"), census.listfn_summary(rewards, parsed, "test")
    assert dev["functions"] == 2 and dev["hopeless"] == 0.5 and dev["learnable"] == 0.5 and dev["informative"] == 0.25
    assert test["functions"] == 2 and test["saturated"] == 0.5 and test["learnable"] == 0.5     # c004: p = 0.5 is in the band
    assert census.listfn_summary(rewards, parsed)["functions"] == 4


def test_the_census_rungs_fit_a_free_kaggle_session_and_use_the_study_settings():
    spec = importlib.util.spec_from_file_location("gpu_run", ROOT / "scripts/infra/gpu_run.py")
    gpu_run = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_run)
    from medha.compute import rung
    from medha.compute.runners.launch import LaunchPlan, _hours

    for name, models in (("census-4b", 1), ("census", 4)):
        r = rung(name)
        fits, hours, _ = _hours(gpu_run.estimator(), LaunchPlan(r, "x", "src"), "kaggle-t4")
        assert fits and hours < 11.5 and len(r.steps) == models, (name, hours)
    a = rung("census-4b").steps[0].argv()
    assert a[a.index("--k") + 1] == "16" and a[a.index("--external") + 1] == "data/list_functions" and a[1] == "scripts/eval/census.py"
