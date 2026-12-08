"""Learning from failures: hindsight relabels of failed searches train a task-conditioned search policy.

CPU replay (null LLM, honest depth, symbolic library on, 5 seeds x 20 cycles): final reach 6.6 vs 6.2 and peak
7.8 vs 7.6 without it, sealed score 0.81 vs 0.82: within seed noise. It rescued one stalled seed (reach 5 -> 9,
still rising), so it ships as an option (Config.conditioned_policy, run_cac.py --conditioned), off by default.
"""

import random

from medha.compounding import CACRun
from medha.compounding.backends import Completion, LLMBackend
from medha.compounding.conditioned import ConditionedPolicy, ConditionedSearch, dreams, features, trajectories
from medha.compounding.depth import run_fast
from medha.compounding.dsl import Task
from medha.compounding.policy_search import BigramPolicy, GuidedSearch
from medha.compounding.presets import configure
from medha.compounding.search_channel import SearchChannel
from medha.compounding.symbolic import parse_step

FEATS = {n: i for i, n in enumerate(["y==x", "len=", "len<", "empty", "y sorted", "x sorted", "y==rev(x)",
                                     "y==sorted(x)"])}


def test_features_read_the_relation_between_state_and_goal():
    x, y = ((3, 1, 2), (5, 4)), ((1, 2, 3), (4, 5))
    fs = features(x, y)
    assert FEATS["y==sorted(x)"] in fs and FEATS["len="] in fs and FEATS["y==x"] not in fs
    assert fs[-1] == max(fs)                                     # the bias is always on


def test_trajectories_relabel_a_program_as_the_solution_of_its_own_task():
    ch = SearchChannel()
    fns = {s.name: s.fn for s in ch.symbols()}
    data = trajectories(("sort", "mul(2)"), [[3, 1, 2], [5, 4]], fns)
    assert [n for _, n in data] == ["sort", "mul(2)"]
    assert trajectories(("sort",), [[1, 2, 3]], fns) == []      # a no-op teaches nothing


def test_the_policy_learns_which_step_a_relation_calls_for():
    ch = SearchChannel()
    rng = random.Random(0)
    data = dreams(600, ch.symbols(), BigramPolicy(), rng, max_len=1)
    pol = ConditionedPolicy([s.name for s in ch.symbols()])
    pol.train(data, seed=1)
    fs = features(((3, 1, 2), (9, 0, 4)), ((1, 2, 3), (0, 4, 9)))
    adj = pol.adjustment(fs, ["sort", "reverse", "mul(3)"])
    assert adj["sort"] < 0 < adj["mul(3)"]                       # cheaper for the step the task calls for


def _task(names, inputs):
    steps = [parse_step(n) for n in names]
    pairs = [(xs, run_fast(steps, xs)) for xs in inputs]
    return Task("t", tuple(steps), pairs[:4], pairs[4:])


def test_conditioned_search_needs_fewer_evaluations_after_training():
    ch = SearchChannel()
    rng = random.Random(3)
    pol = ConditionedPolicy([s.name for s in ch.symbols()])
    pol.train(dreams(1500, ch.symbols(), BigramPolicy(), rng, max_len=2), seed=2)
    inputs = [[rng.randint(0, 9) for _ in range(6)] for _ in range(6)]
    plain = cond = 0
    for names in (("mul(3)", "sort"), ("dedupe", "add(4)"), ("keep_odd", "square"), ("reverse", "take(3)")):
        t = _task(names, inputs)
        g = GuidedSearch(4, 5000, BigramPolicy())
        c = ConditionedSearch(4, 5000, BigramPolicy(), pol)
        assert g.solve(t.examples, ch.symbols()) is not None and c.solve(t.examples, ch.symbols()) is not None
        plain, cond = plain + g.evals, cond + c.evals
    assert cond < plain


def test_hindsight_comes_only_from_failed_training_searches():
    ch = SearchChannel(depth=2, budget=100, conditioned=True)
    hard = _task(("cumsum", "square", "cumsum", "mul(3)", "reverse"), [[1, 2, 3, 4, 5]] * 2 + [[5, 3, 1, 0, 2]] * 4)
    assert ch.solve(hard, learn=False) is None and ch.hindsight == []     # sealed / probe: evaluation only
    assert ch.solve(hard, learn=True) is None and ch.hindsight            # training: kept for the policy
    ch.refit()
    assert ch.cond.trained


class NullBackend(LLMBackend):
    name = "null"

    def generate(self, prompt, n, max_tokens, temperature):
        return [Completion("", len(prompt) // 4, 50) for _ in range(n)]


def test_the_loop_runs_with_the_conditioned_policy(tmp_path):
    cfg = configure("kaggle", all_leads=True, open_ended=True, conditioned=True)
    assert cfg.conditioned_policy
    cfg.cycles, cfg.train_per_cycle, cfg.sealed_per_cycle, cfg.frontier_probe, cfg.depth_cap = 4, 12, 6, 3, 4
    run = CACRun(cfg, "cac", 0, tmp_path, backend=NullBackend())
    run.run(log=lambda *_: None)
    assert run.channel.cond is not None and run.channel.cond.trained and run.channel.hindsight
