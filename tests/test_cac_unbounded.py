"""The unboundedness test in the real CAC loop: the meter, reach, the frontier probe, the open-ended mode."""

import dataclasses
import json

from medha.compounding import PRESETS, CACRun
from medha.compounding.loop import frontier_trend
from medha.compounding.presets import configure


def _small(**kw):
    return dataclasses.replace(PRESETS["smoke"], **{"cycles": 4, **kw})


def test_reach_counts_depths_mastered_without_gaps(tmp_path):
    run = CACRun(_small(), "cac", 0, tmp_path)
    run.rates = {1: [1] * 10, 2: [1] * 9 + [0], 3: [1, 0] * 5, 4: [1] * 10}
    assert run.reach() == 2                      # depth 3 is not mastered, so depth 4 does not count
    run.rates[3] = [1] * 4                       # mastered, but on too few attempts
    assert run.reach() == 2
    run.rates[3] = [1] * 6
    assert run.reach() == 4


def test_depth_ceiling_is_a_setting_stage1_keeps_8(tmp_path):
    assert PRESETS["smoke"].max_depth == 8
    run = CACRun(_small(), "cac", 0, tmp_path)
    run.rates = {d: [1] * 20 for d in range(1, 9)}
    assert max(run.frontier_depths()) == 8       # Stage 1 behaviour unchanged
    run = CACRun(_small(max_depth=32), "cac", 0, tmp_path)
    run.rates = {d: [1] * 20 for d in range(1, 9)}
    assert 9 in run.frontier_depths()            # open-ended: the curriculum moves past 8


def test_open_ended_configuration():
    cfg = configure("kaggle", all_leads=True, open_ended=True)
    assert cfg.grammar == "growing" and cfg.max_depth >= 32 and cfg.frontier_probe > 0
    assert cfg.search_channel and cfg.amp_margin == 4
    base = configure("kaggle", all_leads=True)
    assert base.grammar == "latent" and base.max_depth == 8 and base.frontier_probe == 0


def test_every_cycle_feeds_the_meter_and_the_run_reports_it(tmp_path):
    cfg = configure("smoke", cycles=6, open_ended=True)
    out = CACRun(cfg, "cac", 0, tmp_path).run(log=lambda *_: None)
    assert len(out["cycles"]) == 6
    for c in out["cycles"]:
        assert c["verified_bits"] >= 0 and isinstance(c["reach"], int) and c["probe"]
        assert sum(n for _, n in c["probe"].values()) == cfg.frontier_probe
    u = out["unboundedness"]
    assert u["cycles"] == 6 and {"C1_information", "C3_capacity", "C4_returns", "unbounded_so_far"} <= set(u)
    assert out["frontier"]["reach"] == [c["reach"] for c in out["cycles"]]
    saved = json.loads((tmp_path / "cac__s0.json").read_text())
    assert saved["unboundedness"]["cycles"] == 6


def test_evaluation_tasks_never_train_the_search_policy(tmp_path):
    cfg = dataclasses.replace(configure("smoke", cycles=2, all_leads=True, open_ended=True),
                              search_depth=3, search_budget=300)
    run = CACRun(cfg, "cac", 0, tmp_path)
    learned = []
    real = run.channel.record
    run.channel.record = lambda prog: (learned.append(prog), real(prog))
    train_hits = []
    orig = run._search

    def spy(task, learn=True):
        hit = orig(task, learn)
        if hit is not None and learn:
            train_hits.append(task)
        return hit

    run._search = spy
    run.run(log=lambda *_: None)
    assert run._search_hits > 0
    assert len(learned) == len(train_hits)       # only training hits are recorded, never sealed or probe hits


def test_probe_has_its_own_stream_so_stage1_sealed_tasks_do_not_change(tmp_path):
    a = CACRun(_small(), "cac", 0, tmp_path / "a")
    b = CACRun(_small(frontier_probe=6), "cac", 0, tmp_path / "b")
    b.probe.batch([3, 4, 5])                      # drawing probe tasks ...
    ta, tb = a.sealed.batch([2, 3, 4]), b.sealed.batch([2, 3, 4])
    assert [t.examples for t in ta] == [t.examples for t in tb]   # ... leaves the sealed stream untouched


def test_frontier_trend_reads_rising_flat_and_ceiling():
    rising = frontier_trend(list(range(1, 13)), ceiling=32)
    assert rising["still_rising"] and rising["late_slope"] > 0 and not rising["at_ceiling"]
    flat = frontier_trend([1, 2, 3, 4, 5, 6, 6, 6, 6, 6, 6, 6], ceiling=32)
    assert not flat["still_rising"]
    capped = frontier_trend([2, 4, 6, 8, 8, 8, 8, 8], ceiling=8)
    assert capped["at_ceiling"] and not capped["still_rising"]
    assert frontier_trend([1, 2], ceiling=8)["late_slope"] is None


def test_mined_composites_carry_the_sibling_helpers_they_call():
    """Qwen3-4B, 8 Dec: the miner proposed square_cumulative_sum_list on top of its own cumulative_sum_list and
    square_list. Decided one by one, the composite was rejected as "call to unknown function" and only the
    aliases were left. Bundled, it is self-contained and computes square(cumsum(xs))."""
    from medha.compounding.abstraction import AdmissionTest
    from medha.compounding.library import bundle_dependencies, parse_functions
    from medha.compounding.sandbox import Executor

    text = '''```python
def cumulative_sum_list(xs):
    out, s = [], 0
    for x in xs:
        s += x
        out.append(s)
    return out

def square_list(xs):
    return [x * x for x in xs]

def square_cumulative_sum_list(xs):
    return square_list(cumulative_sum_list(xs))

def solve(xs):
    return square_cumulative_sum_list(xs)
```'''
    funcs = dict(bundle_dependencies(parse_functions(text)))
    assert funcs["square_list"].count("def ") == 1                       # no dependencies: unchanged
    composite = funcs["square_cumulative_sum_list"]
    assert composite.count("def ") == 3                                   # itself plus both siblings, nested
    admission = AdmissionTest(solver=None, executor=Executor())
    assert admission.safe("square_cumulative_sum_list", composite) == ""
    out = Executor().run(composite + "\ndef solve(xs):\n    return square_cumulative_sum_list(xs)\n", [[1, 2, 3]])
    assert out == [[1, 9, 36]]


def test_the_miner_never_proposes_solve():
    from medha.compounding.abstraction import Miner

    class Echo:
        def generate(self, prompt, n, max_tokens, temperature):
            from types import SimpleNamespace
            return [SimpleNamespace(text="def solve(xs):\n    return h(xs)\n\ndef h(xs):\n    return xs[::-1]\n",
                                    prompt_tokens=1, output_tokens=1)]

    names = [n for n, _ in Miner(Echo(), k=8).propose(["x"])]
    assert names == ["h"]
