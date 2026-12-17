"""Session 3, test-time RL: the entropic advantage, groups in the loop, and one CPU run of the whole TTRL path."""

import math
import random

import pytest

from medha.core.rl import _kl_to_uniform, entropic_advantages, entropic_beta
from test_selfplay import _load, tiny  # noqa: F401  (the tiny Llama fixture)


def test_the_entropic_beta_puts_the_kl_to_uniform_at_ln2_and_the_advantage_is_affine_invariant():
    rng = random.Random(0)
    r = [-1.5148 + 1e-5 * rng.random() for _ in range(8)]       # 6.2 fitnesses: they differ in the sixth decimal
    b = entropic_beta(r)
    assert _kl_to_uniform(r, b) == pytest.approx(math.log(2), rel=1e-9)
    a = entropic_advantages(r)
    assert a == pytest.approx(entropic_advantages([1e4 * x + 7 for x in r]), rel=1e-6, abs=1e-6)
    assert max(a) == a[r.index(max(r))] and min(a) > -1


def test_invalid_children_get_minus_one_a_lone_survivor_is_capped_and_flat_groups_carry_no_signal():
    inf = -math.inf
    assert entropic_advantages([1.0, inf, inf, inf]) == [3.0, -1.0, -1.0, -1.0]         # capped at N - 1, not 1/eps
    two = entropic_advantages([0.5, 0.5, inf, inf])                                  # KL is already ln 2 at beta = 0
    assert two[2:] == [-1.0, -1.0] and two[0] == two[1] == pytest.approx(2.0)
    assert entropic_advantages([1.0, 1.0, 1.0]) is None and entropic_advantages([inf, inf]) is None
    assert entropic_advantages([2.0]) is None


def test_the_trainer_takes_the_entropic_advantage_and_refuses_an_unknown_one(tiny):  # noqa: F811
    from medha.core.rl import GRPOTrainer

    model, tok = _load(tiny)
    with pytest.raises(ValueError):
        GRPOTrainer(model, tok, advantage="ppo", checkpointing=False)
    tr = GRPOTrainer(model, tok, lr=5e-3, beta=0.1, checkpointing=False, advantage="entropic", betas=(0.9, 0.95))
    rep = tr.step([("p\n>>", ["a", "b", "c", "d"], [1.0, 0.5, -math.inf, 0.2]), ("q\n>>", ["x", "y"], [1.0, 1.0])])
    assert rep.groups == 1 and rep.skipped == 1 and not rep.nonfinite and rep.tokens > 0
    assert rep.reward_mean == pytest.approx((1.0 + 0.5 + 0.2 + 2.0) / 5)                # invalid rewards are not averaged


PROGRAM = '''
import numpy as np, time

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    r = lambda x: 2 * len(x) * np.convolve(x, x).max() / x.sum() ** 2
    cur, t0 = r(a), time.time()
    while time.time() - t0 < budget_s:
        b = np.clip(a + STEP * rng.standard_normal(len(a)), 0, None)
        if b.sum() > 0 and r(b) < cur:
            a, cur = b, r(b)
    return a.tolist()
'''


class FakeServer:
    def __init__(self):
        self.loaded = []

    def load_adapter(self, path):
        self.loaded.append(path)
        return f"policy-{len(self.loaded)}"


class FakeBackend:
    """Stands in for ServerBackend: the chat template is a suffix, the answers cycle through four programs (one broken)."""

    def __init__(self):
        self.server, self.calls, self.prompts = FakeServer(), 0, []

    def _text(self, prompt):
        return prompt[-200:] + "\n>>"

    def generate_batch(self, prompts, n, max_tokens, temperature):
        from medha.core.backends import Completion

        self.prompts.append(list(prompts))
        out = []
        for _ in prompts:
            step = ("0.2", "0.05", "0.01", None)[self.calls % 4]
            self.calls += 1
            text = "no program here" if step is None else f"```python\n{PROGRAM.replace('STEP', step)}# {self.calls}\n```"
            out.append([Completion(text, 10, 20)])
        return out


def test_a_ttrl_run_groups_children_trains_after_each_generation_and_serves_the_new_adapter(tiny, tmp_path):  # noqa: F811
    from medha.core.rl import GRPOTrainer
    from medha.discovery.loop import Loop, LoopConfig
    from medha.discovery.problems import get
    from medha.discovery.ttrl import TestTimeRL

    model, tok = _load(tiny)
    tr = GRPOTrainer(model, tok, lr=1e-3, beta=0.1, checkpointing=False, advantage="entropic", micro=2)
    be = FakeBackend()
    prop = TestTimeRL(be, tr, tmp_path / "live", log=lambda *a: None)
    cfg = LoopConfig(islands=2, children_per_island=4, generations=2, budget_s=0.3, smoke_s=0.2, workers=4,
                     selection="puct", group_size=4, seed=3)
    st = Loop(get("6.2"), prop, cfg).run(log=lambda *a: None)
    for batch in be.prompts:                                     # two groups of four: one prompt each
        assert len(batch) == 8 and len(set(batch[:4])) == 1 and len(set(batch[4:])) == 1
    kids = [p for p in st.programs if p.patch not in ("seed", "migrant")]
    assert {p.parent for p in kids[:4]} == {kids[0].parent} and kids[0].parent != kids[4].parent
    assert [h["train"]["step"] for h in st.history] == [1, 2] and all(h["train"]["groups"] == 2 for h in st.history)
    assert be.server.loaded == [str(tmp_path / "live" / "adapter-1"), str(tmp_path / "live" / "adapter-0")]
    assert (tmp_path / "live" / "adapter-0" / "adapter_config.json").exists()

    frozen = TestTimeRL(FakeBackend(), tr, tmp_path / "f", train=False, log=lambda *a: None)
    st = Loop(get("6.2"), frozen, cfg).run(log=lambda *a: None)
    assert tr.steps == 2 and all("train" not in h for h in st.history) and not frozen.backend.server.loaded


def test_group_size_must_divide_the_children_of_a_generation():
    from medha.discovery.loop import LoopConfig

    with pytest.raises(ValueError):
        LoopConfig(islands=2, children_per_island=3, group_size=4)


def test_the_session3_rungs_pass_the_ttrl_flags_write_apart_and_need_room_for_training_beside_the_server():
    from medha.compute import Estimator, flavor, rung

    tr, fr = rung("ttrl-6.2-qwen3-8b-train-s1").steps[0], rung("ttrl-6.2-qwen3-8b-frozen-s1").steps[0]
    a, b = tr.argv(), fr.argv()
    assert "--ttrl" in a and "--no-train" not in a and "--ttrl" in b and "--no-train" in b
    assert a[a.index("--group-size") + 1] == "8" and tr.out != fr.out
    est = Estimator()
    assert est.fits(rung("ttrl-canary"), flavor("a100-large"))[0]
    assert not est.fits(rung("ttrl-canary"), flavor("colab-l4"))[0]      # 24 GB: no room for a server beside training
