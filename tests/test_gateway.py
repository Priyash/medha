"""The model gateway: registry, routing before each call, failover, budgets, and the loop learning which model pays."""

import pytest

from medha.discovery.loop import Loop, LoopConfig
from medha.discovery.problems import get
from medha.gateway.client import FAILED, Proposal
from medha.gateway.gateway import Gateway
from medha.gateway.registry import Endpoint, Registry
from medha.gateway.router import Arm, BanditPolicy, FixedPolicy, RulesPolicy, arms_of

REG = Registry([Endpoint("fast", "Qwen/Qwen3-4B", "http://n1/v1", "fast", 1.0, (0.5, 1.0)),
                Endpoint("fast", "Qwen/Qwen3-4B", "http://n2/v1", "fast", 1.0, (0.5, 1.0)),
                Endpoint("heavy", "Qwen/Qwen3-14B", "http://n3/v1", "heavy", 3.5, (0.8,))])


class FakeClient:
    """Answers with the endpoint and temperature it was asked as; a URL in `down` fails every call."""
    down: set = set()
    calls: list = []

    def __init__(self, ep, t):
        self.ep, self.t = ep, t

    def propose(self, prompts):
        FakeClient.calls.append((self.ep.base_url, len(prompts)))
        if self.ep.base_url in FakeClient.down:
            return [Proposal(f"{FAILED}: down)", self.ep.model) for _ in prompts]
        return [Proposal(f"{self.ep.base_url} t={self.t}: {p}", self.ep.model, 10, 0.1) for p in prompts]


def factory(ep, t):
    return FakeClient(ep, t), "fake"


@pytest.fixture(autouse=True)
def _reset():
    FakeClient.down, FakeClient.calls = set(), []


def test_the_registry_loads_from_data_and_refuses_bad_entries(tmp_path):
    import json

    f = tmp_path / "models.json"
    f.write_text(json.dumps({"endpoints": [{"alias": "fast", "model": "m", "base_url": "u", "tier": "fast",
                                            "temperatures": [0.2, 0.9]}]}))
    reg = Registry.load(f)
    assert reg.aliases() == ["fast"] and reg.by_alias("fast")[0].temperatures == (0.2, 0.9)
    assert [a.label for a in arms_of(REG)] == ["fast@t0.5", "fast@t1", "heavy@t0.8"]
    with pytest.raises(ValueError):
        Endpoint("x", "m", "u", tier="medium")
    with pytest.raises(KeyError):
        REG.by_alias("nope")


def test_rules_send_planning_to_the_heavy_tier_and_mix_one_heavy_proposal_in_four():
    pol = RulesPolicy(REG, heavy_every=4)
    assert {a.alias for a in pol.choose("reflect", 3)} == {"heavy"}
    picks = [a.alias for a in pol.choose("propose", 8)]
    assert picks.count("heavy") == 2 and picks.count("fast") == 6


def test_the_bandit_learns_the_arm_that_improves_most_per_unit_of_cost():
    """Simulated: the heavy model improves twice as often as fast@t1 but costs 3.5x, so fast@t1 is the better buy;
    fast@t0.5 never improves."""
    import random

    rng = random.Random(0)
    rate = {"fast@t0.5": 0.0, "fast@t1": 0.2, "heavy@t0.8": 0.4}
    pol = BanditPolicy(REG, c=0.5, seed=1)
    for _ in range(300):
        for arm in pol.choose("propose", 4):
            pol.feedback(arm.label, 1.0 if rng.random() < rate[arm.label] else 0.0)
    t = pol.table()
    assert t["fast@t1"]["calls"] > 0.8 * 1200 and t["fast@t1"]["calls"] > 10 * t["fast@t0.5"]["calls"]
    # the exploration bonus is divided by cost too, so an expensive arm is explored little (3 calls here): the price of
    # cost-awareness, and the reason the bake-off compares models at equal GPU time instead of trusting the bandit


def test_the_gateway_routes_each_prompt_and_labels_the_answer_with_its_arm():
    gw = Gateway(REG, RulesPolicy(REG, heavy_every=2), client_factory=factory)
    out = gw.propose(["a", "b", "c", "d"])
    assert [o.model for o in out].count("heavy@t0.8") == 2 and all(not o.text.startswith(FAILED) for o in out)
    led = gw.ledger()["propose"]
    assert led["calls"] == 4 and led["cost"] == 2 * 10 * 1.0 + 2 * 10 * 3.5 and gw.kind == "fake"


def test_a_dead_node_fails_over_to_the_same_model_elsewhere_then_is_skipped_while_cooling_down():
    FakeClient.down = {"http://n1/v1"}
    clock = [0.0]
    gw = Gateway(REG, FixedPolicy(Arm("fast", 0.5)), client_factory=factory, cooldown_s=60, clock=lambda: clock[0])
    out = gw.propose(["x", "y"])
    assert all(o.text.startswith("http://n2/v1") and o.model == "fast@t0.5" for o in out)
    assert FakeClient.calls[:3] == [("http://n1/v1", 2), ("http://n1/v1", 2), ("http://n2/v1", 2)]   # retry, then n2
    FakeClient.calls = []
    gw.propose(["z"])
    assert FakeClient.calls == [("http://n2/v1", 1)]                                   # n1 is cooling down
    clock[0] = 61
    FakeClient.calls = []
    gw.propose(["w"])
    assert FakeClient.calls[0][0] == "http://n1/v1"                                     # tried again after the cooldown


def test_when_a_whole_alias_is_down_the_other_tier_answers_and_when_everything_is_down_the_prompt_is_parked():
    FakeClient.down = {"http://n1/v1", "http://n2/v1"}
    gw = Gateway(REG, FixedPolicy(Arm("fast", 1.0)), client_factory=factory)
    (a,) = gw.propose(["x"])
    assert a.text.startswith("http://n3/v1") and a.model == "heavy@t1"
    FakeClient.down = {"http://n1/v1", "http://n2/v1", "http://n3/v1"}
    (b,) = Gateway(REG, FixedPolicy(Arm("fast", 1.0)), client_factory=factory).propose(["x"])
    assert b.text.startswith(FAILED)


def test_a_role_over_its_budget_gets_parked_answers_not_more_calls():
    gw = Gateway(REG, FixedPolicy(Arm("fast", 0.5)), client_factory=factory, budgets={"propose": 3})
    out = gw.propose(["a", "b", "c", "d", "e"])
    assert sum(not o.text.startswith(FAILED) for o in out) == 3 and out[-1].model == "budget"
    assert all(o.text.startswith(FAILED) for o in gw.propose(["f"]))


def test_the_discovery_loop_runs_on_the_gateway_and_teaches_its_bandit():
    """The loop through a gateway whose 'models' are scripted programs: the heavy arm writes a real search, the fast arms
    write a program that returns nothing. The bandit must learn to prefer the heavy arm despite its cost."""
    # the "heavy model" answers with a fixed good construction (the pi/2 function at 100 midpoints: 1.606, against
    # the constant start's 2.0); the "fast models" answer with a program that returns nothing
    good = ("import numpy as np\n\ndef search(best, budget_s, seed):\n    x = -0.25 + (np.arange(100) + 0.5) / 200\n"
            "    return ((2 * x + 0.5) ** -0.5).tolist()\n")

    class Scripted:
        def __init__(self, ep, t):
            self.ep, self.n = ep, 0

        def propose(self, prompts):
            out = []
            for _ in prompts:
                self.n += 1
                code = good + f"# {self.n}\n" if self.ep.alias == "heavy" else \
                    f"def search(best, budget_s, seed):\n    return None  # {self.n} {self.ep.base_url}\n"
                out.append(Proposal(f"```python\n{code}```", self.ep.model, 50, 0.01))
            return out

    pol = BanditPolicy(REG, c=0.3, seed=0)
    gw = Gateway(REG, pol, client_factory=lambda ep, t: (Scripted(ep, t), "scripted"))
    cfg = LoopConfig(islands=2, children_per_island=3, generations=4, budget_s=0.2, smoke_s=0.1, workers=4, seed=3)
    st = Loop(get("6.2"), gw, cfg).run(log=lambda *_: None)
    t = pol.table()
    assert st.best_value == pytest.approx(1.6060, abs=1e-3) and t["heavy@t0.8"]["mean"] > 0
    assert t["fast@t1"]["mean"] == 0 == t["fast@t0.5"]["mean"]
    kids = [p for p in st.programs if p.patch == "full"]
    assert {p.model for p in kids} <= {"fast@t0.5", "fast@t1", "heavy@t0.8"}
    assert t["heavy@t0.8"]["calls"] >= 3                                       # chosen again after it paid off


def test_the_run_script_builds_its_gateway_from_the_served_models():
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("run_discovery", root / "scripts/run/run_discovery.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)
    models = rd.parse_models(["Qwen/Qwen3-4B", "Qwen/Qwen3-14B"])
    assert models == [("Qwen/Qwen3-4B", "fast"), ("Qwen/Qwen3-14B", "heavy")]
    a = SimpleNamespace(temperatures="0.5,1.0", max_tokens=1024, router="bandit", seed=0)
    gw, pol = rd.make_gateway(a, models, ["http://127.0.0.1:8011/v1", "http://127.0.0.1:8012/v1"])
    fast, heavy = gw.reg.endpoints
    assert (fast.alias, heavy.alias) == ("fast", "heavy") and fast.cost == 1.0 and heavy.cost > 2.5   # 14B vs 4B compute
    assert [x.label for x in pol.arms] == ["fast@t0.5", "fast@t1", "heavy@t0.5", "heavy@t1"]
    gw1, pol1 = rd.make_gateway(SimpleNamespace(temperatures="0.8", max_tokens=1024, router="fixed", seed=0),
                                models[:1], ["u"])
    assert pol1.choose("propose", 2)[0].label == "fast@t0.8"
