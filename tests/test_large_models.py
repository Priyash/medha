"""Large open models (18 Dec 2026): tensor parallel 4 / 8, FP8 and MXFP4 checkpoints, mixtures of experts (memory from
the total parameters, compute from the active ones), the large-model cost table, where test-time RL fits, and a mixed
model pool (a fast small model, a code model, a heavy large model) routed by role. Every placement made before stays
as it was."""

import sys
import types

import pytest

from medha.compute.estimate import ARMS, arm_rate, arm_usd, cheapest, large_model_table, ttrl_fit
from medha.compute.hardware import FLAVORS, UNVERIFIED, flavor, price_verified
from medha.compute.memory import plan, serve_plan, weights_gb
from medha.compute.models import LARGE, MODELS
from medha.core.licenses import OPEN_LICENSES
from medha.gateway.client import FAILED, Proposal
from medha.gateway.gateway import Gateway
from medha.gateway.registry import Endpoint, Registry
from medha.gateway.router import Arm, FixedPolicy, RulesPolicy
from medha.orchestrator.roles import ROLES


def _serve(key, fid):
    g = flavor(fid)
    return serve_plan(MODELS[key], g.mem_gb, g.gpus, g.bf16)


# ---------------------------------------------------------------------------------------------------- the registry
def test_every_large_model_is_registered_with_an_open_licence_and_a_known_format():
    assert set(LARGE) <= set(MODELS)
    for key in LARGE:
        m = MODELS[key]
        assert m.license in OPEN_LICENSES and m.weight_format in ("16bit", "fp8", "mxfp4") and m.max_tp == 8
        assert m.compute_b <= m.weights_b and (m.moe == (m.compute_b < m.weights_b))
    assert MODELS["gpt-oss-120b"].license == "apache-2.0" and MODELS["deepseek-r1"].license == "mit"


def test_checkpoint_sizes_follow_their_formats():
    assert MODELS["gpt-oss-120b"].weights_gb == pytest.approx(65.3, abs=0.1)        # 60.8 GiB, the model card
    assert MODELS["gpt-oss-20b"].weights_gb == pytest.approx(13.7, abs=0.1)         # 12.8 GiB
    fp8 = MODELS["qwen3-235b-a22b-fp8"]
    assert fp8.weights_gb == pytest.approx(235 - 1.24 + 2 * 1.24)                    # 1 byte, embeddings bf16
    assert weights_gb(fp8, "fp8") == pytest.approx(fp8.weights_gb)
    assert MODELS["qwen3-30b-a3b"].weights_gb == pytest.approx(61.0)                # bf16: all 30.5B, not the 3.3B


# ---------------------------------------------------------------------------------------------------- tensor parallel
def test_models_too_big_for_two_gpus_split_over_four_or_eight():
    p = _serve("qwen3-235b-a22b-fp8", "a100x4")                       # 236 GB on 4 x 80 GB
    assert (p.weights, p.vllm_tp) == ("fp8", 4) and "tensor parallel over 4" in p.reason
    assert _serve("qwen3-235b-a22b-fp8", "h200x2").vllm_tp == 2       # fits two H200s
    assert _serve("qwen3-coder-480b-a35b-fp8", "h200x4").vllm_tp == 4
    assert _serve("deepseek-r1", "h200x8").vllm_tp == 8
    with pytest.raises(ValueError, match="cannot be served"):
        _serve("deepseek-r1", "h200x2")
    with pytest.raises(ValueError, match="cannot be served"):
        _serve("qwen3-235b-a22b-fp8", "h200")


def test_a_model_that_fits_one_gpu_is_not_split_even_on_eight():
    assert _serve("gpt-oss-120b", "h200x8").vllm_tp == 1
    assert _serve("gpt-oss-120b", "a100-large").vllm_tp == 1                 # 65 GB on one 80 GB A100


def test_kv_replication_once_tensor_parallel_exceeds_the_kv_heads():
    m = MODELS["qwen3-235b-a22b-fp8"]                                       # 4 KV heads
    assert m.kv_replication(4) == 1 and m.kv_replication(8) == 2
    assert m.kv_capacity_tokens(141, 0.9, 8) == pytest.approx(
        (8 * (141 * 0.9 - 2) - m.weights_gb) * 1e6 / (m.kv_kb_per_token * 2))
    assert MODELS["deepseek-r1"].kv_replication(8) == 8                     # MLA: the latent on every rank


def test_a_legacy_model_splits_over_four_only_when_nothing_fits_on_two():
    m = MODELS["qwen3-32b"]
    assert serve_plan(m, 24, 4, True).vllm_tp == 2 and serve_plan(m, 24, 4, True).weights == "nf4"   # as before
    p = serve_plan(m, 24, 4, True, force="16bit")                             # 16-bit cannot fit two 24 GB GPUs
    assert (p.weights, p.vllm_tp) == ("16bit", 4)
    assert m.vllm_tp(24, 4) == 1 and m.max_tp == 2                            # the cost model's own rule: unchanged


# ---------------------------------------------------------------------------------------------------- formats
def test_fp8_and_mxfp4_checkpoints_are_served_as_they_are_and_never_trained_on(monkeypatch):
    monkeypatch.setenv("MEDHA_QUANT", "nf4")                                  # does not apply to them
    assert _serve("qwen3-30b-a3b-fp8", "l40sx1").weights == "fp8"
    assert _serve("gpt-oss-20b", "l4x1").weights == "mxfp4"
    with pytest.raises(ValueError, match="compute capability"):
        _serve("gpt-oss-20b", "t4-medium")                                    # a T4 has neither
    g = flavor("h200")
    with pytest.raises(ValueError, match="16-bit checkpoint"):
        plan(MODELS["gpt-oss-120b"], g.mem_gb, g.gpus, g.bf16, g.host_ram_gb)


def test_a_bf16_checkpoint_still_steps_down_to_nf4():
    p = _serve("qwen25-coder-32b", "l40sx1")                                  # 65 GB in 16-bit on 48 GB
    assert p.weights == "nf4" and p.vllm_tp == 1


# ---------------------------------------------------------------------------------------------------- MoE
def test_moe_memory_comes_from_total_and_compute_from_active_parameters():
    moe, dense = MODELS["qwen3-30b-a3b"], MODELS["qwen3-32b"]
    assert moe.compute_b == 3.3 and moe.weights_b == 30.5
    # placed like a 30B dense model: the same GPUs and precision as Qwen3-32B
    for fid in ("l40sx1", "a100-large", "h200"):
        assert _serve("qwen3-30b-a3b", fid).weights == _serve("qwen3-32b", fid).weights
    # a decode step at one sequence reads the shared weights and 8 of 128 experts; at 64 nearly all of them
    assert moe.weights_read_gb(1) < 0.15 * moe.weights_gb and moe.weights_read_gb(64) > 0.95 * moe.weights_gb
    assert dense.weights_read_gb(1) == dense.weights_gb
    # and it proposes much faster than the dense model on the same GPU
    g = flavor("h200")
    fast, slow = (arm_rate(k, g, *ARMS["short"][:2]).proposals_per_hour for k in ("qwen3-30b-a3b", "qwen3-32b"))
    assert fast > 2 * slow


def test_arm_rates_grow_with_bandwidth_and_concurrency_and_shrink_with_answer_length():
    k = "gpt-oss-120b"
    a100, h200 = (arm_rate(k, flavor(f), 2000, 600) for f in ("a100-large", "h200"))
    assert h200.proposals_per_hour > 2 * a100.proposals_per_hour
    assert arm_rate(k, flavor("h200"), 2000, 600, concurrency=64).proposals_per_hour > h200.proposals_per_hour
    assert arm_rate(k, flavor("h200"), 2000, 1600).proposals_per_hour < 0.6 * h200.proposals_per_hour
    assert 15 < arm_usd(h200) < 17                                       # 3 h + start-up on a $5.00/h H200


# ---------------------------------------------------------------------------------------------------- flavors
def test_unverified_flavors_stay_out_of_defaults_but_can_be_priced():
    assert not set(UNVERIFIED) & set(FLAVORS)
    assert all(not price_verified(f) and "unverified" in UNVERIFIED[f].note for f in UNVERIFIED)
    assert flavor("h200x8").gpus == 8 and price_verified("h200x2")
    r = cheapest("deepseek-r1")
    assert r.flavor.id == "h200x8" and "price unverified" in r.note
    assert cheapest("deepseek-r1", verified_only=True) is None                # no verified flavor holds it


def test_the_cost_table_picks_the_cheapest_flavor_at_the_models_own_precision():
    assert cheapest("gpt-oss-120b").flavor.id == "a100-large"
    assert cheapest("gpt-oss-120b", h200=True).flavor.id == "h200"
    assert cheapest("qwen3-235b-a22b-fp8").flavor.usd_per_hour == 10.0
    assert cheapest("qwen25-coder-32b").weights == "16bit"                    # not the NF4 step-down
    table = large_model_table(("gpt-oss-120b", "qwen3-235b-a22b-fp8"))
    assert "`h200`" in table and "`h200x2`" in table and table.count("\n") == 2 + 4


# ---------------------------------------------------------------------------------------------------- TTRL
def test_test_time_rl_fits_qlora_on_one_gpu_and_not_the_giants():
    ok, why = ttrl_fit("qwen3-30b-a3b-fp8", flavor("h200"))                  # trains on the bf16 checkpoint
    assert ok and "QLoRA" in why
    ok, why = ttrl_fit("qwen3-32b", flavor("a100-large"))
    assert ok and "QLoRA" in why
    for key in ("qwen3-235b-a22b-fp8", "deepseek-r1", "qwen3-coder-480b-a35b-fp8"):
        for fid in ("h200", "h200x2", "h200x8"):
            assert not ttrl_fit(key, flavor(fid))[0]
    assert not ttrl_fit("gpt-oss-120b", flavor("h200"))[0]


# ---------------------------------------------------------------------------------------------------- legacy
# (16-bit or NF4 / train GPUs / vLLM tp) of plan() then serve_plan(), "-" where it raised: taken from the planner
# BEFORE the large-model changes, on these flavors
LEGACY_FLAVORS = ["kaggle-t4", "colab-l4", "l4x1", "l4x4", "a10g-largex2", "l40sx1", "l40sx4", "a100-large", "a100x4",
                  "h200", "h200x2"]
LEGACY = {
    "qwen3-4b": ['16bit/1/1 16bit/0/1'] * 11,
    "qwen3-8b": ['16bit/2/2 16bit/0/2', 'nf4/1/1 16bit/0/1', 'nf4/1/1 16bit/0/1', '16bit/2/1 16bit/0/1', '16bit/2/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "qwen3-14b": ['nf4/2/2 nf4/0/2', 'nf4/1/1 nf4/0/1', 'nf4/1/1 nf4/0/1', '16bit/2/2 16bit/0/2', '16bit/2/2 16bit/0/2', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "qwen3-32b": ['nf4/2/2 nf4/0/2', '- -', '- -', 'nf4/2/2 nf4/0/2', 'nf4/2/2 nf4/0/2', 'nf4/1/1 nf4/0/1', '16bit/2/2 16bit/0/2', 'nf4/1/1 16bit/0/1', '16bit/2/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "qwen25-coder-14b": ['nf4/2/2 nf4/0/2', 'nf4/1/1 nf4/0/1', 'nf4/1/1 nf4/0/1', '16bit/2/2 16bit/0/2', '16bit/2/2 16bit/0/2', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "phi4-14b": ['nf4/2/2 nf4/0/2', 'nf4/1/1 nf4/0/1', 'nf4/1/1 nf4/0/1', '16bit/2/2 16bit/0/2', '16bit/2/2 16bit/0/2', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "gemma4-e4b": ['16bit/2/2 16bit/0/2', 'nf4/1/1 16bit/0/1', 'nf4/1/1 16bit/0/1', '16bit/2/1 16bit/0/1', '16bit/2/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "gemma4-12b": ['nf4/1/1 16bit/0/2', 'nf4/1/1 nf4/0/1', 'nf4/1/1 nf4/0/1', '16bit/2/2 16bit/0/2', '16bit/2/2 16bit/0/2', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
    "gemma4-31b": ['nf4/2/2 nf4/0/2', '- nf4/0/1', '- nf4/0/1', 'nf4/2/1 nf4/0/1', 'nf4/2/1 nf4/0/1', 'nf4/1/1 nf4/0/1', '16bit/2/2 16bit/0/2', 'nf4/1/1 16bit/0/1', '16bit/2/1 16bit/0/1', '16bit/1/1 16bit/0/1', '16bit/1/1 16bit/0/1'],
}


@pytest.mark.parametrize("key", sorted(LEGACY))
def test_every_legacy_placement_is_unchanged(key, monkeypatch):
    monkeypatch.delenv("MEDHA_QUANT", raising=False)

    def enc(fn):
        try:
            p = fn()
        except ValueError:
            return "-"
        return f"{p.weights}/{p.train_gpus}/{p.vllm_tp}"

    m = MODELS[key]
    got = []
    for fid in LEGACY_FLAVORS:
        g = flavor(fid)
        got.append(enc(lambda: plan(m, g.mem_gb, g.gpus, g.bf16, g.host_ram_gb)) + " " +
                   enc(lambda: serve_plan(m, g.mem_gb, g.gpus, g.bf16)))
    assert got == LEGACY[key]


# ---------------------------------------------------------------------------------------------------- mixed pool
POOL = Registry([Endpoint("fast", "openai/gpt-oss-20b", "http://n1/v1", "fast", 1.0),
                 Endpoint("coder", "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8", "http://n2/v1", "coder", 1.0),
                 Endpoint("heavy", "openai/gpt-oss-120b", "http://n3/v1", "heavy", 2.0)])


class Fake:
    down: set = set()

    def __init__(self, ep, t):
        self.ep = ep

    def propose(self, prompts):
        if self.ep.base_url in Fake.down:
            return [Proposal(f"{FAILED}: down)", self.ep.model) for _ in prompts]
        return [Proposal(f"{self.ep.alias}: {p}", self.ep.model, 10, 0.1) for p in prompts]


def _factory(ep, t):
    return Fake(ep, t), "fake"


@pytest.fixture(autouse=True)
def _reset():
    Fake.down = set()


def test_orchestrator_roles_go_to_their_tiers_in_a_mixed_pool():
    """strategist / researcher / analyst -> heavy; coder / debugger -> the coder tier (else fast)."""
    tier = {r: POOL.tier_for(ROLES[r].gateway_role) for r in ROLES if ROLES[r].gateway_role}
    assert tier == {"coder": "coder", "debugger": "coder", "strategist": "heavy", "researcher": "heavy",
                    "analyst": "heavy"}
    two = Registry([e for e in POOL.endpoints if e.tier != "coder"])                  # fast small + heavy large
    assert two.tier_for("propose") == "fast" and two.tier_for("plan") == "heavy"
    only_heavy = Registry([POOL.endpoints[2]])
    assert only_heavy.tier_for("propose") == "heavy"


def test_rules_send_proposals_to_the_coder_tier_and_planning_to_the_heavy_one():
    pol = RulesPolicy(POOL, heavy_every=4)
    assert {a.alias for a in pol.choose("plan", 2)} == {"heavy"} == {a.alias for a in pol.choose("reflect", 1)}
    picks = [a.alias for a in pol.choose("propose", 8)]
    assert picks.count("coder") == 6 and picks.count("heavy") == 2 and "fast" not in picks
    two = Registry([e for e in POOL.endpoints if e.tier != "coder"])
    assert set(a.alias for a in RulesPolicy(two, heavy_every=0).choose("propose", 4)) == {"fast"}


def test_a_mixed_pool_gateway_labels_answers_and_fails_over_from_the_coder_tier():
    gw = Gateway(POOL, RulesPolicy(POOL, heavy_every=0), client_factory=_factory)
    assert [o.text.split(":")[0] for o in gw.complete("propose", ["a", "b"])] == ["coder", "coder"]
    assert gw.complete("plan", ["c"])[0].text.startswith("heavy")
    Fake.down = {"http://n2/v1"}
    (a,) = Gateway(POOL, FixedPolicy(Arm("coder", 0.8)), client_factory=_factory).propose(["x"])
    assert a.text.startswith("fast")                                                    # coder -> fast
    no_fast = Registry([e for e in POOL.endpoints if e.tier != "fast"])
    (b,) = Gateway(no_fast, FixedPolicy(Arm("coder", 0.8)), client_factory=_factory).propose(["x"])
    assert b.text.startswith("heavy")                                                   # coder -> heavy
    assert Registry([POOL.endpoints[0], POOL.endpoints[2]]).failover_tier("fast") == "heavy"   # as before


def test_start_servers_gives_a_heavy_model_the_spare_gpus_of_a_mixed_pool(monkeypatch, tmp_path):
    """A fast model and a model that needs two GPUs on a four-GPU machine: GPU 0, then GPUs 1-2. On two GPUs it
    still refuses, as before."""
    import importlib.util
    from pathlib import Path

    import medha.compute.memory as mem
    import medha.core.device as dev
    import medha.core.rollout_server as rs
    from medha.compute.memory import Placement

    spec = importlib.util.spec_from_file_location(
        "run_discovery_lm", Path(__file__).resolve().parents[1] / "scripts/run/run_discovery.py")
    rd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(rd)

    started = []

    class Srv:
        def __init__(self, model, **kw):
            self.model, self.kw, self.port = model, kw, kw["port"]

        def start(self):
            started.append((self.model, self.kw["gpu"], self.kw["tensor_parallel"], self.kw["quantization"]))
            return self

        def close(self):
            pass

    def placement(hf_id, gpus=None):
        tp = 2 if hf_id == "big" and (gpus or 0) >= 2 else 1
        return Placement("fp8" if hf_id == "big" else "16bit", "bfloat16", 0, tp, "lora", 1.0, "test")

    gpus = [4]
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: gpus[0]))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setattr(mem, "serving_placement_for", placement)
    monkeypatch.setattr(rs, "RolloutServer", Srv)
    monkeypatch.setattr(dev, "cuda_native_bf16", lambda: True)
    rd.start_servers([("small", "fast"), ("big", "heavy")], tmp_path, 8192)
    assert started == [("small", "0", 1, None), ("big", "1,2", 2, None)]
    started.clear()
    gpus[0] = 2
    monkeypatch.setattr(mem, "serving_placement_for", lambda hf_id, gpus=None: placement(hf_id, 2))
    with pytest.raises(SystemExit, match="cannot share"):
        rd.start_servers([("small", "fast"), ("big", "heavy")], tmp_path, 8192)
