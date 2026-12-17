"""Memory placement (compute.memory): 16-bit when training and serving both fit, NF4 for both otherwise, so an
adapter is always served on the weights it was trained against; and what the 14B path adds around it."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

from retired_rungs import rung
from medha.compute.hardware import flavor
from medha.compute.memory import as_served, needs_bitsandbytes, plan, train_gb, weights_gb
from medha.compute.models import MODELS

ROOT = Path(__file__).resolve().parents[1]
KAGGLE = dict(gpu_gb=15.8, gpus=2, bf16=False, ram_gb=31)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_4b_stays_16bit_on_one_gpu_and_merged_as_every_registered_study_ran():
    p = plan(MODELS["qwen3-4b"], **KAGGLE)
    assert (p.weights, p.train_gpus, p.vllm_tp, p.serve_adapter) == ("16bit", 1, 1, "merge")
    assert p.compute_dtype == "float16"                                   # a T4 has no bf16


def test_14b_on_two_t4s_is_nf4_for_training_and_serving_alike():
    for key in ("qwen3-14b", "qwen25-coder-14b", "phi4-14b"):
        p = plan(MODELS[key], **KAGGLE)
        assert p.quantized and p.serve_adapter == "lora" and p.train_gpus == 2 and p.vllm_tp == 2
        assert 9 < p.weights_gb < 11


def test_precision_first_14b_is_16bit_where_it_fits():
    p = plan(MODELS["qwen3-14b"], gpu_gb=80, gpus=1, bf16=True, ram_gb=170)
    assert (p.weights, p.compute_dtype, p.serve_adapter) == ("16bit", "bfloat16", "merge")


def test_no_ram_for_an_fp32_merge_means_lora_kernels_not_an_out_of_memory():
    p = plan(MODELS["qwen3-4b"], gpu_gb=15.8, gpus=1, bf16=False, ram_gb=12.7)    # standard Colab
    assert p.weights == "16bit" and p.serve_adapter == "lora"


def test_nothing_fits_is_an_error_not_a_guess():
    with pytest.raises(ValueError, match="fits no precision"):
        plan(MODELS["qwen3-32b"], gpu_gb=15.8, gpus=1, bf16=False, ram_gb=12.7)


def test_the_override_is_honoured_and_validated(monkeypatch):
    assert plan(MODELS["qwen3-4b"], **KAGGLE, force="nf4").quantized
    monkeypatch.setenv("MEDHA_QUANT", "int3")
    with pytest.raises(ValueError, match="MEDHA_QUANT"):
        plan(MODELS["qwen3-4b"], **KAGGLE)


def test_nf4_memory_keeps_embeddings_16bit_and_costs_dequantisation():
    m = MODELS["qwen3-14b"]
    assert weights_gb(m, "nf4") == pytest.approx(0.516 * (14.8 - 1.56) + 2 * 1.56)
    assert train_gb(m, "nf4") < 2 * 0.85 * 15.8
    s = as_served(m, "nf4")
    assert s.weights_gb == pytest.approx(weights_gb(m, "nf4")) and s.compute_b == pytest.approx(1.5 * m.compute_b)
    assert as_served(m, "16bit") is m


def test_bitsandbytes_is_installed_only_for_runs_that_quantize():
    fl = [flavor("kaggle-t4"), flavor("colab-l4")]
    assert needs_bitsandbytes(rung("discovery2-6.2-qwen3-14b-s1"), fl)            # the 14B base is NF4 on T4s
    assert not needs_bitsandbytes(rung("discovery-canary"), fl) and not needs_bitsandbytes(rung("selfplay2-4b-s1-world"), fl)


def test_lora_targets_follow_the_models_projection_names():
    from medha.core import rl as rc

    mod = lambda *names: SimpleNamespace(named_modules=lambda: [(f"model.layers.0.self_attn.{n}", None) for n in names])
    assert rc.lora_targets(mod("q_proj", "k_proj", "v_proj", "o_proj")) == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert rc.lora_targets(mod("qkv_proj", "o_proj")) == ["qkv_proj", "o_proj"]           # Phi-4
    with pytest.raises(ValueError):
        rc.lora_targets(mod("wqkv", "wo"))


def test_the_multi_lora_judge_switches_students_with_stable_ids(monkeypatch):
    import sys
    import types

    from medha.core.backends import VLLMBackend

    fake = types.ModuleType("vllm.lora.request")
    fake.LoRARequest = lambda name, i, path: (name, i, path)
    monkeypatch.setitem(sys.modules, "vllm", types.ModuleType("vllm"))
    monkeypatch.setitem(sys.modules, "vllm.lora", types.ModuleType("vllm.lora"))
    monkeypatch.setitem(sys.modules, "vllm.lora.request", fake)
    b = VLLMBackend.__new__(VLLMBackend)
    b.use_adapter("a/g1")
    b.use_adapter("a/g2")
    assert b.lora_request == ("student2", 2, "a/g2") and b._lora().get("lora_request")
    b.use_adapter("a/g1")
    assert b.lora_request[1] == 1                                          # the same adapter keeps its id
    b.use_adapter(None)
    assert b._lora() == {}


