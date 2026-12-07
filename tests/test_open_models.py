"""Medha runs only on openly licensed bases (Apache 2.0 / MIT), so it can be used everywhere."""

import pytest

from medha.compounding.backends import make_backend
from medha.compute.models import MODELS
from medha.cortex.pretrained.registry import BASES, OPEN_LICENSES, open_model


def test_every_registered_base_is_openly_licensed():
    assert BASES and all(b.license.lower() in OPEN_LICENSES for b in BASES.values())


@pytest.mark.parametrize("name", ["qwen3-4b", "Qwen/Qwen3-4B", "mlx-community/Qwen3-4B-4bit", "google/gemma-4-E4B",
                                  "gemma4-31b", "Qwen/Qwen3-32B"])
def test_open_models_resolve(name):
    assert open_model(name).license == "apache-2.0"


@pytest.mark.parametrize("name", ["meta-llama/Llama-3.1-8B-Instruct", "google/gemma-3-12b-it", "some/unknown"])
def test_unlisted_models_are_refused(name):
    with pytest.raises(ValueError, match="not a registered open base model"):
        open_model(name)


def test_every_real_backend_is_gated_before_loading():
    for kind in ("hf", "vllm", "mlx"):
        with pytest.raises(ValueError, match="not a registered open base model"):
            make_backend(kind, "meta-llama/Llama-3.1-8B-Instruct")
    make_backend("scripted")   # the offline stand-in needs no licence


def test_cost_model_knows_every_registered_size_it_prices():
    for key in ("qwen3-4b", "qwen3-8b", "qwen3-14b", "qwen3-32b", "gemma4-e4b", "gemma4-12b", "gemma4-31b"):
        assert open_model(MODELS[key].hf_id)
