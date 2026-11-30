# Running Medha on a Mac, on Colab, or in the cloud

The code picks the best device automatically: CUDA → Apple MPS → CPU. Override it with `--device`.

## Mac (Apple Silicon, e.g. M2 Max 32 GB)

```bash
git clone https://github.com/Priyash/medha.git && cd medha
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]" transformers
export PYTORCH_ENABLE_MPS_FALLBACK=1        # any op without an MPS kernel falls back to CPU
pytest -q
python scripts/pretrain_world.py --steps 4000            # test bench, about 5-10 min on MPS
python scripts/run_fact_stream.py --seeds 0 1 2          # one run at a time on MPS
python scripts/retrofit_base.py --base gemma4-e2b        # bf16; E4B also fits in 32 GB
```

Tip: the 1M-parameter test bench is often *faster on CPU* than on MPS, because the kernels are tiny. Use `--device cpu --workers 8` for experiments there, and MPS for the billion-parameter bases.

## Google Colab

Open `notebooks/medha_colab.ipynb` in Colab, choose a GPU runtime, and add two secrets:
- `GH_TOKEN`, only if the repository is made private (it is public now, so cloning needs no token);
- `HF_TOKEN`, for gated models.

The base model you can use depends on the GPU:

| GPU | Memory | Base model that fits for retrofit + sleep |
| --- | --- | --- |
| T4 (free) | 16 GB | Qwen3-1.7B (fp16) |
| L4 | 24 GB | Gemma 4 E2B (bf16) |
| A100 / H100 | 40–80 GB | Gemma 4 E4B, 12B |

## What changes between devices

Nothing in the code changes between devices:
- `medha.utils.pick_device` chooses the device, and `pick_dtype` chooses the weight dtype: bf16 where the hardware supports it, fp16 on T4, fp32 on CPU.
- Experiments start their worker processes with `spawn`, which is safe with CUDA and MPS. They run one job at a time on a GPU and one per core on CPU.
- Memory-slot counting uses `scatter_add` rather than `bincount`, so it works on every backend.
