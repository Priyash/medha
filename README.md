# Medha (मेधा)

*Medha* is Sanskrit for the faculty of intellect and memory that retains what is learned.

Medha is a research language model that **keeps learning after it is deployed**, the way a brain does. It is meant to be grounded in Indian languages, culture and history.

- **Awake:** new experiences go into a fast, private episodic store (the *hippocampus*) and can be used immediately.
- **Asleep:** experiences are *consolidated* into the slow weights (the *cortex*). They are written into a few sparse memory slots chosen for that knowledge, so that old knowledge is disturbed as little as possible.
- **Before keeping any self-update**, Medha runs a frozen test suite and rolls back if anything regressed. These are tests of capability, privacy and safety.
- **Private by construction:** each person's knowledge lives in their own removable overlay. "Forget me" is an exact deletion, not a hope.

> Status: research code. The mechanism is tested on a small transformer first, then on pretrained bases (Gemma 4, Qwen3) with a retrofitted memory layer. Results, including negative ones, are reported in `results/`.

## The research question

Can a language model write hundreds of new facts into its own weights, one after another, without forgetting the earlier ones and without losing general ability?

Published methods plateau. Plain fine-tuning keeps under 30% of facts after about 100 sequential writes ([O'Neill et al. 2026](https://arxiv.org/abs/2607.11020)).

Medha's write rule is **dream distillation**:
- **Teacher:** the frozen original model, with the new memory in its context.
- **Student:** the same model without the context. It is trained to match the teacher's whole next-token distribution, partly on its own samples (on-policy).
- **Where the writes go:** only into memory slots specific to this knowledge, chosen by TF-IDF as in [Sparse Memory Finetuning](https://arxiv.org/abs/2510.15103).
- **Two further safeguards:** a KL "drift budget" on ordinary prompts, and replay of the memories the model is least confident about.

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) for prior art and what is new.

## Layout

```
medha/
  cortex/         slow weights: Backbone interface, our transformer, sparse memory layer, LoRA, private slot overlays
  backbones/      pretrained bases (Gemma 4, Qwen3, ...) with a retrofitted memory layer; registry of chosen bases
  hippocampus/    fast episodic store, per-owner visibility, retrieval
  consolidation/  one write = target (where) x objective (what) x replay (which old memories) x drift anchor
  safety/         frozen test suite, versioned snapshots and rollback
  privacy/        exposure test (Secret Sharer), redaction, contextual-integrity gate
  agent/          tool use with quarantine of untrusted text and approval for irreversible actions
  inference/      decoding, evaluation, answer confidence
  training/       pretraining (from scratch, or only the retrofitted memory layer)
  world/          synthetic fact world for controlled experiments
  experiments/    the continual fact-writing benchmark and the methods compared
  brain.py        Medha: remember (awake), recall, sleep (consolidate + test + commit or roll back), forget
scripts/          pretrain, run experiments, summarise, demo, retrofit a pretrained base
tests/            unit and integration tests
```

## Quick start

```bash
pip install -e ".[dev]"
pytest                                                    # 25 tests
python scripts/pretrain_world.py --steps 4000             # small test-bench model (CPU, ~25 min)
python scripts/run_fact_stream.py --seeds 0 1 2           # head-to-head: all methods
python scripts/summarize.py results/fact_stream           # table + retention plot
python scripts/demo.py                                    # privacy, forgetting, injection, sleep
python scripts/retrofit_base.py --base gemma4-e2b --corpus data/corpus.txt   # Mac (MPS) or GPU
```

Runs on a Mac (Apple MPS), Google Colab (`notebooks/medha_colab.ipynb`) or any CUDA machine; see [`docs/RUNNING.md`](docs/RUNNING.md).

## Base models

All candidate bases are Apache 2.0 and run fully offline. See `medha/backbones/registry.py`.

| Role | Model | Why |
| --- | --- | --- |
| Primary | Gemma 4 E4B (4.5B effective) | Built for phones and laptops; strongest open family on Indic benchmarks |
| Fast iteration | Gemma 4 E2B (2.3B effective) | Same tokenizer, half the compute |
| Fallback | Qwen3-1.7B / 4B | Simplest architecture to retrofit |
| Scale-up | Gemma 4 12B → 31B | Once the mechanism holds at 4B |

## License

Code: Apache 2.0. Each base model keeps its own license.
