# Medha (मेधा)

*Medha* is Sanskrit for the faculty of intellect and memory that retains what is learned.

Medha is a research language model that **keeps learning after it is deployed**, the way a brain does. It is meant to be grounded in Indian languages, culture and history.

- **Awake:** new experiences go into a fast, private episodic store (the *hippocampus*) and can be used immediately.
- **Asleep:** experiences are *consolidated* into the slow weights (the *cortex*). They are written into a few sparse memory slots chosen for that knowledge, so that old knowledge is disturbed as little as possible.
- **Before keeping any self-update**, Medha runs a frozen test suite and rolls back if anything regressed. These are tests of capability, privacy and safety.
- **Private by construction:** each person's knowledge lives in their own removable overlay. "Forget me" is an exact deletion, not a hope.

> Status: research code. Mechanisms are proven first on a small test-bench transformer. The pretrained-base path (Gemma 4, Qwen3 with a retrofitted memory layer) is built and tested on tiny random models; full-size runs are next. Results, including negative ones, are in `results/`.

## The research question

Can a language model write hundreds of new facts into its own weights, one after another, without forgetting the earlier ones and without losing general ability?

Published methods plateau. Plain fine-tuning keeps under 30% of facts after about 100 sequential writes ([O'Neill et al. 2026](https://arxiv.org/abs/2607.11020)). Replay slows forgetting, but only for what is replayed.

## Medha's answer: dream into certified, pattern-separated slots

During sleep, each new memory is written by two parts:
- **Dream distillation (what to learn).** The frozen original model reads the memory in its context. The sleeping model learns to give the same answers without it. No answer labels are needed.
- **Certified pattern-separated slots, CPS (where to write).** The memory gets its own new slots in the memory layer. They are reached through a decorrelated (whitened) address, as the dentate gyrus does. Each slot sits behind a hard gate whose radius is *certified* against a bank of everything the model must keep. A fact's later slots open only after its subject's slot has opened.

Read queries come only from frozen layers, so a prompt in the bank can never open a new gate. Its outputs stay **bit-identical** after any number of writes, with no replay; `tests/test_certified_slots.py` checks this with `torch.equal`. Forgetting a memory means deleting its slots, which is exact.

## Results

100 facts written one at a time to the test-bench cortex. The probes for old knowledge are **held out** from every method. Medha and the best baseline use 6 seeds; the other baselines use 3.

| Method | Facts kept | Old knowledge kept (held out) | Reading skill kept |
| --- | --- | --- | --- |
| **Medha** (dream → certified slots, no replay) | **0.996 ± 0.004** | **0.971 ± 0.013** | 1.000 |
| LoRA + replay (SFT) | 0.706 ± 0.065 | 0.158 ± 0.020 | 0.999 |
| LoRA + replay (dream) | 0.64 | 0.17 | 1.00 |
| Sparse memory finetuning + replay | 0.26–0.29 | 0.16 | 0.99 |
| Full finetuning | 0.10 | 0.38 | 1.00 |

![results](results/final/figure.png)

- **Unseen phrasing.** Written in 2 question forms and asked in a 3rd: Medha 0.947 vs 0.747 (`results/paraphrase_B100`).
- **Dream vs supervised writes.** Dream distillation and supervised training give the same accuracy into CPS slots. The gain comes from *where* knowledge is written. Dream is kept because it needs no labels.
- **Honest caveats.**
  - This is a 1.2M-parameter test bench with synthetic facts.
  - The final settings were tuned on seeds 1–2; untouched seeds 3–5 give 0.999 / 0.971.
  - The certificate is exact only for prompts in the bank. Unseen prompts are protected statistically, which is why old knowledge is 0.97 and not 1.00.
  - Scaling the bank to billion-parameter bases is designed but not yet run (`research/LEADS.md`, P2).

Details are in [`results/README.md`](results/README.md), [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`research/LEADS.md`](research/LEADS.md).

## Self-evolution: Medha decides what to learn

The sleep cycle (`medha/evolution/`) runs without labels:
1. It reads its own experiences and derives the answers.
2. It skips what it already knows, refuses contested or untrusted claims, and spends a write budget on verified gaps.
3. It writes each one into certified slots as a transaction, then tests itself on a question form it never trained on, keeping or exactly undoing the write.

On a messy stream (80 new facts, 25 rumours, 15 poisoned items, 40 known facts; 60 writes allowed, so at most 75% can be learned):

| Policy (same writer, same budget) | True facts learned | Rumours adopted | Old knowledge kept |
| --- | --- | --- | --- |
| **Medha self-evolving** | **73.8%** | **0%** | 99.2% |
| Write every trusted experience in order | 41.7% | 44% | 98.7% |

The research behind it (six tracks, ~300 sources) and the billion-parameter design are in [`reports/Self evolving Medha intelligence.md`](reports/Self%20evolving%20Medha%20intelligence.md).

The agent can **spawn sub-agents**, which get a subset of tools, a depth limit and a step budget. **Users can add tools**: wrap any function with `FunctionTool` and call `register_tool`; irreversible tools always need approval. Sub-agent findings reach the weights only through the verified sleep cycle.

## Next experiment: does each new skill get cheaper to learn? (CAC Stage 1)

The lead from the *unbounded self-evolution* research is **Certified Abstraction Compounding**. A wake–sleep loop solves program tasks at its frontier, checked only by a sandboxed executor. It mines helper functions from its verified solutions and admits a helper only if it lets more tasks be solved, or the same tasks at lower cost, on a stream it never saw. The pre-registered test is whether the cost of the k-th sealed task falls as k grows (slope β < 0) faster than with plain example memory. See [`docs/experiments/CAC_STAGE1.md`](docs/experiments/CAC_STAGE1.md).

```bash
python scripts/run_cac.py --preset smoke            # pipeline check, no model (not evidence)
bash scripts/cac_mac.sh                             # Mac (MLX, Qwen3-1.7B 4-bit)
# Colab: notebooks/cac_stage1_colab.ipynb           # T4 pilot, or the vLLM main run on L4/A100/H100
gh workflow run cac.yml -f preset=actions-cpu       # GitHub Actions CPU pilot (or a self-hosted Mac/GPU runner)
```

## Status of the research leads

How to prove these at large-model scale, and where to run it: [`docs/VALIDATION_AT_SCALE.md`](docs/VALIDATION_AT_SCALE.md). The unified thesis and its falsifiable test: `research/LEADS.md`, Lead 5.

| Lead (from the research reports) | Status |
| --- | --- |
| CPS: certified pattern-separated slots | **Implemented and tested.** 100-write benchmark, 6 seeds (`results/final`) |
| Conjunctive subject gates, two-position addresses, sibling bank | **Implemented and tested** |
| CSE: certified self-evolution (label-free triage, transactional writes, self-test, exact undo) | **Implemented and tested.** Self-evolution benchmark, 3 seeds (`results/self_evolution`) |
| Agent: user tools, sub-agents with depth and step limits | **Implemented and tested** |
| Pretrained base adapter (Gemma 4, Qwen3) with retrofitted memory | **Implemented**, tested only on tiny random models |
| CAC Stage 1: abstraction compounding, with capability gate, compute-matched control and reuse audit | **Implemented.** The only real-model run (0.6B CPU pilot) was uninformative, and a 4B run is next |
| WACS: world-anchored autonomous self-evolution (grounded oracles, independence clustering, LP curriculum, sealed sentinel, exact auto-rollback, hash-chained ledger) | **Implemented and tested** on tiny models. Real-model bench: `validate_at_scale.py --bench autonomy` |
| CAC-SEI v2 audit: measured MDL, compressibility guardrail, behavioural alias check, reject-only model tests, η and collapse guard, bounded heuristic self-tuning | **Implemented and tested** (`tests/test_cac_sei.py`). Rejected parts are listed in `research/LEADS.md` |
| CAC-R (reach-preserving compounding, from the simulator): amplification margin, absorption capacity, hard-won recency mining, structure gate, intrinsic law discovery, domain gate, WACS evidence budget | **Implemented and tested** (`tests/test_cac_r.py`; `run_cac.py --cac-r`) |
| Literature sweep 2k leads: parent abduction and schema-consistency routing (both tested: **falsified** vs their matched controls), accumulate + targeted-KL compile with gated resets | Implemented; see `research_notes/Literature sweep 2k/` |
| Surviving leads integrated: symbolic search channel (amplification margin + self-distilled search policy) in the CAC loop | **Implemented and tested** (`run_cac.py --all-leads`); real-model test at Rung 1 |
| CEI-LCG compile step: tracking corpus, reach-preserving distillation from base, generation gate with pass@k coverage | **Implemented**, tested on tiny models only. Growth (widening) is **not implemented** |
| Indian-knowledge verifier stack (MILU, SANSKRITI, cited retrieval, expert panel) | Designed, **not implemented** |
| Skill slots (procedures, not facts) | Designed, **not implemented**. The `SkillWorld` test bench exists |
| Three-key admission, value bank, statistical CPS certificates, federated library | Designed, **not implemented** |

## Layout

One package per component and one sub-package or module per sub-component. Each `__init__.py` docstring lists its parts, and [`docs/REPO_MAP.md`](docs/REPO_MAP.md) shows all of them on one page.

```
medha/
  cortex/            slow weights
    backbone.py        the interface every cortex implements
    transformer/       our small byte-level transformer (test bench)
    pretrained/        Gemma 4 / Qwen3 with a retrofitted memory layer
    memory/            sparse memory layer + certified side slots (where sleep writes go)
    fast_weights/      LoRA adapters, private per-owner overlays
  hippocampus/       fast episodic store, per-owner shards, retrieval
  consolidation/     sleep: one write = target x objective x replay x drift anchor
    targets/           full, lora, sparse, overlay, certified (Medha's default)
    objectives/        supervised, dream distillation
    replay/            none, uniform, weakest-first
  safety/            frozen test suite (checks, suite) and versioned rollback
  privacy/           exposure test, redaction, contextual-integrity gate
  agent/             tools, quarantine of untrusted text, approvals
  brain/             Medha: remember, recall, sleep, forget
  evolution/         self-evolving sleep: decide what to learn, verify, write, self-test, keep or undo
  compounding/       CAC Stage 1: tasks, sandboxed verifier, model backends, library, admission test, endpoints
  inference/ training/ world/ experiments/ utils/   decoding, pretraining, synthetic facts, benchmarks, helpers
```

## Quick start

```bash
pip install -e ".[dev]"
pytest                                                    # 36 tests
python scripts/pretrain_world.py --steps 4000             # small test-bench model (CPU, ~25 min)
python scripts/run_fact_stream.py --seeds 0 1 2 --writes 100 --override '{"max_steps": 60}'   # head-to-head
python scripts/summarize.py results/fact_stream           # table + figure
python scripts/demo.py                                    # privacy, forgetting, injection, sleep
python scripts/run_self_evolution.py --seeds 0 1 2        # self-directed learning benchmark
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
