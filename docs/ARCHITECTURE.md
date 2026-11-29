# Medha architecture

## 1. Components

| Component | Brain analogue | Code | Changes when |
| --- | --- | --- | --- |
| Cortex (slow weights) | neocortex | `medha/cortex`, `medha/backbones` | only during sleep, only in chosen memory slots |
| Episodic store | hippocampus | `medha/hippocampus` | immediately, on every experience |
| Private overlays | per-person memories | `cortex/fast_weights.SlotOverlay` | during sleep, for that owner only |
| Consolidation | sleep replay | `medha/consolidation` | each sleep |
| Test suite and versions | — | `medha/safety` | gate on every self-update |
| Privacy | contextual integrity | `medha/privacy` | on every write and every outgoing message |
| Agent | prefrontal control | `medha/agent` | per command |

### The `Backbone` interface

`medha/cortex/backbone.py` defines the interface. All of consolidation, inference, privacy and safety talk only to this interface, so the same code runs on:
- our 1M-parameter `Cortex`, the test bench, where one experiment takes minutes;
- `PretrainedCortex`, a frozen Hugging Face model (Gemma 4, Qwen3, ...) with one zero-initialised sparse memory layer added after a middle decoder layer.

Teacher copies of a `PretrainedCortex` share the frozen base, and rollback snapshots store only the memory layer. That is what makes the sleep cycle affordable at billions of parameters.

## 2. The life cycle

```
awake:   remember(item, owner, shareable, source)
           -> redact (shareable items) -> episodic store
         recall(prompt, owner)
           -> weights (+ owner's overlay); if unsure -> retrieve episode into context; if still unsure -> abstain
asleep:  snapshot -> write shared trusted episodes into memory slots (replay old ones)
                  -> write each owner's private episodes into that owner's overlay
                  -> run frozen test suite + drift checks
                  -> commit, or roll back (and drop new overlays)
forget:  delete owner's episodes and overlay (exact, nothing to unlearn in shared weights)
```

Untrusted text (web pages, documents) is never consolidated and never treated as instructions; it is quarantined. Irreversible tools need the privacy gate and the user's approval.

## 3. One write

A write combines four interchangeable parts (`medha/consolidation`):

| Part | Options |
| --- | --- |
| Target (where) | full weights, LoRA, **sparse memory slots** (TF-IDF selected), private overlay |
| Objective (what) | supervised fine-tuning, **dream distillation** |
| Replay (which old memories) | none, random, **weakest-first** (lowest confidence) |
| Anchor | KL to the frozen original on background prompts |

Dream distillation works like this:
- The teacher is the **frozen original** model reading `c:{memory}|{prompt}`.
- The student is the current model reading only `{prompt}`.
- The loss is forward KL over the full next-token distribution, on the teacher's answer tokens and (half the time) on the student's own samples.

## 4. Prior art and what is new

Ideas we build on:
- context distillation (Askell 2021; Snell 2022);
- knowledge propagation by distillation (Padmanabhan 2023);
- on-policy distillation (GKD; OPCD 2602.12275; SDFT 2601.19897);
- sparse memory finetuning (2510.15103, 2604.05248, 2605.03229);
- "Language Models Need Sleep" (2606.03979);
- "Cortex: Consolidating Context into Parametric Memory" (2610.20399).

O'Neill et al. (2607.11020) measured three things we design around:
- forgetting plateaus at 25–28% retention after 100 writes for study-style fine-tuning;
- frozen teachers beat self-teachers (54% vs 21%);
- capability damage tracks KL (ρ = 0.83).

To our knowledge, no published method combines all of the following: on-policy frozen-teacher distillation, written only into knowledge-specific sparse slots, evaluated over 100+ sequential writes, with confidence-prioritised replay and a test-gated rollback.

A research agent keeps searching for prior art and for a mechanism that breaks the 100-write plateau (`research/LEADS.md`, `research/LOG.md`).

## 5. Experiments

`medha/experiments/fact_stream.py` writes N new facts one at a time and tracks four measures:
- retention of everything written so far (closed book);
- plasticity: whether the newest fact is learned at all;
- background facts kept;
- in-context reading kept.

The methods form a 2×2 of {SFT, dream} × {LoRA, sparse}, all with replay, plus baselines and the full Medha recipe.
