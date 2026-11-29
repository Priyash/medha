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

| Part | Options | Medha's default |
| --- | --- | --- |
| Target (where) | full weights, LoRA, sparse memory slots (TF-IDF), private overlay, **certified side slots** | certified side slots |
| Objective (what) | supervised fine-tuning, **dream distillation** | dream distillation |
| Replay (which old memories) | none, uniform, weakest-first | none (not needed) |
| Anchor | KL to the frozen original on background prompts | on |

**Dream distillation** works like this:
- The teacher is the frozen original model reading `c:{memory}|{prompt}`.
- The student is the current model reading only `{prompt}`.
- The loss is forward KL over the full next-token distribution, on the teacher's answer tokens and (half the time) on the student's own samples.
- It needs no answer labels, because the teacher answers from the raw memory.

### Certified pattern-separated slots (CPS)

These are in `cortex/memory/side_slots.py` and `consolidation/targets/certified.py`.

**Why a new address space is needed.** The native memory layer's read queries are dominated by question template and answer position, not by the subject. In raw query space a new fact's queries sit at cosine 0.80–0.999 from thousands of preserved queries, so no slot can be written without disturbing old knowledge. After centring and whitening, the subject dominates. This is the analogue of the dentate gyrus decorrelating inputs before storage. The whitening is fitted once on preserved queries and then frozen.

**One write:**
1. **Subject gate.** The new memory's answer-start key goes at the centroid of its whitened addresses. Its radius is just above the closest address in the *bank*. The bank holds every position of the background prompts, re-spelled sibling prompts, and every earlier memory. When the centroid collides, each phrasing gets its own key, optimised to be far from the bank.
2. **Conditional slots for later answer positions.** These open only if the same memory's subject gate opened earlier in the sequence (a causal running OR). No preserved sequence ever opens a subject gate, so these slots can use a wide radius. That gives fewer accidental openings and better recall under new phrasings.
3. Train only the new values, until the memory is recalled.
4. Add the memory's own positions to the bank, so later writes cannot touch it.

**Certificate.**
- Read queries depend only on frozen layers below the memory, so no preserved sequence opens a new gate. Its outputs stay **bit-identical** after any number of writes, with no replay. `tests/test_certified_slots.py` checks this with `torch.equal`.
- Deleting a memory deletes its slots, which is exact forgetting.
- Inputs outside the bank are protected statistically. For a sampled bank of N sequences, P(a new sequence opens any of K gates) ≤ K/(N+1). Section P2 of `research/LEADS.md` has the conformal argument and the plan for billion-parameter bases.

## 4. Prior art and what is new

Ideas we build on:
- context distillation (Askell 2021; Snell 2022);
- knowledge propagation by distillation (Padmanabhan 2023);
- on-policy distillation (GKD; OPCD 2602.12275; SDFT 2601.19897);
- sparse memory finetuning (2510.15103, 2604.05248, 2605.03229);
- "Language Models Need Sleep" (2606.03979);
- "Cortex: Consolidating Context into Parametric Memory" (2610.20399), which needs replay.

Prior art for separate keys and gated side memories:
- GRACE (2211.11031): codebook with a deferral radius;
- WISE (2405.14768);
- MEMOIR (2506.07899);
- REP / "Keys to Robust Edits" (2410.09338);
- BiSpace (2611.25861): centred external-encoder keys with a threshold gate;
- SERAC (2206.06520): scope classifier.

O'Neill et al. (2607.11020 v1) measured three things we design around:
- forgetting plateaus at 25–28% retention after 100 writes for study-style fine-tuning;
- frozen teachers beat self-teachers;
- capability damage tracks KL (ρ = 0.83).

**What is new in Medha:**
- radii certified against a stored bank of preserved sequences, giving bit-identical preservation that composes across writes;
- one key per answer position, with subject-conditioned (conjunctive) gates whose second stage is certified conditionally;
- the conformal extension to a sampled bank;
- the measurement that raw read queries are template-dominated while the whitened residual carries the subject.

The full trail is in `research/LEADS.md` and `research/LOG.md`.

## 5. Experiments

`medha/experiments/fact_stream.py` writes N new facts one at a time and tracks:
- retention of everything written so far (closed book);
- plasticity: whether the newest fact is learned;
- damage to the model's old facts. The probes for this are **held out** from every method's anchor and bank;
- in-context reading;
- optionally, recall under a question phrasing never written (`--unseen-template`).

Every method gets the same facts, anchor, and train-until-learned budget (`max_steps`).
