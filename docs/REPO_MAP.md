# Repository map

Each component is a package and each sub-component a sub-package or module. Every package's `__init__.py` docstring lists its parts; this page shows them all at once (generated from the docstrings).

```
medha/                         Medha: a small brain-like language model that keeps learning, stays private, and tests itself
    agent/                     The agent loop: trusted planning, quarantined input, user-added tools, sub-agents, privacy gate, ...
        agent.py               A minimal agent around Medha, following CoALA (Sumers et al. 2023) and CaMeL (Debenedetti et al. 2025)
        quarantine.py          Untrusted content (web pages, files, other people's messages) is stored as data, never obeyed
        tools.py               Tools the agent may call
    brain/                     Medha, the brain that ties every component together
        medha.py               Medha: the brain that ties every component together
        reports.py             What the brain returns: an answer with its provenance, and the report of one sleep
    compounding/               Certified Abstraction Compounding (CAC), Stage 1: does each new skill get cheaper to learn?
        abstraction.py         Sleep: mine verified solutions for abstractions, and admit only those that earn their place
        backends.py            Where completions come from
        dsl.py                 A procedural world of list programs: the Stage 1 domain for Certified Abstraction Compounding (CAC)
        library.py             The growing library of abstractions, with provenance and exact removal
        loop.py                One CAC run: wake (solve at the frontier) -> sleep (mine, admit) -> sealed evaluation, for N cycles
        metrics.py             Pre-registered endpoints for compounding (docs/experiments/CAC_STAGE1.md)
        presets.py             Ready-made configurations for each place the experiment runs
        sandbox.py             Running model-written code safely: the ground-truth verifier for CAC
        solver.py              The solver: write `solve(xs)` from input/output examples, optionally calling library helpers
    consolidation/             Consolidation: moving knowledge from episodic memory into weights (what happens during sleep)
        objectives/            What a write optimises
            base.py            The interface every write objective implements: the loss that puts a memory into the target
            dream.py           Dream distillation: the frozen original model reads the memory in its context (teacher), and the model ...
            supervised.py      Supervised finetuning on the memory's (question, answer) pairs
        replay/                Which earlier memories to rehearse while writing a new one
            base.py            Which earlier memories to rehearse while writing a new one: the interface
            none.py            No rehearsal
            uniform.py         Rehearse earlier memories chosen uniformly at random
            weakest_first.py   Rehearse the earlier memories the model is least confident about
        targets/               Where a write may change the model
            base.py            The interface every write target implements: which parameters a write may change, and how
            certified.py       Certified pattern-separated slots (CPS): Medha's write target
            full.py            Full finetuning: every weight may change (the naive baseline)
            lora.py            LoRA target: a write trains a low-rank adapter on top of the frozen cortex
            overlay.py         Private overlay target: like sparse slots, but into one owner's deletable overlay
            sparse.py          Sparse memory finetuning: a write trains only the memory slots most specific to the new knowledge (TF-IDF ...
        anchor.py              The drift budget: keep the model's answers on background prompts close to the pre-write model
        context.py             Everything one write needs to share between its target, objective, replay policy and anchor
        item.py                What gets consolidated: an item is a memory the model can read, plus questions it answers
        writer.py              A Writer performs one consolidation: target x objective x replay x drift anchor
    cortex/                    The cortex: Medha's slow, shared weights, and the fast weights that sit on top of them
        fast_weights/          Fast weights: changes on top of the shared cortex that can be switched on or off
            activation.py      Switching fast weights (LoRA adapters, slot overlays) on and off around a computation
            lora.py            LoRA adapters: a rank-r change to every linear layer (Hu et al. 2021)
            overlay.py         Private slot overlays: one owner's change to the memory slots, used only when serving that owner and ...
        memory/                The writable long-term store inside the cortex
            side_slots.py      Certified side slots: appended write-slots behind a whitened address and a hard gate
            sparse_memory.py   Sparse key-value memory layer: the cortex's writable long-term store
        pretrained/            Pretrained bases (Gemma 4, Qwen3, Llama, ...) as Medha's cortex
            model.py           A pretrained Hugging Face model (Gemma 4, Qwen3, Llama, ...) as Medha's cortex
            registry.py        Base models Medha is planned to run on, with the reason for each choice (checked Nov 2026)
            tokenizer.py       Adapter that gives a Hugging Face tokenizer the small interface Medha's code uses
        transformer/           Our own byte-level decoder-only transformer: the fast test bench for every mechanism
            block.py           One transformer block: attention, SwiGLU feed-forward, and optionally the sparse memory layer
            model.py           The slow cortex: a byte-level decoder-only transformer with one sparse memory layer
        backbone.py            What every cortex must offer the rest of Medha, whether it is our own small transformer or a ...
        layers.py              Basic layers: normalisation, rotary positions, and a linear layer that hosts fast weights
        loading.py             Load any saved cortex: our own transformer or a retrofitted pretrained base
    evolution/                 Self-evolution: Medha decides what to learn from its own experience, writes it, tests it, and keeps or ...
        evolver.py             The self-evolving sleep cycle: choose what to learn, write it, test it, keep it or undo it
        policy.py              Deciding what to learn: turn raw episodes into verified, prioritised learning candidates
    experiments/               Experiments that test Medha against other ways of learning continually
        fact_stream.py         Experiment: can a model keep writing new facts into its weights without forgetting?
        methods.py             The methods compared in the fact-stream experiment
    hippocampus/               The hippocampus: fast episodic memory, sharded by owner, recalled by reading into context
        episode.py             An episode: one remembered experience, with who it belongs to and where it came from
        retrieval.py           Finding the episode a question is about
        store.py               The episodic store, sharded by owner
    inference/                 Reading from a cortex: decoding, evaluation and answer confidence
        decoding.py            Reading from a cortex: decoding, exact-match evaluation, losses and answer confidence
    privacy/                   Privacy by design: per-owner shards and overlays, exposure tests, redaction, an outgoing-action gate
        exposure.py            Exposure test (Carlini et al. 2019, "The Secret Sharer")
        gate.py                Contextual-integrity check on outgoing content: an owner's private memories flow only to that owner
        redaction.py           Strip obvious personal identifiers before anything is marked shareable
    safety/                    Safety: a frozen test suite gates every self-update, and every version can be rolled back
        checks.py              Individual checks a self-update must pass: keeping behaviour, not leaking private data
        suite.py               The frozen test suite every consolidation must pass before it is kept
        versioning.py          Versioned snapshots of the cortex and overlays, so any consolidation can be undone
    training/                  Training before deployment
        pretrain.py            Pretraining: the whole cortex from scratch, or only a retrofitted memory layer on a frozen pretrained base
    utils/                     Shared helpers
        batching.py            Turning (prompt, answer) pairs and text into padded tensors with loss masks
        device.py              Device selection and parameter freezing
        losses.py              Masked losses and metrics
    world/                     A synthetic world of invented facts for controlled experiments
        facts.py               A synthetic world of invented facts for controlled experiments
        skills.py              A synthetic world of invented SKILLS: named procedures that must generalise to unseen inputs
    config.py                  All configuration in one place: the cortex, a single write (consolidation), and the brain
    tokenizer.py               Byte-level tokenizer
```

Outside the package:

```
scripts/      pretrain, experiments, summarise, demo, self-evolution and CAC runners, retrofit a pretrained base
notebooks/    Google Colab notebook (the whole pipeline on a GPU)
tests/        unit and integration tests (pytest)
research/     CPS research leads (LEADS.md), the full log (LOG.md), diagnostics
research_notes/  notes from the six self-evolution research tracks (~300 sources)
reports/      research reports
results/      experiment outputs (JSON, summary tables, plots)
docs/         ARCHITECTURE.md, RUNNING.md, REPO_MAP.md, experiments/ (pre-registrations)
```
