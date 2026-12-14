# Medha research leads — continual knowledge writes without forgetting (2026-11-29)

Status: **one lead meets all four stopping criteria (Lead 1).** Lead 2 meets (a), (c) and (d), but its prior-art margin is
thin. Lead 3 is a near-miss: the principle is published, and only a specific increment is left. The full trail (rounds
0–11, about 90 searches and fetches, the kill-searches, and the coordinator's results) is in `research/LOG.md`. The
diagnostics behind the numbers below are `research/diag_separability.py`, `research/diag_subject_gated_write.py` and
`research/diag_whitened_side_write.py`, all run on `results/base_world.pt`.

Notation: "bank" = the set of read-queries (at every position) of sequences we promise to preserve exactly: background
probes, reading-task sequences, every consolidated memory's probes, and optional self-generated "dream siblings".

---------------------------------------------------------------------------------------------------------------------

## Lead 1 — Certified Pattern-Separated Slots (CPS)

**Mechanism.** Leave the pretrained memory layer and every pretrained weight frozen. Each write appends a few
*side slots* `(kappa_j, theta_j, v_j)`. These are read through a second address, never through the native top-k:

    a(x)   = normalise( W (q(x) - mu) )        q(x) = the memory layer's own unit read-query (frozen layers below)
    out(x) = native_topk(x) + sum_j  1[cos(a(x), kappa_j) > theta_j] * v_j

- `mu`, `W` are the mean and ZCA whitening of the bank's queries. They are fitted once and then never changed, because
  changing them would void every certificate.
- For a new memory m: take m's addresses at each answer offset, using teacher-forced and on-policy continuations. Set
  one key per offset, `kappa` = the centroid over m's phrasings. Set the radius from the bank:
  `theta = max_b cos(a_b, kappa) + delta`, with delta = 0.02.
- The key is admitted only if every one of m's own addresses still clears `theta`. Otherwise, fall back to one key per
  phrasing, which gives a smaller radius.
- Train only the new `v_j`, using dream distillation or CE. Then add m's addresses at all positions to the bank.

**Certificate (exact, not approximate).** Read-queries depend only on frozen layers below the memory, so a bank
sequence's queries never change. Every side key sits strictly outside every bank query's radius, so no bank sequence
ever opens a side gate. Its logits are therefore bit-identical after any number of writes, and so is its greedy
decoding, by induction. Admitted writes never change an existing slot, so certificates compose. Deleting a write means
deleting its slots. That is exactly the "deleting the newer fact restores the old" property reported by Base Labs
(https://labs.baseten.co/articles/why-do-models-forget-facts-that-they-iteratively-learn).

**Why it should work: the failure it targets.**
- *Same-kind displacement through a shared readout.* A later fact of the same kind drops an earlier fact's true-answer
  log-prob by 25.6 nats, against 4.9 for an unrelated fact (Base Labs, above).
- *Intrusions.* 68.8% of wrong answers on forgotten facts contain a later fact's content (O'Neill et al. 2607.11020v3).
  "Interference is caused by the incoming write" (2607.11020v1 §7.2).
- *"Concentrated collision" forgetting* (Ren et al. 2609.33620).
- *Interference inside the memory.* A memory-only update method "interferes with itself" (2610.14921).
- *Our own background damage.* TF-IDF sparse writes damage background more than LoRA: dream-sparse+replay 0.63 retention
  / 0.59 background at 40 writes, against dream-lora+replay 0.80 / 0.80 (coordinator run).
- *Why naive exclusion fails.* The coordinator's raw-query exclusion (EDN) admitted zero keys. Read-queries at answer
  positions are dominated by template and byte position: the nearest bank cosine is 0.80–0.999. My diagnostics show
  that the subject is still present. After mean-centring, the same fact is the nearest neighbour across templates
  95% of the time at answer start and 82–98% at later answer bytes (chance is 0.5%). The whitened address removes the
  shared component, which is the dentate-gyrus decorrelation step, so separation becomes certifiable.

**Measured (CE value training, 200 steps, lr 0.1, seed 0, tiny cortex, FactWorld):**

| run | writes | retention | mean at-write | held-out template | bg in bank | bg held-out | reading | max \|dlogit\| bank | side slots |
|---|---|---|---|---|---|---|---|---|---|
| raw-query exclusion (coordinator EDN) | 3 | 0 | 0 | – | – | – | – | – | 0–3 |
| keys at subject positions only, no bank (pathway bound) | 3 | 0 | 0 | – | 0.64 | 0.61 | 1.00 | 18 | 18 |
| keys at all answer positions, no bank, no whitening | 3 | 0.33 | 0.89 | – | 0.46 | 0.42 | 0.99 | 16 | 45 |
| **CPS** | 20 | **0.950** | 0.950 | – | **1.000** | 0.953 | 1.000 | **0.0** | 132 |
| **CPS** | 100 | **0.817** | 0.817 | – | **1.000** | 0.867 | 1.000 | **0.0** | 670 |
| CPS, templates 0,1 trained; template 2 held out | 60 | 0.850 | 0.850 | **0.833** | 1.000 | 0.910 | 1.000 | 0.0 | 320 |
| CPS + 300 dream siblings in bank | 100 | 0.740 | 0.740 | – | 1.000 | **0.950** | 1.000 | 0.0 | 697 |
| CPS, whitening fitted on answer-region queries | 40 | 0.900 | 0.900 | – | 1.000 | 0.937 | 1.000 | 0.0 | 245 |
| same + 300 dream siblings | 40 | 0.800 | 0.800 | – | 1.000 | 0.977 | 1.000 | 0.0 | 246 |

At the coordinator's 40-write horizon, CPS gives 0.90 retention with background 1.000 in the bank and 0.937 held out.
The comparisons are sft-lora+replay 0.87 / 0.75 and dream-lora+replay 0.80 / 0.80. Fitting the whitening on
answer-region queries instead of all positions makes no measurable difference (0.900 vs 0.883 over the same 40 writes).

Retention equals at-write recall in every CPS run: no written fact was ever forgotten. Background inside the bank is
exactly preserved. For comparison, the coordinator's 40-write numbers are: dream-sparse+replay 0.63 retention / 0.59
background, and dream-lora+replay 0.80 / 0.80.

**Remaining failures, measured.**
1. *Leak into inputs not in the bank.* Held-out background drops 4.7 points at 20 writes and 13.3 at 100. Adding dream
   siblings to the bank (random unseen subjects × templates, answered by the frozen original model) cuts this to 5.0.
2. *Plasticity loss by crowding.* At-write recall falls from 0.95 (writes 1–20) to 0.75 (writes 81–100), and to 0.63
   with siblings. Radii shrink as the bank grows, and in about 40% of writes one answer offset, usually the
   EOS-predicting one, cannot be covered. This is a different mechanism from dormant-unit plasticity loss (Dohare et al.
   2306.13812; 2606.24752).
3. The value objective here was CE. Dream distillation is a drop-in objective but is untested with CPS.

**Closest prior art and the gap** (14 distinct prior-art searches; list in LOG.md rounds 1b, 2b, 3, 3b, 4):
- GRACE 2211.11031: a discrete codebook with a deferral radius on raw layer activations; the radius is adjusted on
  conflicts. *Gap:* the radius is not certified against a stored preserved-query bank, and raw activations collide
  (as we measured).
- "Keys to Robust Edits" / REP (Yan et al., ACL 2025, https://aclanthology.org/2025.acl-long.1099v2.pdf): native keys
  cannot be both robust and specific. REP adds a gated projection that separates edit keys from native representations,
  trained on whitened similarity. This is the closest work to our separate-address idea. *Gap:* it has no exact
  certificate and no per-position slots, and it is a dense locate-then-edit method.
- MEMOIR 2506.07899 (activations centred by an irrelevant-prompt mean, TopHash masks, overlap-threshold routing; masks
  of similar prompts overlap *by design*); WISE 2405.14768 (side memory + router); ALOE 2609.29269 (learned addresses
  from paraphrases + same-subject hard negatives, calibrated gate); HoReN 2605.08143 (Hopfield codebook, angular
  similarity). *Gap:* all are heuristic routers. None proves bit-identical outputs on a preserved set, and none is
  built on a native top-k memory layer with per-answer-offset keys.
- Cortex-Structural 2610.20399: appends k new SwiGLU channels per edit and freezes old ones, with no gating. It needs
  replay: without replay it reaches 40.5% after 25 subsequent edits, against >96% with replay. *Gap:* CPS's appended
  capacity is gated and certified, so no replay is needed.
- AlphaEdit 2410.02355 and BetaEdit 2605.09285: the null space is only approximate in dense layers and leaks. The
  AlphaEdit reproducibility study (2606.26783) finds the protection is bounded. *Gap:* with a hard gate, CPS's
  "null space" is exact.
- LLaVA-DyMoE 2603.27481 (routing drift: old tokens routed to new experts); Certified Mechanistic Edits 2610.03502
  (SMT/CROWN certificates for small networks and skill removal); EVK 2602.01977 (embedding perturbation to explore
  and preserve neighbourhoods).
- **What is new:** (i) an exact, compositional, finite-bank certificate for knowledge writes; (ii) the radius set from
  the bank's nearest match after whitening; (iii) one key per answer offset inside a native memory layer, trained by
  distillation; (iv) the measured result that raw read-queries are template-dominated while the centred residual
  carries the subject (95%).

**Falsifiable predictions** (main thread's fact_stream protocol, results/base_world.pt, seeds 0–2, 100 writes, same
step budget):
- P1, exactness: max |dlogit| on bank sequences = 0 at every write. Any non-zero value means a bug or a flawed premise.
- P2, retention: CPS retention ≥ 0.75 and ≥ at-write recall − 0.01 (no forgetting). Frozen-teacher dream-sparse+replay
  ≤ 0.55, and dream-lora+replay ≤ 0.72 (they are 0.63 and 0.80 at 40 writes).
- P3, background: in-bank background stays at base exactly (1.000), against 0.59 / 0.80 at 40 writes for sparse /
  LoRA. Held-out background drop ≤ 15 points without dream siblings and ≤ 6 points with 300 siblings.
- P4, generalisation: held-out-template retention within 3 points of trained-template retention.
- P5, kill switch: with `--no_whiten` the admission rate is about 0 and retention is about 0, which is the coordinator's
  EDN result. With whitening but the radius set without the bank (θ = 0.5 fixed), background in the bank drops by more
  than 10 points by write 20. Either failing to occur would mean the certificate is not what is doing the work.
- P6, the lead fails if: with dream distillation as the value objective, mean at-write recall at 100 writes is below
  0.60.

**Implementation sketch (about 130 lines against medha).**

```python
# medha/cortex/side_slots.py ---------------------------------------------------------------------------
import torch, torch.nn as nn, torch.nn.functional as F

class SideSlots(nn.Module):
    """Appended write-slots read through a whitened address and a hard, bank-certified gate."""
    def __init__(self, d_q: int, d_v: int):
        super().__init__()
        self.register_buffer("mu", torch.zeros(d_q)); self.register_buffer("W", torch.eye(d_q))
        self.register_buffer("keys", torch.zeros(0, d_q)); self.register_buffer("theta", torch.zeros(0))
        self.register_buffer("owner", torch.zeros(0, dtype=torch.long))
        self.values = nn.Parameter(torch.zeros(0, d_v))
        self.fitted = False

    @torch.no_grad()
    def fit_address(self, q):                      # once, before the first write; never refit afterwards
        self.mu = q.mean(0)
        C = torch.cov((q - self.mu).t()) + 1e-3 * torch.eye(q.shape[1], device=q.device)
        ev, U = torch.linalg.eigh(C)
        self.W, self.fitted = U @ torch.diag(ev.rsqrt()) @ U.t(), True

    def address(self, q):                          # q: unit read queries from SparseMemoryLayer.queries
        return F.normalize((q - self.mu) @ self.W, dim=-1)

    def forward(self, q):
        if self.keys.shape[0] == 0:
            return 0.0
        gate = (self.address(q) @ self.keys.t() > self.theta).to(q.dtype)
        return gate @ self.values

    @torch.no_grad()
    def grow(self, keys, theta, owner: int):
        start = self.keys.shape[0]
        self.keys = torch.cat([self.keys, keys]); self.theta = torch.cat([self.theta, theta])
        self.owner = torch.cat([self.owner, torch.full((len(keys),), owner, device=keys.device)])
        self.values = nn.Parameter(torch.cat([self.values.data, keys.new_zeros(len(keys), self.values.shape[1])]))
        return torch.arange(start, start + len(keys), device=keys.device)

    @torch.no_grad()
    def remove(self, owner: int):                  # delete a memory = delete its slots (certificates stay valid)
        keep = self.owner != owner
        self.keys, self.theta, self.owner = self.keys[keep], self.theta[keep], self.owner[keep]
        self.values = nn.Parameter(self.values.data[keep])

# in SparseMemoryLayer.__init__:  self.side = None
# in SparseMemoryLayer.forward, before return:   if self.side is not None: out = out + self.side(q)

# medha/consolidation/certified.py ---------------------------------------------------------------------
from ..utils import continuation_batch
from ..cortex import activate
from .targets import ParameterTarget

class Bank:
    def __init__(self): self.A = None
    def add(self, a): self.A = a if self.A is None else torch.cat([self.A, a])
    def max_cos(self, k): return (self.A @ k.t()).max(0).values          # per key

def read_q(model, prompts, conts, extras=()):
    b = continuation_batch(model, prompts, conts)
    with torch.no_grad(), model.record_slots() as mem, activate(model, *extras):
        model(b.inp)
    return mem.last_q, b.inp != model.tokenizer.pad, b.mask.bool()

class CertifiedSlotTarget(ParameterTarget):
    default_lr = 0.1

    def __init__(self, preserve_pairs, dreams=(), delta: float = 0.02):
        self.preserve, self.dreams, self.delta = list(preserve_pairs), list(dreams), delta
        self.bank, self._new, self._pending, self.owner = Bank(), None, None, 0

    def _pairs_q(self, model, pairs, extras):
        tok = model.tokenizer
        return read_q(model, [p for p, _ in pairs], [tok.encode(a) + [tok.eos] for _, a in pairs], extras)

    def prepare(self, ctx, rows):
        model, mem = ctx.model, ctx.model.memory
        if mem.side is None:
            mem.side = SideSlots(mem.keys.shape[1], mem.values.shape[1]).to(ctx.device)
        side = mem.side
        if self.bank.A is None:                                    # build bank + address once
            q, v, ans = self._pairs_q(model, self.preserve + self.dreams, ctx.student_extras)
            side.fit_address(q[ans])                               # whiten on answer-region queries
            self.bank.add(side.address(q[v]))
        if self._pending is not None:                              # previous memory becomes protected
            self.bank.add(self._pending); self._pending = None
        tok = model.tokenizer
        conts = [r.teacher_tokens or tok.encode(r.answer) + [tok.eos] for r in rows]
        q, v, ans = read_q(model, [r.prompt for r in rows], conts, ctx.student_extras)
        A = side.address(q)
        start = ans.float().argmax(1)
        n_off = int(ans.sum(1).min())
        keys, thetas = [], []
        for off in range(n_off):
            own = A[torch.arange(len(rows)), start + off]          # this offset, every phrasing
            k = F.normalize(own.mean(0), dim=0)[None]
            th = self.bank.max_cos(k) + self.delta
            if bool((own @ k.t() > th).all()):
                keys.append(k); thetas.append(th)
            else:                                                  # fallback: one key per phrasing
                for o in own:
                    th1 = self.bank.max_cos(o[None]) + self.delta
                    if th1.item() < 1 - 1e-4:
                        keys.append(o[None]); thetas.append(th1)
        self.owner += 1
        self._new = side.grow(torch.cat(keys), torch.cat(thetas), self.owner) if keys else None
        self._pending = A[v]                                       # all positions of m's probes
        self._side = side

    def parameters(self, model):
        return [model.memory.side.values] if model.memory.side is not None else []

    def mask_gradients(self):
        g = self._side.values.grad
        if g is not None:
            m = torch.zeros(g.shape[0], 1, device=g.device)
            if self._new is not None: m[self._new] = 1.0
            g.mul_(m)

    def changed_params(self, model):
        s = model.memory.side
        return 0 if s is None else s.keys.numel() + s.values.numel()

    @torch.no_grad()
    def verify(self, model, logits_before, pairs):                 # the certificate, as a test
        tok = model.tokenizer
        b = continuation_batch(model, [p for p, _ in pairs], [tok.encode(a) + [tok.eos] for _, a in pairs])
        return (model(b.inp) - logits_before).abs()[b.inp != tok.pad].max().item()
```

Wire it in with `Writer.build(..., target="certified")`, using anchor_weight 0 and replay "none". Note: the writer
rebuilds the optimiser each write, which matters because `values` is re-created by `grow`. Elastic width and
think_steps > 1 change the read-queries, so each mode needs its own bank, or CPS is restricted to width 1.0 and
think_steps 1.

**Experiment to run (about 2 CPU-hours).** Run the fact_stream protocol with 100 writes and seeds 0–2. Compare
{medha default, dream-sparse+replay, dream-lora+replay, CPS-CE, CPS-dream, CPS-dream+300 siblings,
CPS-dream --no_whiten, CPS with fixed θ}. Add two columns: held-out background (background facts 200–299 kept out of
the bank) and held-out template. Log per write: admission, uncovered offsets, side slots, and max |dlogit| on the bank.

---------------------------------------------------------------------------------------------------------------------

## Lead 2 — Pathway pretraining: make subject positions writable, so CPS needs about 2 slots per fact instead of 6.7 and stops crowding

**Failure targeted.** CPS has to write at every answer byte. A write at the subject positions (last key byte plus answer
start) gives at-write recall 0, even with no bank constraint: CE only falls from 5.5 to 2.4 (diag_subject_gated_write).
The frozen downstream layer never learned to *read* an attribute from the subject position. Yet those positions are
the *separable* ones. The optimised-key max-min margin is +0.032 at the last key byte (10/12 admissible) and +0.045 at
answer start (11/12), against −0.05 to −0.06 at template, key-interior and later answer bytes (diag_separability).
Because answer-byte queries are crowded, plasticity decays from 0.95 to 0.75 over 100 writes.

**Mechanism.** Pretrain the cortex on an augmented FactWorld, following Physics of LMs 3.1 (2309.14316): knowledge is
extractable only if augmented, and is then linearly encoded at entity-name tokens. Use 8+ templates, including
attribute-first and shuffled forms such as "{v} is what {k} maps to" and "{k} ... ={v}", and multi-fact documents. The
attributes then have to be stored at, and read from, the subject positions. Then run CPS with keys only at
{key-last, answer-start}.

**Prior art and gap.** Physics 3.1 covers pretraining augmentation and probing, not continual writes. "Write Facts the
Way Models Read Them" (Legible, 2611.01519) writes at the layer and position where the second hop reads the bridge
entity. Editable Neural Networks (Sinitsin et al. 2020, id from memory 2004.00345) pretrains for editability. Gradient
localization (2411.04448) finds that entity spans give 4–15× larger gradients in early and middle layers. Ordo-M
(alphaXiv, no arXiv id) and EngramEdit 2610.10533 use entity- or n-gram-addressed memory. *Gap:* none measures the
"pathway bound" (whether a single subject-position write can drive the answer). None combines augmentation-pretraining
with certified subject-addressed slots. The prior-art margin is thin. Three of the five searches hit close neighbours.

**Prediction.** Compare a cortex pretrained with augmentation (same steps) against the current base, on 100 writes:
- the subject-only pathway bound rises from 0 to ≥ 0.7 at-write;
- CPS uses ≤ 3 side slots per fact (against 6.7);
- at-write recall over writes 81–100 stays ≥ 0.90 (against 0.75);
- held-out-template retention rises by ≥ 5 points;
- background is unchanged (in-bank exact).
If the pathway bound stays below 0.3 even with augmentation, the lead is dead.

**Implementation sketch (about 40 lines).** Add `AUG_TEMPLATES` to `world/facts.py`, and an `aug` flag in
`pretrain_pairs` that samples from them. In `CertifiedSlotTarget.prepare`, add an option to `positions=("key_last",
"answer_start")` that takes `own` at `s+len(key)` and `P` (the index logic is in diag_subject_gated_write.py).

---------------------------------------------------------------------------------------------------------------------

## Lead 3 (near-miss) — Sibling-Subtracted Teacher (SST) for dream distillation

**Mechanism.** The teacher's target is the context effect minus its prompt-independent part, estimated on sibling
prompts (same template, different subject, same continuation prefix):

    l*(·|x,y<t) = l_T(·|m,x,y<t) − λ·mean_{x'}[ l_T(·|m,x',y<t) − l_T(·|x',y<t) ]

**Failure targeted.** Privileged-information teachers pull targets toward the in-context content (bias score 0.52;
55.4% of the loss falls on stopwords; "Privileged, but Biased", 2608.04794). A student that never sees the context can
only learn that bias as an unconditional shift. This is plausibly one source of the intrusions (2607.11020v3) and of the
finding that distillation retains worse than varied SFT (27–31% vs 46% at 20 writes, 2607.11020v3).

**Prior art.** Contrastive self-distillation, which attracts toward a correct-solution teacher and repels from an
incorrect-solution teacher so that shared shifts cancel (2609.21561). Also CPSD 2611.31932 (the with-vs-without-context
direction, reversed for unlearning), RoCo-ACE 2607.24771 (reweighting by a with/without-reference contrast), COPD
2607.19046, MixSD 2605.16865, CAD 2305.14739, and Legible's same-relation locality constraint (2611.01519). *Increment
left:* subtraction on sibling *prompts* (not alternative contexts), aimed at same-kind intrusion in sequential knowledge
writes.

**Prediction.** First, a pre-test: teacher priming PI = E[log p_T(o_m|m,x') − log p_T(o_m|x')] > 1 nat on the first
answer byte. Then, under the SMF target, SST cuts the intrusion rate by ≥ 50% and adds ≥ 10 retention points at 100
writes. Under CPS it adds ≤ 2 points, because CPS already blocks the readout path. About 40 lines in
`DreamDistillation.loss`.

---------------------------------------------------------------------------------------------------------------------

## Killed candidates (and what killed them)

| candidate | killed by |
|---|---|
| EDN v1: raw-query exclusion of appended slots | coordinator measurement plus diag_separability: 0 admissible keys; raw margins −0.6 to −0.96 |
| Readout null-space projection of slot values | analysis: dv_j enters every co-reader additively, so it reduces to slot choice |
| Own-input snapshot anchor (store logits at gate time, replay them) | DER/DER++ 2004.07211 |
| Interference-targeted replay via slot overlap | MIR 1908.04742 (only a cheap proxy is left) |
| Sibling-contrast distillation loss (teacher-with-m on same-relation prompts) | Legible 2611.01519 same-relation locality constraint; ROME/MEMIT-style neighbourhood KL; risk of teacher priming |
| Append dense capacity per write | Cortex-Structural 2610.20399 (and it needs replay: 40.5% without) |
| Key-allocation codebook with hard negatives | GRACE 2211.11031, ALOE 2609.29269, HoReN 2605.08143 |
| Subject-position addressing alone | pathway test (recall 0); Ordo-M / EngramEdit 2610.10533 for the addressing idea |
| Composition-at-write | Legible 2611.01519; two-hop curse 2411.16353 |
| TTT/Titans as the long-term store | "What should Titans forget?" (NeurIPS 2026): memories clear nearly every chunk |
| Sibling-IDF as a *replacement* background | SMF 2510.15103 §6: a same-domain background gives "significantly more forgetting"; it survives only as a multiplier (folded into CPS dreams) |
| Query whitening at pretraining for collapse | Lample 2019 query BatchNorm (1907.05242) and the coordinator's anti-collapse fixes; it is now used only as CPS's separate address |

## Cross-field takeaways that shaped the leads (details in LOG.md rounds 5–11)

- **CLS** (Kumaran, Hassabis, McClelland 2016): schema-inconsistent facts, which FactWorld's random values are, need an
  isolated fast store. CPS side slots are that store.
- **Dentate gyrus** (Santoro 2013): decorrelate before storing. Whitening is that step, and it is what made
  certification feasible.
- **Engram allocation** (Josselyn & Frankland 2018, PubMed 29709212): memories are allocated to *available* units
  rather than best-matching ones. That is the CPS append rule.
- **Delta-rule capacity** (Schlag et al. 2102.11174): at most d orthogonal keys, so additive writes into shared slots
  must collide. CPS capacity scales with the number of slots, not with d.
- **Capacity is not our limit** (Physics 3.3, 2404.05405: about 2 bits per parameter, roughly 2.4 Mbit for 1.2M
  parameters against roughly 5 kbit of facts). Our limit is addressing.
- **Physics 3.1 (2309.14316)** explains the pathway failure, which motivates Lead 2.
- **Merging literature** (TIES, DARE; PS-LoRA 2512.08960; Audit-before-merge 2611.10684, where a naive merge costs 10.5
  points on GSM8K): merge-per-write inherits sign conflicts. CPS never merges, and a write is deleted by deleting its
  slots.

## Open questions

1. **Crowding.** Can radii be made per-offset adaptive, keys clustered with k-means over on-policy samples, or a
   conjunctive address used (offset query concatenated with an answer-start summary)? Any of these could stop the
   plasticity decay without Lead 2. This is the most important open measurement.
2. **The dreams trade-off** (held-out leak 13.3 → 5.0 points, at a cost of 8 retention points). Can the bank hold
   leak-triggering dreams found *during sleep*? That means sample, detect gate openings, then add to the bank only the
   dreams that fire, instead of 300 fixed siblings.
3. **Supersession / reconsolidation.** CPS protects old answers even when a new fact should overwrite them. One rule is
   to compare the teacher with [n; m] in context against the teacher with n alone. On disagreement, delete n's slots
   (`SideSlots.remove`) and its bank entries.
4. **Scale.** The bank grows by about 13 queries per probe. At real scale this needs an ANN or product-quantised max-cos
   query, and a region certificate (cosine-cap margins, cf. 2610.03502) rather than a finite set.
5. **Whitening.** Does a fixed W, fitted on the initial bank, stay a good separator once hundreds of new facts shift the
   query distribution? W cannot be refit without re-certifying every slot.
6. **Unread paper: now read.** 2611.25861 is BiSpace. It overlaps CPS on the separate centred address and the
   threshold gate, but has no certificate. See Phase 2, P1.
7. **Unverified numbers.** The O'Neill numbers we quote (25–28% plateau at 100 writes; frozen teacher 54% vs 21%;
   rho = 0.83) appear only in v1 (2607.11020v1). v3 revised the text.

---------------------------------------------------------------------------------------------------------------------

# Phase 2 (2026-11-29, later) — CPS open problems: ranked, falsifiable recommendations

This builds on the main thread's results with CPS in code (medha/consolidation/targets/certified.py and
medha/cortex/memory/side_slots.py):
- protocol B, seed 0, cps-sft, 100 writes: retention 0.983, at-write 0.983, held-out background 0.92, reading 1.00;
- cps-dream, 40 writes: 0.97 / 0.97;
- bit-identity of the bank, and of earlier memories, is proven with torch.equal.

The new diagnostics are research/diag_conformal_bank.py and research/diag_conjunctive_gate.py. Rounds 13–18 are in
LOG.md.

## P1. Prior-art status (updated)

- **BiSpace** (2611.25861, read via alphaXiv) is the closest work. It uses a frozen external sentence-encoder key,
  centred and renormalised, Hopfield retrieval, a *global heuristic* threshold gate, and a sparse value at the last
  prompt token. It reaches 16K edits, and gives no guarantee.
- **REP** (2410.09338, ACL 2025) adds an adapter to the FFN keys, with a gate threshold of 0.9 and an aggregation loss
  on whitened similarity. It trains only on same-subject keys: no negatives, no guarantee, no sequential editing.
  Locality falls as far as 92.5 → 76.4.
- **Consequence:** "a separate, centred or whitened address with a threshold gate" is prior art (BiSpace, REP, WISE,
  GRACE). CPS's novel residue is:
  - (i) a radius *certified against a stored preserved bank*, giving bit-identical preserved sequences that compose over
    writes;
  - (ii) keys on the memory layer's own per-answer-offset queries;
  - (iii), new in Phase 2: conformal and conditional certification (below).
- The paper should be framed around (i)–(iii), not around the separate address.

## P2. Scaling the bank to Gemma 4 E4B (d=2560, billions of preserved tokens)

**Recommendation: a conformal sampled bank behind a recall-guaranteed ANN index.**
- Sample N preserved *sequences* from the deployment mix: pretraining-like text, the owner's chat history, background
  probes and siblings. Store their whitened addresses at every position.
- Make the address a fixed random orthogonal projection of the whitened query to r = 256 dims. The gate is computed in
  that space, so the certificate stays exact on the sample.
- Index it with 1-bit RaBitQ-style codes plus exact rerank, queried through PQR-Search (2611.07579). That gives
  Pr[miss of the true max] ≤ δ_ann per query, without distributional assumptions.
- Set θ = max + δ.

**Bound.** For a preserved sequence drawn from the same distribution, P(it opens any gate) ≤ K/(N+1) + K·δ_ann. The
first term is the rank or conformal argument (Bates et al. 2104.08279). Calibration-conditional: ≤ K·ln(1/d)/N with
probability 1−d.

**Evidence (tiny cortex, no training).**
- The per-key open rate × (N+1) is 0.40–0.74, so the bound holds and is 2–3× conservative.
- The any-gate rate falls from 0.947 to 0.238 to 0.103 at N = 75, 600 and 1200. Empirically, any-gate ≈ 0.36·K/(N+1).
- Price: centroid-key admission falls by about 0.04 per doubling of N.

**Killed alternatives.**
- Sound coresets (farthest-point sampling): the covering radius is 0.51 cosine even at 4096 of 23.6k vectors, so
  nothing would be admissible.
- Sketches: they answer frequency queries, not max-inner-product queries.
- LSH or HNSW without per-query guarantees: average recall 0.99 still leaves 5–19% of queries below 0.99 (2611.07579).

**Numeric prediction.**
- Gemma 4 E4B, F = 2,000 facts, conjunctive gates (P4) so K_eff ≈ 1–2 subject keys per fact (K ≈ 3,000), and
  N = 2×10⁵ sequences × 256 tokens = 5.1×10⁷ vectors: 1.6 GB of codes plus about 26 GB fp16 rerank store on SSD.
- The predicted gate-open rate on held-out preserved sequences is ≈ 0.36·3000/2e5 = **0.54%**, with a bound of 1.5%,
  plus K·δ_ann ≤ 0.3% at δ_ann = 1e-6. Each key's max query is about 26× faster than a FAISS exhaustive scan.
- Falsified if the measured open rate exceeds the bound.

## P3. Held-out leak (background 0.92 at 100 writes)

**Recommendation, ranked.**
1. Conjunctive gates (P4). Only one subject key per fact can leak unconditionally.
2. Grow N following the conformal law.
3. Keep δ as the explicit generalisation-vs-locality dial. GRACE found the same trade-off, uncalibrated: a larger ε
   generalises better but lowers TRR (2211.11031).

**Evidence.** Gate-level leak on held-out preserved sequences fell from 0.082 to **0.015** (5.5×) with conjunctive
gates, on the same bank (N = 600) and the same 28 admitted facts.

**Prior-art status.** Radius-from-quantile is standard in OOD detection (kNN-OOD, Mahalanobis) and conformal outlier
testing. GRACE, WISE and BiSpace thresholds are heuristic. A radius calibrated on a preserved bank, with a stated leak
bound, was not found.

**Numeric prediction.** Protocol B, seed 0, 100 writes, same bank:
- held-out background rises from 0.92 to **≥ 0.97** with conjunctive gates;
- doubling the sibling bank then adds about +0.01 more;
- retention stays within 1 point of 0.983.

## P4. Paraphrase generalisation: subject-conditioned conjunctive gates

**Mechanism.**
- Each fact gets a *subject gate*: its answer-start key (offset 0), with an unconditional bank-certified radius. Its
  value is that offset's slot.
- The offset gates (j ≥ 1) open only if the same fact's subject gate opened earlier in the sequence: a causal running
  OR, which costs one `cummax` over positions in `SideSlots.forward`.
- Their radius is certified only against bank sequences that open the subject gate, usually none. So
  θ_j = max(conditional max + δ, floor), with floor = 0.8.
- Exactness is kept, because every bank sequence either never opens the subject gate or is checked conditionally.

**Evidence (keys fitted on 2 templates, the 3rd unseen).** Full coverage of the unseen template rose from 0.82 to
**1.00** while leak fell from 0.082 to 0.015. Floors from 0.6 to 0.8 give the same result. A floor of 0.9 is too narrow
(0.71).

**Prior art.**
- Scope-then-answer gating exists: the SERAC scope classifier (2206.06520), BiSpace's prompt-level key, and MEMOIR's
  prompt-level mask.
- REP's aggregation loss is a complementary way to widen the subject gate.
- *Gap:* conditional certification of the second stage against the bank. It is also the neuro-analogue of co-allocating
  one subject engram to many facts (Josselyn & Frankland 2018).

**Numeric prediction.** In the main code, writing with templates {0,1} at 100 writes:
- recall on template 2 is **≥ trained-template retention − 2 points**, against about −5 for plain CPS (0.833 vs 0.850
  at 60 writes in Phase 1);
- side slots per fact fall by about 10% at most, since the offset keys remain.

**Implementation.** About 30 lines:
- `SideSlots`: add `subject` (bool) and `parent` (owner) buffers;
- `forward`: compute `open_s = (A @ K_s.T > θ_s)` then `cummax` over T;
- each offset gate is `(A @ K_o.T > θ_o) & open_s[..., parent]`;
- `CertifiedSlotTarget.prepare`: compute θ_o over bank sequences filtered by `open_s`.
  This needs the bank stored *per sequence* (an offsets tensor), not flattened.

## P5. Distillation into CPS: use teacher-forced value fitting, and use on-policy samples only to place keys

**Evidence.** O'Neill v3 (varied SFT 46% > on-policy 27–31% > off-policy 13%). APD 2611.00852 (on-policy distillation
under-injects document knowledge). Supervision fidelity decay 2605.30833 (the teacher signal degrades on drifted
prefixes). And the CPS-specific mechanism: a gated slot gets gradient only where its address clears θ. On-policy
continuations that leave the teacher path open no gate, or the wrong one.

**Numeric prediction.**
- cps-dream vs cps-sft, same seed, 100 writes: |Δretention| ≤ 2 points, at about 2× the write compute.
- Adding the student's top-2 sampled continuations as *extra key candidates* (not as loss rows) raises at-write recall
  on sampled-decoding evaluation by ≥ 3 points.
- If dream beats sft by more than 3 points, this recommendation is wrong.

## Updated ranking

1. **CPS + conjunctive gates + conformal bank.** It meets all four criteria. The novel residue is the certificate and its
   conformal or conditional extension. The decisive test is P3 and P4 in the main code.
2. Pathway pretraining (Lead 2): unchanged.
3. SST (Lead 3, near-miss): unchanged.


---------------------------------------------------------------------------------------------------------------------

## Phase 3: the main-thread implementation (2026-11-29)

CPS is implemented in `medha/cortex/memory/side_slots.py` and `medha/consolidation/targets/certified.py`. It differs
from the Phase 1 sketch in five ways:
1. Keys cover *all* answer offsets, not only the wrong ones. A write at one offset changes later offsets through attention.
2. When a centroid key collides, each phrasing gets its own key, optimised by Adam to maximise own cosine minus the
   soft-max bank cosine.
3. Conjunctive subject gates (P4), with stage-2 radius max(own-other-positions + δ, 0.8).
4. A two-position address: [whitened(t), whitened(t−1)].
5. Train-until-recalled (≤ 60 steps), applied to every method.

Results (protocol B, 100 writes): `results/final`.
- Medha, 6 seeds: retention 0.996 ± 0.004 and held-out background 0.971 ± 0.013. On untouched seeds 3–5: 0.999 / 0.971.
- SFT-LoRA+replay: 0.706 / 0.158.

Checks against the Phase 1/2 predictions:
- **P1 (exactness): holds.** Bank logits stay bit-identical (unit test).
- **P2 (retention ≥ 0.75, no forgetting): holds.** 0.996, and retention equals at-write recall.
- **P3 (held-out background ≥ 0.97 with conjunctive gates + bank growth): holds at the boundary.** 0.971.
- **P4 (unseen template within 2 points): not met.** It was −3.8 points, measured on the one-position CPS version
  (0.947 vs 0.985). It has not yet been measured with the final two-position address.
- **P5 (|dream − sft| ≤ 2 points): holds.** They are identical to 3 decimals.

Measured trade-offs:
- Each doubling of sibling copies raises held-out background by about 3 points and costs about 1–4 points of
  plasticity with a one-position address. The two-position address removes most of that plasticity cost: with
  48 siblings, plasticity is 0.99–1.00.
- Delta = 0.05 hurt plasticity without helping background.

Next: the P2 bank-scaling design on Gemma 4 E2B/E4B (`scripts/retrofit_base.py`), and the unseen-template test with
the final address.


---

## Lead 4 (2026-11-30) — WACS: World-Anchored Certified Self-Play

Source: the "self-evolving intelligence without human intervention" research report (about 60 sources).

**The measured failure.** Ungrounded self-play collapses. R-Zero on Qwen3-4B peaked at iteration 2, and its pseudo-label accuracy fell from 79% to 63%. Corpus-grounded self-play did not collapse: SPICE took Qwen3-4B-Base from 35.8 to 44.9, and its no-corpus ablation stalled.

**The rule.** Learn on your own only what the world can check:
- tier A, execution;
- tier B, time-resolution;
- tier C, independent source clusters.

Self-consistency is never a tier.

**Medha's advantage.** No prior self-evolving system writes into a store that is exactly reversible with a certificate. CPS + CSE make automatic rollback exact, so an unattended mistake is bounded to its slots.

**Implemented:**
- `medha/grounding` (oracles, independence clustering, era arithmetic);
- `GroundedPolicy`;
- `medha/curriculum` (learning-progress bandit; cells need an oracle);
- `medha/verification` (weak-verifier ensemble, Learn-then-Test);
- `medha/safety/sentinel.py`;
- `medha/autonomy` (hash-chained ledger, the unattended loop);
- tests, including copy injection and exact rollback.

Pre-registration: `docs/experiments/WACS.md`.

## Audit (2026-11-30) — the "CAC-SEI v2" spec

Source: a literature check of the spec (about 40 sources; DreamCoder, Stitch, LILO, ReST-EM, Stream of Search, CodeT, DGM, STOP, Berlot-Attwell compute-matched re-evaluations).

**Kept and implemented as orchestrator code, not as a prompt:**
- the external-verifier gate;
- held-out measured compression, `compounding/mdl.py`;
- the source-coding guardrail, `compounding/structure.py`, which measures against a shuffled null;
- behavioural non-redundancy, `compounding/equivalence.py`;
- reject-only model tests, `compounding/harness.py`;
- measured η with stop rules, `compounding/compile_metrics.py`;
- bounded heuristic self-tuning adopted only by sealed, compute-matched A/B tests with Holm correction, plus hash-protected evaluator code (`autonomy/heuristics.py`).

**Rejected:**
- The uniform log2(|V|+1) penalty. It is the wrong MDL accounting.
- s_{g+1} = s_g + η·G_g as a law. It is true by definition. η is measured, pre-registered as a lower bound, and expected to decay.
- Model-written "MDL proofs", and model-written tests as admitters.
- Model-chosen counterfactual tasks as adoption evidence. In DGM, agents hacked their own hallucination detector; in STOP, improvers disabled the sandbox in about 0.4% of attempts.
- Cross-domain isomorphism as a gate. There is no evidence for it, so it is kept as a label only.
- Canonical-only distillation traces. Evidence is mixed, so trace format becomes an experimental arm.

**Found in our own code:** the CAC Stage 1 stream was i.i.d., with no latent routines (Amendment 2 in `docs/experiments/CAC_STAGE1.md`).

## Lead 5 (synthesis, 2026-11-30) — the compounding thesis: what "unbounded" would have to mean, and the test

Every self-improving LLM loop in the literature stops compounding within a few generations:
- R-Zero after about 3 iterations;
- ReST-EM after 1–2;
- DGM and HGM bounded by a frozen base model.

Library learning often vanishes at matched compute. Three ceilings recur:

1. **Information runs out.** A closed loop recycles its own beliefs.
2. **Learning interferes.** New skills or facts erode old ones, so systems avoid writing.
3. **Test-time gains do not transfer.** Search and library gains do not compile into the weights, and compiling them causes collapse (η decays).

Medha's leads each remove one ceiling, and together they form a single loop:

| Ceiling | Lead that removes it | Status |
|---|---|---|
| Information | WACS: grounded tiers (execution, time, independent corpora) supply new bits every cycle | implemented, tiny-model tested |
| Interference | CPS + CSE: certified, exactly reversible writes with transactional self-tests | implemented, tested |
| Transfer | CAC (certified library on structured streams) → CEI-LCG compile, run under **CAC-R**'s reach-preserving rules (`reports/CAC at scale.md`, simulator v2–v13) | CAC implemented; compile step **not yet** |
| Unsafe self-modification | Sealed sentinel, hash-protected evaluators, bounded heuristics via sealed A/B | implemented |

**How the leads line up with CAC-R's five conditions** (`research_notes/CAC at scale/unbounded_conditions.md`). In the simulator, each condition is necessary: drop any one and the share of the oracle s_t falls.

| CAC-R condition | Provided by |
|---|---|
| C1 reach (amplification margin) | CEI-LCG amplify stage; wake budget k× deployed, charged in the compute ledger |
| C2 reach preservation (compile with a floor; gate on pass@k coverage, not just pass@1) | compile step with a KL anchor to base; `CollapseGuard(coverage_before, coverage_after)` |
| C3 tracking (recency-weighted compile) | compile corpus weighting (to implement) |
| C4 absorption ≥ arrival | CAC admission throughput. **Open:** the binding constraint for a learned system. Coverage of hierarchical worlds still decays after about g5 |
| C5 certified learning signal | WACS tiers. Exact (A) or time (B) verifiers; for anything else, external audit. Self-agreement never counts (simulator: zero effect) |

The simulator gives the best current evidence that the integrated design can be non-saturating: with C1–C4 met, the share of the oracle stays flat at 0.87–0.93 for 10 generations. It also locates the remaining research problem in C4: learned absorption of hierarchical structure.

**The claim to test.** It is not "unbounded intelligence", which is unfalsifiable. It is a **compounding horizon**: the number of consecutive generations g with all three of the following.
1. The sealed solve rate rises (paired bootstrap lower bound > 0).
2. η̂_g has a lower bound > η_min.
3. β < 0 on newly entered domains.

All three are measured at matched compute against the best non-compounding baseline (fine-tuned sampling). The published state of the art is a horizon of about 1–3.

**A breakthrough would be a horizon ≥ 10 at 4B scale that grows with model size** (Rungs 1→3 in `docs/VALIDATION_AT_SCALE.md`).

**What falsifies it:**
- the horizon stays ≤ 3; or
- the compounding arm never beats compute-matched sampling; or
- compiling destroys diversity (CollapseGuard fires at g = 1).

**Next implementation step:** the CEI-LCG compile step, with CAC-R's rules:
- an amplification margin;
- a KL/entropy floor to base;
- a pass@k coverage gate;
- a recency-weighted corpus;
- an audit share where the verifier is not exact.
1. Restart from base.
2. Train on tier-A traces from the latent CAC stream, with trace format (canonical / full-search / mixed) as an arm.
3. Measure η with `compile_metrics.estimate_eta`.
4. Retire library entries the compiled weights now cover, judged by non-inferiority on sealed tasks.
   Block the step if `CollapseGuard` fires: η, diversity, capability, or reach (coverage).
5. Switch domain when the learning-progress bandit shows the cell has flattened.


## Research-notes review (2026-12-01): CAC-R and the self-evolution loop are now in code

What moved from the simulator and the reports into `medha/`, and what is still open, is in `research_notes/CAC at scale/in_code.md`:

- **Compile step:** tracking corpus, reach-preserving distiller, and a generation gate with a pass@k coverage criterion.
- **Wake and sleep in the CAC loop:** amplification margin, absorption capacity, hard-won recency mining, and the structure gate that does channel selection.
- **Intrinsic channel:** laws discovered by execution, admitted through an amortised gate.
- **Domain gate:** a domain is admitted only with an externally certified verifier.
- **WACS evidence budget:** a failed external audit revokes the write and every write that shares a source with it.

The binding constraint is unchanged: C4, a learned absorber that keeps pace with how fast new structure arrives. Next candidates: anticipatory composition, frontier-targeted amplification, and absorption compute scaled to the measured arrival rate.


## Literature sweep 2k (2026-12-01): five leads, one already tested and falsified

Notes: `research_notes/Literature sweep 2k/`. The sweep reached about 45 primary papers, not 2,000, and says so.

- **Lead 1, orphan-driven parent abduction** (C4). Implemented (`compounding/abduction.py`) and tested (`research/absorption_experiment.py`, 5 seeds × 12 generations).
  - It does **not** beat its compute-matched control.
  - Wake search two levels deeper (CAC-R's amplification margin) holds a share of the oracle of 0.84–0.94 at 1/7 of abduction's compute.
  - Plain mining decays to 0.54, and 3× more candidates changes nothing.
  - So the cheapest absorber is **reach**.
  - Still open: worlds whose parents are too deep for any affordable wake search.
- **Lead 2, schema-consistency routing** (C4/C3). Implemented (`compounding/schema.py`) and tested (`research/schema_experiment.py`, 10 seeds).
  - Routing works as the theory predicts: 94% accurate, consistent items learned fast, interference cut about 7×.
  - But it is **worse than random routing** on the pre-registered combined score (+0.046 [+0.020, +0.067]). **Falsified.**
  - At matched compute, interleaved replay starves new-dimension items.
  - In Medha, CPS slots already give exact non-interference at no replay cost.
- **Lead 3, compile without collapse** (C2/C3). Implemented in `compile.py`: an accumulating ledger corpus, targeted KL (`kl_top`), and sealed-A/B-gated reference resets. A 2×2 factorial on Qwen3-4B at Rung 1 is next.
- **Leads 4–5, growth on saturation and a partially connected archive.** Deferred, with the reasons in the notes.


## Literature sweep 2 (2026-12-01): making reach cheap

Notes: `research_notes/Literature sweep 2/`. About 45 primary works were covered. A real 2,000-paper crawl is available as `research/literature_crawler.py`, for a machine that can reach OpenAlex.

**Lead 1, a self-distilled search policy** (C1/C4). Implemented (`compounding/policy_search.py`) and tested (`research/reach_experiment.py`, 10 seeds × 12 generations, equal per-task budgets).
- A bigram policy refit on certified programs raises the late share of the oracle by +0.09 at both budgets; the 95% CI is [+0.002, +0.184] at budget 600.
- The growth of search cost with depth falls 27–44%.
- It reaches 95% of unlimited search's share with about 9× less compute.
- **Not falsified. The first lead in four that survives its compute-matched control.**
- It is the cheaper form of the one thing that has worked so far: reach.

**Lead 2, library-built subgoals.** Falsified as pre-registered: on deep tasks it scored −0.045 [−0.102, −0.005] against the policy at budget 600. The probe was weak, though: the library already compresses deep tasks.

**Added:** plasticity telemetry for the compile gate, and a generation–verification gap check (`verification/gap.py`) that decides where self-verification may be trusted.

**Still queued:** verifier construction, learning-progress depth allocation, and the novelty gate.


## The real 2k+ sweep (2026-12-01): 7,413 papers crawled on GitHub Actions

Notes: `research_notes/Crawl 2k/`. Raw data is on the `crawl-results` branch. 755 papers are core (unbounded self-evolving intelligence), 557 of them from 2026.

**What the field shows.** Open-ended recursive self-improvement is bounded on every measured axis. A 1,250-paper survey says so, and a robot study shows no verified recursive gain. Cheap baselines match self-improvement methods at about a third of the tokens ("The RSI Tax"), and verification dominates the cost. Self-evolution erodes earlier capabilities.

**Medha's record so far.** Of 6 leads tested against compute-matched controls, 2 survive:
- amplification margin (reach);
- a self-distilled search policy.

That pattern matches the field.

**Tested from the crawl: online multi-round FDR for adoption gates.** Falsified: LORD++ starves adoption. Greedy gates do cause false evolution (about 11 harmful and 79 useless adoptions in 300 rounds), but Medha's existing per-round sealed A/B already has zero harmful adoptions.

**Next, ranked:**
1. Grafting vs distillation in the compile step (Rung 1).
2. Self-improvement memory for the heuristic proposer.
3. Generated executable environments with privileged-information regret.
4. A population with shared certified experience, vs K× compute.
5. An anytime-valid stopping rule per cell.


## Literature sweep 3, and integration (2026-12-01)

Notes: `research_notes/Literature sweep 3/`.

**Tested and falsified:**
- **LTS-loss search policy:** worse than or equal to the counted bigram (−0.055 [−0.102, −0.013] at budget 150).
- **Consensus + Learn-then-Test certification:** with too little calibration it certifies nothing. With 150 calibration tasks it cuts false accepts 9.5% → 2.9% but breaks its bound in 19% of generation-seeds under drift, and shrinks the library.

**Scorecard:** 8 leads tested against compute-matched controls. 2 survive: reach (amplification margin) and the self-distilled search policy.

**Integrated:** both survivors now run inside the real CAC loop as a symbolic search channel (`compounding/search_channel.py`, `run_cac.py --all-leads`). Executor-verified hits skip the LLM.

**At scale:**
- Rung 1 (`infra/skypilot/rung1.yaml`) runs baseline vs `--all-leads` with Qwen3-4B on the latent and i.i.d. streams.
- `sims.yml` reruns all CPU experiments at 20 seeds on GitHub runners.


## Self-evolving intelligence: the challenger (2026-12-01)

**Tested:** Medha proposing its own tasks: regret-curated edits over its growing vocabulary, with a novelty gate and ANNECS tracking.

**Falsified** at equal task count and search budget:
- −0.081 against world tasks.
- −0.206 [−0.35, −0.09] against replaying unsolved world tasks when the world is scarce.
- It also does not beat random edits.

**Interpretation.** Self-made novelty grows (ANNECS rises) but carries no information about the world.

**Self-evolving intelligence in Medha is therefore:** grounded external input, plus verified reach, plus exact reversible memory.

**Open:**
- self-proposal where the task itself is the goal, with an exact evaluator (AlphaEvolve-style);
- a replay queue of unsolved world tasks.

Notes: `research_notes/Self-evolving intelligence.md`.

**Scorecard:** 10 tested, 2 survive.


## Sweep 4 (2026-12-01): unbounded, made measurable

**Verdict:** closed-loop unbounded self-improvement is impossible. Verifier-bounded open-endedness is achievable under four conditions:
- C1: verified information is not summable;
- C2: reach stays sub-exponential;
- C3: the frontier is monotone;
- C4: returns r > 0 (unbounded), or r ≥ 1 (compounding).

These are now measured by `autonomy/meter.py` (UnboundednessMeter).

**Tested and falsified:**
- **Value head over the bigram:** +0.016 [−0.007, +0.041] share, slope −6% to −11%; an efficiency gain only.
- **Target-anchored variants:** TAV − replay = [-0.316, -0.445, -0.186].

**Queued:**
- discovery-portfolio mode (exact evaluators);
- verifier-frontier expansion, including an Indic tier-B stream;
- sparse slot growth with turnover (GPU).

**Scorecard:** 12 tested, 2 survive. Notes: `research_notes/Unbounded.md`.


## Discovery mode, Lead 2 (2026-12-01)

**Setup:** superoptimisation portfolio with an exact evaluator.

**Fixed portfolio: falsified.** Shared rules lead early (+7.5 records at round 1), but every arm reaches the same ceiling; shared − local after 20 rounds = [-0.04, -0.26, 0.18] per 1,000 evaluations.

**Problem stream (pre-registered): partially supported.**
- shared − local = [15.22, 11.72, 19.52] (passes the criterion);
- shared − independent = [5.23, 1.36, 9.58];
- shared does **not** beat the size-matched random-list control ([-5.92, -13.96, 2.41]).

**Reading:** compounding appears only when new problems keep arriving (C1), and its mechanism is not yet separated from structured proposals.

**Scorecard:** 13 tested, 2 survive, 1 partial.


## Knowledge vs structure, and the measured horizon (2026-12-01)

**Knowledge vs structure.** Verified mined knowledge beats size-matched random macros by [0.432, 0.35, 0.525] (pre-registered, 20 seeds): **survives**.

**Measured horizon** (UnboundednessMeter, 30 generations, 20 seeds). At fixed compute the horizon is about 18 generations: the frontier holds at 0.84–0.88, then decays to 0.71, and r ≈ 0.
- Absorption capacity and turnover do not help.
- A reach budget growing ×1.15 per generation keeps the frontier at 0.91 through generation 29, with r > 0.

**Medha is unbounded here only at exponentially growing compute.** The binding constraint is C2, reach cost versus depth.

**The research target is now one number:** the compute growth factor per generation needed to keep the frontier flat (about 1.10–1.15 today; goal 1.0).

**Scorecard:** 14 tested, 3 survive (verified knowledge, amplification margin, self-distilled policy), 1 partial.


## Attacking the growth factor (2026-12-01)

**Recency-windowed search policy: survives.** Refit on the last 30 certified programs: late share +0.134 [+0.06, +0.22] at fixed compute.
- It matches the old policy at ×1.10 compute per generation.
- The frontier holds about 7 generations longer, and r turns positive.
- **The required compute growth falls from about 1.10–1.15 to about 1.03–1.05.**
- It is now the default in the real search channel (`search_window=30`).

**Falsified:** vocabulary narrowing (top-8: −0.048), and an adaptive compute pool (−0.019).

**Follow-ups, falsified against the window-30 policy:**
- mining over the last 3 or 6 generations (−0.019 and −0.147);
- smooth recency decay (−0.047 to −0.099).

**Scorecard:** 23 tested, 4 survive (verified knowledge, amplification margin, self-distilled policy, recency tracking), 1 partial.


## Recognition compounding (2026-12-01, cac-at-scale v15–v19)

**Survives: a co-evolving, dream-trained, task-conditioned search policy** (`fp-c16-tcself` in `research/cac_scale_sim.py`).
- **What it is.** p(token | current outputs, goal outputs). It is trained only on dreams, meaning programs drawn from the learner's own library and prior and executed: exact, with no world data. It is retrained each generation, and every library token gets its own class.
- **10 seeds, compute-matched.**
  - +0.068 [+0.046, +0.089] over amplification;
  - +0.086 [+0.068, +0.105] over the same dream volume of uniform dreams, so the mechanism is the learner's own knowledge in its dreams.
- **20 generations.**
  - The share of the strongest oracle (true library + the same policy) shows no measurable decay: −0.0009 [−0.0068, +0.0050] per generation. Every earlier learner decayed.
  - Against the plain oracle it rises.
- **Compute.** Capped per generation; actual use grew about 2% per generation as the library grew.
- **40 generations** (123 concepts). Stationary against the strongest oracle: −0.0007 [−0.0021, +0.0009] per generation. Rising against the plain oracle.
- **iid world.** Task conditioning beats discovery by +0.098 [+0.077, +0.120]. Co-evolution ties there, so it is a structure-gated channel.
- **Caveat.** Recognition, not vocabulary, carries it (coverage 0.49 → 0.23), and tasks are bounded at 8 steps.
- **Absorption-gap diagnosis.** Segmentation (67% of the tasks containing an unmined concept are solved, but only 24% of those solutions contain it as a chunk) plus candidate capacity (ranks 25–45 for 16 slots).
- **Survives:** a 48-candidate pre-screen, +0.024 [+0.002, +0.046] at the same compute.

**Falsified:**
- **Anticipatory composition (v15).** All its gain came from re-solving failed tasks; promoted compositions added −0.003 [−0.018, +0.013]. A diagnostic shows even optimal ranking finds the next concept in a 48-wide screen only 22% of the time under uniform genesis.
- **Admission fixes under recognition.** A plain-search gate tied at more compute (+0.011 [−0.013, +0.034]). Dreaming candidates in: three calibration variants, none better. A persistence gate: −0.018 to −0.041.
- **A power-law recency activation prior in `main`'s world.** C1 improves; share does not.

**Finding about `main`'s world.** Its share metric can stay flat while learning stops: compositions of the 8 list primitives collapse behaviourally, and the length cap slows growth. Judge that world by C1 and C2.

**Scorecard:** 36 tested, 6 survive (+ recognition compounding, + the pre-screened wide admission), 1 partial. Notes: `research_notes/CAC at scale/recognition_compounding.md`.


## The absorption threshold (2026-12-02, cac-at-scale v20–v30)

**Theory.** If a concept is made of k parts, each an existing concept with probability r, and the learner absorbs
each concept with probability p, its length in the learner's own tokens grows like (k r (1 − p))^depth. **Token depth
stays bounded as the world deepens iff p > 1 − 1/(k r).** That is 1/3 for the new deep world (r = 0.75) and 1/6
for the grammar world (r = 0.6).
- Validated in both worlds (`research/diag_token_depth.py`): every arm above threshold keeps the token depth τ of
  new concepts flat while their base length doubles or triples, and every arm below shows τ climbing.
- v19's stationarity held only because the grammar world's concepts stop lengthening.

**Survives: MDL lexicon selection + a stratified (importance-sampled) gate** (`fp-c16-tcself-mdls`).
- **Selection.** Joint compression of the recent solution corpus (`mdl_select`); each pattern matches every surface
  form with its fingerprint.
- **Gate.** The candidate's evidence tasks are re-solved with and without it and weighted by its relevance rate,
  plus dilution measured on validation.
- **Grammar world, 10 seeds:**
  - +0.024 [+0.008, +0.041] over `tcself`, at −18% compute;
  - p 0.40 → 0.71, and admitted concepts 32% → 60%;
  - robust to the noisy verifier (−0.006 vs clean).
- **Deep world, 10 generations:** ties `-ps` at −21% compute with 3.4× the coverage. p 0.21 → 0.56 (above 1/3), and
  τ flat (1.9 → 2.0 vs 1.7 → 2.7).
- **Deep world, plain learner (`fp-c16-mdl`):** +0.068 [+0.043, +0.092] at −59% compute.
- **Deep world, 20 generations:** see the notes (§6a).

**Falsified:**
- **Diverse wake solutions** (−0.007, −0.011; the reinforce-only variant −0.018). The extras are commutations and
  re-splits, and they lower coverage.
- **Hierarchical mining alone** (−0.043 in the deep world).
- **MDL + a no-harm gate** (−0.064 in the deep world; the library bloats at 40% precision).
- **MDL over the commutation closure** (−0.032; p unchanged; mining compute ×10).

**Correction.** Over 20 generations the 48-candidate pre-screen (`-ps`) turns harmful (−0.042 vs `tcself`) through
unbounded policy classes. `tc_cap 24` (`StepPolicy.reclass`) repairs it, but compute per generation still rises
1.15×, driven by admission.

**Diagnosis of the remaining gap** (`diag_absorption_funnel.py`, `diag_segmentation_trace.py`):
- Late, long concepts (length 9.6) are lost before mining.
- Only 16% of solutions to their tasks contain an equivalent span (segmentation by arithmetic and filter
  re-expression, not commutation).
- Their tasks are solved 26% of the time because their parts are missing (the branching chain).

**Next:** library learning modulo a learned equational theory (rewrite rules from `Discovery`, e-graph style).

**Scorecard:** 44 tested, 7 survive (+ MDL with the stratified gate), 1 partial. Notes:
`research_notes/CAC at scale/absorption_threshold.md`.


## Real models: the first run read honestly, and the unboundedness test wired into the real loop (2026-12-07)

**Calibrate (Qwen3-4B, Kaggle T4, 10 writes, 1 seed) is a smoke test, and it flattered CPS.**
- CPS never forgot a fact once learned and left held-out text loss unchanged.
- LoRA-replay broke the model on its first write (text loss 3.14 → 5.66; known facts 35/35 → 6/35). But it was not given the protected material CPS's writer gets, and it was forced through 20 steps on one fact. The comparison is withdrawn until the fair rung runs.
- CPS's weakness is writing: 3/10 (cps) and 2/10 (cps-sft) writes never took, the same facts (#2, #3) in both arms.

**Fixes (rung `facts-fair`, 30 writes × 2 seeds):**
- LoRA replays the same protected background as CPS.
- LoRA stops as soon as the fact is learned.
- LoRA tunes its learning rate on separate validation facts (never the stream or the damage probes).
- The base is scored exactly as the checkpoints are (fp16 batch effects).
- Every write records why it did or did not take (slots, uncovered offsets, subject gate, steps, losses).

**Unboundedness on a real model (rung `open`).** Until now only the simulator measured the four conditions. The real CAC loop now does it every cycle, from governance-owned quantities:
- C1 verified information: surprisal of executor-verified solves.
- C2 the depth-cost slope.
- C3 sealed drops beyond noise.
- C4 returns.
- REACH: the deepest depth mastered without gaps, plus a late-slope test of whether it is still rising.

Two ceilings built into the test itself are removed in open-ended mode:
- the curriculum's depth cap of 8 (now `max_depth`; Stage 1 keeps 8);
- the fixed sealed depths. A sealed probe now follows the frontier, so growth past depth 5 is visible.

The world grows every cycle (grammar `growing`). Sealed and probe solutions no longer train the search policy; before, a sealed task solved by the symbolic channel joined the policy's refit corpus.

**The claim the run can support:** cac unbounded-so-far (C1 ∧ C3 ∧ C4) with reach still rising late, where compute-matched sampling is not, in every seed. Nothing can show growth beyond the cycles run. The bar for a breakthrough is unchanged: a horizon ≥ 10 at 4B that grows with model size.

**Also fixed:** vLLM refused to start on a 16 GB T4 with Qwen3-4B's full 40,960-token context. The KV cache for one sequence needs about 5.6 GiB, and about 3.5 GiB is free. The context is now capped at 16k; CAC prompts are about 3k.


## First real-model CAC run: Qwen3-4B, open-ended, 8 Dec (1 seed, 20 cycles, Colab L4 bf16, 4.07 units)

**Gate (pre-registered):** pass@64 = 0.0625 overall (depth 2: 0.20, 3: 0.00, 4: 0.05, 5: 0.00). That is below the 0.10 floor, so the verdict is "recalibrate the task suite": on its own, sampling 64 times, Qwen3-4B barely solves these tasks.

**Open-ended run:**
- Reach (deepest depth mastered without gaps) climbed 1 → 6 by cycle 12, then stayed at 6 to cycle 20. The late slope is +0.103 [+0.000, +0.186], so it is not still rising.
- The sealed solve rate went from 0.25 to about 0.75.
- cac and the compute-matched arm are identical in every cycle (reach and sealed series). The library stayed empty: 0 helpers admitted in 20 cycles.
- The gain came from the symbolic search channel and its self-distilled policy, which every arm has. Exemplars ended lower (reach 5).
- H1 is not supported; reuse is 0%.
- The meter's "unbounded so far" passed for cac and matched alike, so at 20 cycles it does not discriminate. The informative signal is the reach plateau, and the cac-vs-matched gap, which was zero.

**Why the library stayed empty:**
- Most candidates were one-primitive wrappers (sort_list = sort, add_one = add(1)), rightly rejected as aliases.
- The only multi-step candidates (square_cumulative_sum_list, square_prefix_sums) were rejected as "call to unknown function". Each was decided apart from the sibling helpers it called. That was our bug: proposals are now bundled with the siblings they call (library.bundle_dependencies), and a proposed solve() is never a candidate.

**Reading:** no compounding on a real model yet. At 4B, growth came from search, not from learned abstractions, and it plateaued. The test was also handicapped by the bundling bug and by a model below the gate. Next: the 8B run (Kaggle, fp16 over two T4s, launched before the fix), then 14B-AWQ and 4B-AWQ with the fix.


## CSE on a real model: Qwen3-4B, 8 Dec (2 seeds, Kaggle T4)

**Result** (80 true facts, 25 rumours told two ways, 15 untrusted claims, 60-write budget):

| | CSE | Consolidate everything |
| --- | --- | --- |
| True facts learned | 0% (both seeds) | 41% (0.4375 / 0.3875) |
| Rumours adopted | 0% | 58% (0.56 / 0.60) |
| Known facts kept (held-out) | 100% | 94.4% |

**Why CSE learned nothing:**
- It wrote 60 facts, committed 0 and rolled back 60. It also skipped 25 contested, 15 untrusted and 20 over budget.
- Every write failed CSE's self-test. The test asks the fact under a phrasing that was not taught (check_form=-1).
- A CPS slot is keyed on the read query at the answer position of the taught sentence patterns. On the real model that key does not fire for a new pattern.
- The facts bench never saw this: it trained and tested the same three phrasings.

**Reading:**
- CSE's safeguards work on a real model.
- Its learning does not: on 4B, CPS memories do not generalise across phrasing, and the self-test rightly refuses facts that only answer to the exact words they were taught.

**Next:**
- `facts-fair` now teaches two phrasings and tests the third, for CPS and the fair LoRA. That measures phrasing generalisation directly.
- The fix to try is keying memories on the subject rather than on the sentence pattern; facts are retrieved at the subject's last token in mid-layer MLPs. A cheaper fix is teaching each fact with more varied phrasings.


## Codebase audit and the ceilings removed (2026-12-09, branch fix-ceilings)

**The 8 Dec real-model CAC run did not test the model.** Qwen3-4B solved 1 of 519 tasks; the symbolic search
solved 518. A CPU replay with an LLM that never answers reproduces the run cycle for cycle (reach series
identical, 518 search solves) in 37 seconds. Causes, all verified:
- The verifier rejected correct code: lambda, xs.sort(), xs.reverse(), seen.add(x), print, dict.fromkeys. Even
  the task generator's reference solution of every task with `dedupe` failed (1, 4, 9 and 8 of the 20 gate
  tasks at depths 2-5). One replayed seed collapsed to reach 0 from this alone.
- The "growing" world stopped growing after cycle 5 (seed 0): a child cut to 6 steps copied its parent.
- Reach was nominal depth: 23 of 30 depth-6 tasks had a program of at most 4 steps, so the plateau at 6 was
  search_depth=4.
- The library's only source was the LLM (73 of 86 proposals were aliases), admission measured only the LLM,
  and helpers longer than 2 steps could never reach the search.
- The meter could not fail: C1 passed for a frozen learner in 100% of simulated runs.
- The open rung ran CAC although its gate (0.0625) was below the pre-registered floor.

**Fixed, each with tests (260 pass):** verifier (and the prompt states its rules); world growth; honest depth
(depth.FunctionTable, irreducible tasks in open-ended runs); a failed gate stops the rung; a symbolic library
(mined from the search, admitted by the search, macros of any length, policy refit on all history); learning
from failures (hindsight relabels train a task-conditioned policy, optional); primitives the LLM can call;
expert iteration (scripts/run_compile.py, LoRA); UnboundednessMeter v2; a fair CSE comparison, a
one-position CPS address to test (rungs facts-ctx1, cse-fair) and failed CPS writes made visible.

**CPU replay of the open-ended config, null LLM, honest depth, 20 cycles:**

| | final reach | sealed (last 5 cycles) |
| --- | --- | --- |
| symbolic search alone, 3 seeds | 4 / 4 / 4 | 0.55-0.67 |
| + symbolic library, 5 seeds | 8 / 5 / 9 / 6 / 3 (peak mean 7.6) | 0.82 |
| + learning from failures, 5 seeds | 7 / 9 / 7 / 7 / 3 (peak mean 7.8) | 0.81 (within noise) |

A 30-program policy window plus macros collapsed onto the library (fresh depth 2-5 tasks: 0/24 solved; 15-16/24
when refit on all history). The next ceiling is ABSORPTION, not the per-task budget (corrected the same day: the
budget is the simulator's ceiling, not the real loop's). After a library run, fresh irreducible tasks at depth 7+
are solved 0/12 without the library even at 16x budget, but 50-90% with it at 1x budget, and 16x budget adds
little. What fails are concepts the library never absorbed.

**Meter v2 (simulated with the loop's rules, 100 runs each, share "unbounded so far"):** frozen 0%, plateau by
cycle 6 0%, saturating 0% (v1: 99%), steady +0.45 depth/cycle 99%, slow +0.25/cycle 58%.

**Simulator review (branch cac-at-scale, not merged into main):** the "absorption threshold is unstable"
explanation is not supported (k*r*(1-q) stays below 1 for mdls); the decline is set by the fixed per-task
budget (about 230 expansions, a 3-4 token horizon) and by a generator that hides about 22% of late concepts;
confidence intervals pooled tasks across seeds (with seed-level intervals mdls-cap24 vs -ps-cap24 is
[-0.004, +0.125]).

**Next:** the gate of the open rung on the new stream (`gpu-run`, rung `open`: its CAC step runs only on
PROCEED); facts-ctx1 and cse-fair; one expert-iteration generation on an open run (run_compile.py, needs a cost
profile before it can be a rung); a search budget that grows with depth; subject-keyed CPS memories.


## Attacking absorption (2026-12-09, branch fix-ceilings)

**The four surviving leads in the real loop** (CPU replay, null LLM, honest depth, 5 seeds x 20 cycles; late reach =
mean of the last 5 cycles; reference: symbolic library + every lead, 6.52, sealed 0.82):
- verified knowledge **transfers**: no library 3.80, size-matched random macros 3.80;
- self-distilled policy **transfers, essential**: without it 3.88, sealed 0.52;
- amplification margin **transfers**: a 4x wake search 9.36 at 2.1x evaluations, against 7.16 for 2x budget everywhere;
- recency tracking **fails**: window 30 gives 6.24 with sealed 0.60, and no gain without a library. The toy world's
  sealed solver is an unguided depth-2 search, so it cannot see a policy that forgets shallow tasks.

**Diagnosis.** After 20 cycles the library has absorbed 11 of 230 world routines (5 seeds), but routines only reach
tasks as prefixes: what fails at the frontier is structure the library never saw solved. More per-task budget does not
fix it (fresh depth 7+ tasks: 0/12 without the library at 16x budget, 50-90% with it at 1x, little gain at 16x).

**Tested (5 seeds each):**

| | late reach | minus reference [95% CI] | evaluations |
| --- | --- | --- | --- |
| hierarchical mining (macros of macros, up to 32 steps) | 6.36 | -0.16 [-0.48, 0.00] | +3% |
| re-solve failed frontier tasks after sleep, 1x budget | 6.40 | -0.12 [-0.36, 0.00] | +4% |
| re-solve failed frontier tasks after sleep, 4x budget | 6.88 | +0.36 [-1.52, +2.04] | +22% |
| **wake search at 2x budget** (`search_wake_mult=2`) | **8.60** | **+2.08 [+1.08, +3.00]** | **+9%** |
| wake search at 4x budget | 9.36 | +2.84 [+1.16, +4.40] | +30% |

- Hierarchical mining is inert at this reach. The token miner finds compositions of macros, but flat mining already
  proposes the same chunks while they are 12 steps or fewer, and frontier programs are 8-12 steps. It will matter once
  reach passes the flat cap. Kept as `hier_mining`, off.
- Re-solving only the failures helps far less than amplifying all wake search, at similar cost. Absorption needs
  certified programs across the whole frontier band, not just at its failures. Kept as `resolve_failed`, off.
- **Survives: search wake amplification.** It is now part of `--all-leads` (`search_wake_mult=2`) and applies to every
  arm, so the controls stay compute-matched. It costs little because a better library makes sealed and probe search
  cheaper.

**Also fixed:** certified programs keep the names of macros that may later be pruned; the channel now remembers every
macro body, so expanding old programs never reads a macro name as a primitive.

**Scorecard (real loop):** 4 survivors re-tested, 3 transfer; of 3 absorption mechanisms, 1 survives.


## Subject-keyed CPS memories (2026-12-09, branch subject-keys)

**Why.** On Qwen3-4B, CPS answered 0% of facts under a phrasing it was not taught (facts-fair), so CSE, whose
self-test asks the held-out phrasing, committed 0 of 60 writes. Every CPS memory was keyed at the answer start (the
last prompt token), an address tied to the phrasing.

**What.** `cps_key="subject"` (WriteConfig; `Item.subject`; `validate_at_scale.py --cps-key subject`):
- The gate (stage 1) is keyed at the last token of the subject in each taught phrasing, where a pretrained model
  retrieves facts about it (ROME / MEMIT), and certified against the bank like any key. It is a PURE gate: its value
  is never trained (stays 0), so it cannot change the next token after the subject.
- Every answer offset, the first included, gets a conditional slot that opens only after the gate. Its radius is
  set by this memory's own positions from the subject on (earlier ones can never see it open), at least
  `cps_subject_floor` (0.3). The gate confines these slots to sentences about this subject.
- Rows whose subject is missing or cannot be aligned with its tokens fall back to the answer key.

**Lab (untrained 2-layer cortex, two phrasings taught, the third held out, 6 writes x 2 seeds):**

| | gate opens on the held-out phrasing | held-out recall | taught recall | preserved outputs |
| --- | --- | --- | --- | --- |
| answer key | 0% | 0% | 100% / 67% | bit-identical |
| subject key | **100%** | 0% / 33% | 100% / 67% | bit-identical |

The gate generalises; the answer slots mostly do not yet. At the held-out answer start the best cosine to the
conditional keys is 0.06-0.41, against radii of about 0.26-0.44. In an untrained model, answer positions look
different across phrasings. Whether a pretrained model's answer positions line up across phrasings (each one is
about to name a city) is what the GPU rungs `facts-subject` and `cse-subject` (one-position address) measure.

**If they do not:** teach each fact with several self-generated paraphrases, so the conditional keys are centroids
over more phrasings.


## Measurement fixes before the 8B thinking run (2026-12-11)

- **Correct answers with helper functions were scored as failures.** The solver, the gate and admission verified
  only the lines of `solve()`, so `def evens(xs): ...` beside it gave "call to unknown function". Every LLM number
  before 11 Dec carries this bias (the 9 Dec 4B gate logged it rarely: about 1 answer a depth). Fixed in
  `library.solution_source`; also type hints with `typing` imports, top-level prints and asserts.
- **Wake amplification was measured with a moving ruler.** Reach is computed from wake attempts, so a larger wake
  budget raised the measured reach (6.2 -> 9.6) while the deployed system, on 525 fresh tasks at the normal budget,
  solved 315 against 304 (+3.6%). The "+2.08 late reach" above is withdrawn as a capability gain; comparisons at
  equal wake budget (library, verified vs random helpers, policy) are unaffected.
- **Thinking gates are now paired:** each runs the same model without thinking on the same tasks first, and reports
  an exact sign test on the tasks one arm solved and the other did not (`scripts/cac_gate.py --baseline`).

## Where the real-model results stand, and the next lead (2026-12-12)

**Verdict: no self-improvement on a real model yet.**
- **CSE.** facts-fair (8 Dec, Qwen3-4B, 30 facts x 2 seeds, two phrasings taught, a third held out):
  - CPS: 80% taught, 0% held-out phrasing, 0 damage.
  - CPS-SFT: 82% / 0% / 0.
  - Fair LoRA (lr 5e-5): 100% / 23% / 22% of held-out known facts broken (39% on seed 0).
  - So CSE's held-out self-test can pass nothing. 22 of the 23 CPS misses were the gate-key bug, fixed on 9 Dec.
- **CAC.**
  - The 9 Dec open gate scored 0.0625 at pass@64, below the 0.20 bar.
  - The 4B thinking gate (8 Dec, Stage-1 stream) scored 0.10 at pass@8: depth 2 0.20, depth 3 0.10, depth 4 0.10, depth 5 0.
  - Every task was 8/8 or 0/8, so more samples will not help.
  - The open-ended thinking gate was killed at 11.75 h without results.
  - The model's weights have not changed in any real run.

**Diagnosis (matches the literature).**
- **Memory.** CPS is retrieval-style working memory. WISE (NeurIPS 2024) finds such memories reliable and local, but
  they hardly generalise. Generalising edits write into the subject's representation (ROME/MEMIT). AlphaEdit (ICLR 2025)
  keeps them off preserved knowledge with a null-space projection.
- **Skills.** Self-training on the model's own outputs can only sharpen what pass@k already covers (Huang et al.,
  ICLR 2025). At about 6% coverage there is almost nothing to sharpen. The outside information is there (the search
  and an exact verifier found 518 programs the model could not), but it never reached the weights.

**Lead: close the loop through the weights (expert iteration with a symbolic expert).**
- The search verifies programs beyond the model's reach, LoRA distils them, and the better model pushes the search
  further.
- Easy-to-hard self-training extended small transformers from 10- to 100-digit addition, with gains compounding over
  rounds, given controlled difficulty and filtered self-labels (Lee et al., ICML 2025). Medha has both, with an exact
  verifier.
- **Step 1 is `compile-pilot`** (docs/GPU_KAGGLE_COLAB.md). Pre-registered pass: experience beats the base by at least
  0.10 overall and the dream control by at least 0.05.
- If it passes, the full loop runs for 4-6 generations against compute-matched controls (a frozen model with the same
  sampling compute, one-shot distillation of the same data, no library), with meter v2 on the model's own reach.
- **CSE in parallel.** `facts-subject` first. If held-out recall stays near 0: certified subject edits, i.e. an
  AlphaEdit-style edit at the subject's last token, projected against the bank, with exact rollback by its stored
  delta.


## compile-pilot PASSED: experience flows into the weights (2026-12-12, Kaggle T4, seed 0)

`compile-pilot-20261212-003232` (gpu-results: runs/compile-pilot-20261212-003232/results/compile).

**Setup.**
- Qwen3-4B, judged alone (no library, no search), pass@8 on 96 fresh tasks of the run's final world, depths 1-8,
  12 tasks a depth.
- A solve counts only if it passes the hidden tests.
- Both students: LoRA r16, 200 steps, the same 345-row corpus size.

**Results (overall, then depths 1-8):**

| arm | overall | d1 | d2 | d3 | d4 | d5 | d6 | d7 | d8 |
|---|---|---|---|---|---|---|---|---|---|
| base | 0.115 | 0.75 | 0.08 | 0.08 | 0 | 0 | 0 | 0 | 0 |
| experience (what the no-LLM search verified) | **0.562** | 0.92 | 0.92 | 0.42 | 0.50 | 0.33 | 0.67 | 0.25 | 0.50 |
| dreams (random DSL programs of the same lengths) | 0.219 | 1.00 | 0.33 | 0.33 | 0 | 0.08 | 0 | 0 | 0 |

- **Recall vs generalisation:** 60 of the 96 tasks are computed by some corpus program, 36 by none.
  - experience: 0.717 on covered, 0.306 on uncovered;
  - base: 0.183 / 0;
  - dreams: 0.35 / 0.
- **Task by task:**
  - experience vs base: 45 to 2 (sign test p = 1.6e-11);
  - experience vs dreams: 38 to 5 (p = 2.5e-7);
  - dreams vs base: 11 to 1 (p = 0.006).
- **Pre-registered rule:** passed. Experience beat the base by 0.45 (rule: >= 0.10) and the control by 0.34
  (rule: >= 0.05).
- **Training and timing:**
  - CE 2.45 -> 0.059 for experience, 2.67 -> 0.52 for dreams; 0 skipped steps.
  - Time per phase: replay 113 s, base eval 31 min, distil 30 min (8.9 s a step on a T4, with checkpointing),
    student eval 11 min. The base eval is slow because the base writes long answers.
  - 112 min in all, against the 1.7 h estimate (HF_GENERATE = 2 is about right).

**What it shows.**
- The system's own verified experience can be compiled into the model, with no human data and no LLM solves in
  the corpus.
- The trained model then solves deeper tasks by itself: from about depth 2 to 0.5 at depth 8.
- It also solves 31% of compositions it was never shown.
- Random programs of the same lengths teach the format (depth 1: 1.00) but not depth.
- What helps is the world's structure as the system found it.

**What it does not show.** Compounding: one generation, one seed, 12 tasks a depth.

**Next: `selfteach`.**
- 3 generations; the latest student goes in the loop on the continued world (`--world-offset`).
- Each student is distilled from the base on every generation's solves.
- The frozen control gathers the same generations of experience from the search alone, in the same worlds.
- One judge at the end scores everyone on the same fresh tasks of the final world, depths 1-10.
- Pre-registered:
  - growth: g3 >= g1 + 0.05 overall;
  - compounding: g3 >= frozen + 0.05.


## facts-subject (12 Dec): subject-keyed CPS still does not generalise; certified subject edits built

`facts-subject-20261212-025413`: Qwen3-4B, 30 facts, 2 seeds; two phrasings taught, a third held out.

| arm | taught | new phrasing | damage |
|---|---|---|---|
| CPS, subject-keyed | 98.3% (s0 96.7%, s1 100%) | **0%** (0/120 across both seeds and both CPS arms) | 0 |
| CPS-SFT | 100% | 0% | 0 |
| LoRA | 100% | 23% | 22% of held-out known facts |

- The gate-key fix works: 1 write in 60 failed to take, against 23 on 8 Dec.
- All 30 writes per run engaged the subject gate, but the answer slots sit where the taught sentences produce
  answers, so a new sentence does not reach them.

**Built: certified subject edits** (`medha/consolidation/targets/subject_edit.py`, arm `edit`, rung `facts-edit`).
- One fact is a rank-one change to the down projection of a mid-layer MLP (default: a quarter of the depth, layer 9
  of 36), at the subject's last token. That is where facts that generalise live (ROME/MEMIT).
- The change is fitted on the frozen model so that the taught prompts (with neutral prefixes) say the answer.
- It is projected into the null space of every protected key: the down projection's input at every position of the
  bank texts and of every fact written so far (AlphaEdit).
- The edit changes nothing up to and including that layer's input, so the protected keys never move.
- Their outputs are unchanged in exact arithmetic. On a toy model, protected logits moved 0.003 against 18.9 for
  the same edit unprojected (plain ROME).
- Rollback is exact: the fp32 master weights are kept and the layer is recomputed from the edits still in force.
- Tested: the certificate, learning, a later edit not moving an earlier fact, bit-exact rollback, the no-room
  guard, and the model never trained. The writer is tokenizer-agnostic (Medha's HFTokenizer).
- A toy random model cannot show generalisation: its attention does not carry a subject's attributes forward.
  That is a pretrained model's job and is what facts-edit measures (about 0.3 h on a Kaggle T4).

**Pre-registered for facts-edit.** It must clear LoRA's numbers:
- new-phrasing recall >= 0.50;
- held-out damage <= 0.05;
- taught recall >= 0.90.


## facts-edit seed 0 (12 Dec, Colab T4): certified subject edits do not generalise either

`facts-edit-20261212-085145`. The run was killed (host RAM) while loading seed 1. Seed 0, Qwen3-4B, 30 facts:

| | taught | new phrasing | held-out damage | bank damage | text drift |
|---|---|---|---|---|---|
| certified subject edit, layer 9 of 36 | 43% | **0%** (0/30) | 0 | 0-5.9% (one fact, fp16) | +0.04 |

The certificate held: 258 protected keys, rank 227, kept 0.85-0.96 of each key. The edits fitted the taught prompts
(final NLL 0.005-0.9) but did not carry to the third phrasing.

**Likely cause.** The facts are about invented entities. ROME-type edits work by changing what a model already
represents about a known subject, and a made-up name gives it little to change. "Physics of Language Models 3.1"
(Allen-Zhu and Li) finds the same pattern for new knowledge: a fact learned in one phrasing is memorised, not
extractable. It becomes extractable when training includes many rewrites (knowledge augmentation).

**Next for CSE: self-paraphrase augmentation.** The model writes many phrasings of each new fact, and CPS or the edit
is taught all of them. A second seed of this edit is not worth units: 0/30 will not become 50%.

Also fixed: validate_at_scale.py now frees each run's model before the next loads (gc and empty_cache), so Colab's
12.7 GB machines do not kill the second load.


## The four surviving leads at 60 seeds (12 Dec, GitHub runners, leads run 48955397510)

**Setup.** The real CAC loop (open-ended world, honest depth, every lead) with no LLM; 7 arms x 60 seeds x 40
cycles = 420 runs, paired by seed. Pre-registered (scripts/ablate_report.py): late reach; bootstrap CI; sign-flip p;
Holm across the four leads. Results are on `lead-results`.

| lead | late reach difference | 95% CI | wins/losses | verdict |
|---|---|---|---|---|
| verified knowledge (reference - no-knowledge) | **+4.73** | [+3.65, +5.85] | 56/4 | **SIGNIFICANT** (Holm p 0.0002) |
| self-distilled policy (reference - no-policy) | **+2.38** | [+1.44, +3.35] | 37/18 | **SIGNIFICANT** (Holm p 0.0002) |
| amplification (reference - no-amplification) | +2.38 | [+1.59, +3.22] | 50/9 | not significant: vs 2x budget everywhere, +0.06 [-0.39, +0.52], p 0.82 |
| recency (recency - reference) | **-1.21** | [-2.19, -0.32] | 20/32 | **refuted (harmful)** |
| all three (reference - none) | **+6.42** | [+5.27, +7.58] | 60/0 | |

**Per arm.**

| arm | late reach | take-off (max reach >= 10) | mean search evaluations |
|---|---|---|---|
| reference | 8.44 | 60% | 14.0M |
| amp-2x-budget | 8.38 | 55% | 17.2M |
| recency | 7.23 | 52% | 14.8M |
| no-amplification | 6.06 | 37% | 9.6M |
| no-policy | 6.06 | 30% | 16.6M |
| no-knowledge | 3.71 | 0% | 15.8M |
| none | 2.02 | 0% | 15.2M |

**Unbounded? No.**
- The reference's mean reach rises with diminishing returns: 6.8 at cycle 16, 8.2 at 36, 8.73 at 40.
- Seeds peak and fall back by 2.6 levels on average.
- Unbounded so far: 0/60 for the reference.
- The symbolic system plateaus. Breaking the plateau is what the model in the loop (selfteach) and the ceiling work
  (absorption) are for.

**Follow-ups.**
- An exploratory matched-compute control for amplification: `amp-matched-budget`, budget 950 everywhere, aimed at
  14.0M evaluations. Result below.
- The model-level study, `lead-students`, is waiting for a GPU (Colab A100 unavailable on 12 Dec; Kaggle after selfteach).

### Amplification at matched compute (exploratory, leads run 48963824654)

This arm was designed after the 60-seed results were seen, so it is exploratory and outside the Holm family.
- `amp-matched-budget`: no wake margin, with the search budget raised to 950 everywhere so it spends what the
  reference spends.
- The evaluations really matched: 14.06M vs 14.04M on average (+0.2%). Seed by seed, the ratio was 0.85-1.13
  (median 1.01).
- The reference wins at equal compute: **+0.89 late reach** [+0.22, +1.66], 36/19 wins/losses, raw sign-flip p 0.013.
  Take-off: 60% vs 47%.
- How to read it: at equal search effort, the wake margin is worth about 0.9 levels. A plain budget increase catches up
  only by spending 22% more (amp-2x-budget, 17.2M evaluations, +0.06 vs the reference). So amplification is a
  compute-efficiency gain.
- The pre-registered control (twice the budget everywhere) did not hold compute fixed: it spent more than the
  reference. Matched evaluations are the fair control, which is why the confirmation below uses them.

### Pre-registered confirmation (written 12 Dec before any run): amplification at matched compute on fresh seeds

- **Arms:** `reference` vs `amp-matched-budget`, unchanged. The real CAC loop, no LLM, 40 cycles.
- **Seeds:** 60-179 (120 seeds no run has used). The analysis is the final report after all 120 seeds; there are no
  interim looks and no early stop.
- **Primary metric:** late reach, `reference - amp-matched-budget`, paired by seed.
- **CONFIRMED** if the bootstrap 95% CI excludes 0 above and the two-sided sign-flip p < 0.05. This is one test, so
  there is no correction.
- **Void** if the two arms' mean search evaluations differ by more than 5%: then the comparison is not
  compute-matched.
- **Expected:** about +0.9 if the exploratory effect is real; less if it was partly luck. Power is about 0.9 at +0.9
  and about 0.6 at +0.6.
- **Code:** `scripts/ablate_report.py --confirm` and the `leads` workflow with `study=amp-confirm`. Results go to
  `results/amp-confirm` on `lead-results`.
- **Execution note (12 Dec, before any result was read):**
  - Seeds 140-149 (one chunk per arm) crashed on seed 145 in leads run 48970034752. That seed reaches depth 24, where
    chains of about 13 `square`s make integers past 4,300 digits, and Python >= 3.11 refuses to print them.
  - The fix (`dsl.py` lifts the limit; `solver.shown_list` abbreviates only such integers in prompts) changes
    nothing for any value that printed before. Seed 140 reran locally to the identical late reach (6.80), max (7),
    sealed (0.9) and evaluations (14,286,084), and seed 145 now completes in both arms.
  - Only that chunk is rerun. The 110-seed interim report the crashed run pushed is not read: the verdict is the
    120-seed report.

### Confirmation result (leads runs 48970034752 and 48977780654): NOT CONFIRMED

All 120 fresh seeds (60-179) completed in both arms. The numbers below were recomputed from the raw `s*.json` files
and match the report.

| arm | seeds | late reach | take-off (max reach >= 10) | mean search evaluations | unbounded so far |
|---|---|---|---|---|---|
| reference | 120 | 7.48 | 47% | 14.26M | 1/120 |
| amp-matched-budget | 120 | 7.31 | 48% | 14.31M | 1/120 |

- **reference - amp-matched-budget: +0.17 late reach** [-0.19, +0.55], p 0.38, 55/44 wins/losses (21 ties).
- The evaluations matched (+0.4%), so the test is valid, not void.
- Verdict: **not confirmed.** Both halves of the fresh seeds are small: +0.06 for seeds 60-119 and +0.28 for 120-179.
- The exploratory +0.89 on seeds 0-59 did not replicate in size, and the pre-registered test found nothing. Pooled over
  all 180 seeds (post hoc, not a test) the difference is +0.41 [+0.08, +0.76] (seeds 0-59: +0.89; seeds 60-179: +0.17;
  heterogeneity z = 1.72), so a small effect cannot be ruled out; "chance" overstated it. What the wake margin bought in
  the 60-seed study (+2.38 over no amplification) was mostly extra search, and the next section shows why `reach`
  cannot tell a better system from a bigger wake budget.

**Scorecard of the four leads in the real loop: two survive.**
- Verified knowledge and the self-distilled search policy are significant.
- Amplification is a compute effect, not a mechanism.
- Recency tracking hurts.

## Why the four leads do not compound without bound (diagnosis, 12 Dec)

The question: of the four leads only two survive (verified knowledge, the self-distilled policy), none shows unbounded
growth, and every arm climbs, plateaus and falls back. Why? This section is written before the instrumented runs
(commit time is the record); results are added below it.

### What the stored 60-seed study and the code already show (nothing new was run for these)

- **Reach is not capability.** `reach` is the deepest depth whose recent solve rate (last 20 TRAINING attempts at that
  depth) is >= 0.6 at every depth up to it, measured at the run's own wake budget. Seeds 0-59 by wake budget: late
  reach 6.06 at 600, 7.55 at 950, 8.44 at 1200 (2x, reference) and 8.38 (2x, no margin): about +0.4 levels per +100
  wake evaluations. Any comparison of arms with different wake budgets measures the budget. On held-out sealed tasks
  (depths 2-5, each arm's own budget) the reference beats no-amplification by +0.013 [-0.016, +0.044] (p 0.42): the
  margin builds no better system at the deployed budget. The matched-compute confirmation (120 fresh seeds) found
  +0.17 [-0.19, +0.55].
- **`search_evals` is a time integral**, the sum over cycles of the cumulative counter (~820x one cycle's spend). The
  real total is ~0.7M per run. "Matched" meant matched on the integral. The instrumented runs record exact totals.
- **The curriculum's picture of what is mastered goes stale.** `frontier_depths` trains at the first depth with rate
  < 0.6 and the depth under it, plus in-band depths. A depth with rate >= 0.6 is never sampled again, so its rate never
  changes while the world moves. `reach` keeps reporting it, and training goes to depths the system can no longer
  solve (0 of 24 certified: nothing to mine, nothing to refit on) until the sweep walks down one level a cycle (stale
  depths are re-sampled one at a time). Seed 8 (reference): reach 21 at cycle 24; from cycle 25 the training solves
  collapse (18, 7, 12, 5, 2, 2, 1, 1, then 0 for cycles 32-39), the library freezes at 15 macros, held-out sealed
  falls from ~1.0 to 0.2, and reach slides 21 -> 8 by cycle 40. Seed 9: reach 12 at cycle 12, 0 of 24 solved at cycle
  13, a trough through cycle 22, recovery to reach 13 by cycle 30 once the sweep reaches solvable depths, then a second
  fall. Not a wall: an oscillation with a control lag, cut at an arbitrary phase by the 40-cycle horizon.
- **It happens at the same cycle in every arm.** Median first break (reach falls >= 2 below its running maximum):
  reference 22, no-policy 23, no-amplification 22, amp-2x 22, matched 21, recency 20; 55 of 60 reference seeds break
  at least once. A lead-independent timing points at the world or the control loop, not at any lead. The mean fall from
  peak to final is 2.3 levels (reference) and 3.2 (recency); late cycle-to-cycle noise has sd ~0.8, so it is real.
- **The search memorises.** A search expands a node by applying every library symbol to it (one evaluation each), so a
  budget of 600 with ~65 symbols is ~9 expansions (~18 at the wake 1200). The ordering comes from a task-agnostic
  bigram over symbols refit on the system's own certified programs: a task is solved only if its program is among the
  ~600-1200 the policy ranks first. Every admitted macro adds one evaluation to every expansion (admission is
  compute-matched at the same budget for this reason). Learning is driven only by the system's own successes, so a run
  with 0 successes is absorbing.
- **The world outruns absorption.** A routine is ~19-20 steps from cycle ~8 and ~90% of draws are on routines longer
  than `macro_max_len` (12) from cycle ~10; tasks are truncated prefixes of routines at every depth, so each routine
  needs several macros to be written in <= 4 symbols at every depth. The library absorbed 11 of 230 world routines
  (9 Dec); it grows by ~0.6 macros a cycle against ~2 new routines a cycle at 1.5x weight each.
- **Recency breaks the policy** (documented 9 Dec: a 30-program window with macros puts the policy's mass on long
  macros; fresh depth 2-5 tasks 0 of 24 solved vs 15-16 with all history). Held-out sealed -0.125 [-0.167, -0.084],
  10 wins/46 losses: real harm, larger than its effect on reach.
- **The leads overlap.** Removing one at a time costs 4.73 + 2.38 + 2.38 = 9.49 levels but removing all three costs
  6.42: they are partial substitutes. Verified bits are nearly equal across arms (reference 477, no-policy 458,
  no-amplification 461, recency 466) while reach differs by 2.4: knowledge is gathered about equally; policy and
  amplification change how well it is USED.

### What the instrumented runs measure (scripts/diagnose_leads.py, diagnose_report.py)

The same runs as the 60-seed study (same configuration, same seeds; the reach series must match the stored one
exactly, and tests/test_diagnose_leads.py checks that instrumenting changes nothing), plus, at snapshot cycles (5, 10,
..., 40; the full age matrix at 10, 20, 30, 40):

- **deployed capability**: the system as it stands (library, policy refit on all its certified programs) tried at a
  fixed budget of 600 on 45 tasks (depths 2, 4, ..., 16, 20; 5 each) drawn once per seed from a stream of their own,
  from the world as it was at each snapshot cycle, so every arm meets the same tasks and nothing depends on the arm's
  own wake or sealed budget. The last snapshot also tries 2400.
- **cover**: for each task the fewest symbols (primitive steps and library macros matched exactly against the task's
  hidden steps) that write it. The search looks 4 symbols deep, so a task needing more cannot be found at any budget.
  `pass | covered` separates "the library lacks the structure" from "the search did not find structure the library has".
- **retention** (the last system on an earlier world minus that cycle's system on it), **exact evaluations by phase**,
  **policy mass on macros**, and the per-cycle series (solved, admitted, library, rates near the frontier).

### Arms (exploratory; 40 seeds, 0-39, 40 cycles; `leads` workflow, `study=diagnose`)

Core: reference, no-knowledge, no-policy, no-amplification, amp-matched-budget, amp-2x-budget, recency.
Controls added for the diagnosis, each a test of one mechanism:

| arm | change | tests |
|---|---|---|
| recency-100, recency-300 | policy window 100 / 300 programs (reference: all, recency: 30) | dose-response of the collapse |
| decay-100, decay-350 | all history, weighted by half-life ~100 / ~350 programs | smooth recency: is the wall dilution of the newest programs? |
| macro-24 | macros up to 24 steps (a whole routine) | the 12-step cap on what the library can hold |
| mine-32 | 32 mined candidates a cycle (8) | absorption throughput |
| world-slow | 1 new routine a cycle (2) | does the wall move with the world's speed? |
| fresh | re-test the 4 depths under the frontier (8 of 24 attempts), solve rates over 8 attempts (20) | the stale-curriculum mechanism |

`fresh` changes how `reach` is measured, so only deployed capability compares across arms. `world-slow` changes the
world: compare it in cycles-per-routine, not in absolute reach.

### Predictions (written before any instrumented run; the stored data above are what they are based on)

1. The instrumented reach series reproduce the stored study's exactly, for every arm and seed.
2. Amplification: deployed pass rate at budget 600 is the same with and without the margin (difference within +-0.03,
   CI containing 0), while late reach differs by ~+2. If the reference is clearly better at the fixed budget, the
   margin does build a better system and "budget artifact" is only part of the story.
3. Recency: deployed shallow pass rate (depth <= 8) falls below the reference's and the policy's start mass on macros
   rises; recency-100 and recency-300 sit in between, ordered by window.
4. The wall: the reference's cover of the current world falls over cycles (from ~1 at cycle 10 to well under 0.5 by 40)
   while `pass | covered` stays high (> 0.6): the limit is what the library can write, not the search.
5. cap_big (4x budget) is only a little above cap: budget is not the limit.
6. fresh: fewer cycles at <= 1 of 24 solved, and higher deployed pass rate at cycles 20-40 than the reference.
7. macro-24 and mine-32 raise cover and deep pass rate; if neither does, absorption is gated by the admission test,
   not by candidates or macro length.
8. world-slow: the first break comes later in cycles, roughly in step with the number of routines. If it comes at the
   same cycle, the timing is the control loop's (or the growing history's), not the world's.
9. decay arms: if the wall is dilution of the newest programs in an all-history policy, decay raises deep pass rate
   without hurting shallow; if it is the macro collapse, it hurts shallow like the windows do.

Nothing here is a verdict: 40 seeds and many comparisons. Whatever it points to gets its own pre-registered
confirmation on fresh seeds before it is called a result.


### Results (13 Dec; 15 arms x 40 seeds, seeds 0-39, 40 cycles; exploratory: paired by seed, bootstrap 95% CI, sign-flip p, no correction for the many comparisons)

Instrumenting changes nothing: the reach series equals the stored study for the 7 old arms, 40/40 seeds each
(prediction 1). The diagnostic run is GitHub Actions run 48990766613, the controls 48990791085; both succeeded.

**Nothing compounds.** Deployed pass rate (the system as it stands, budget 600, 45 held-out tasks per snapshot world),
reference, at cycles 5 / 10 / 15 / 20 / 25 / 30 / 35 / 40: 0.216, 0.343, 0.386, 0.406, 0.400, 0.367, 0.379, 0.411.
The share of tasks writable in <= 4 symbols over the same cycles: 0.323, 0.416, 0.435, 0.415, 0.413, 0.404, 0.398,
0.415. The same flat line holds in every arm. Change in deployed pass from cycle 20 to 40 (mean of 40 seeds, 95% CI):

| arm | cycle 20 -> 40 | change | arm | cycle 20 -> 40 | change |
|---|---|---|---|---|---|
| reference | 0.406 -> 0.411 | +0.005 [-0.062, +0.069] | recency (30) | 0.312 -> 0.344 | +0.032 [-0.038, +0.102] |
| no-knowledge | 0.188 -> 0.190 | +0.002 [-0.011, +0.015] | recency-100 | 0.346 -> 0.380 | +0.034 [-0.034, +0.102] |
| no-policy | 0.287 -> 0.282 | -0.005 [-0.053, +0.045] | recency-300 | 0.403 -> 0.378 | -0.025 [-0.092, +0.038] |
| no-amplification | 0.375 -> 0.383 | +0.007 [-0.046, +0.059] | mine-32 | 0.406 -> 0.425 | +0.019 [-0.050, +0.086] |
| amp-matched-budget | 0.391 -> 0.399 | +0.008 [-0.056, +0.069] | world-slow | 0.428 -> 0.387 | -0.042 [-0.127, +0.042] |
| amp-2x-budget | 0.402 -> 0.399 | -0.004 [-0.069, +0.058] | fresh | 0.392 -> 0.425 | +0.033 [-0.028, +0.093] |

(macro-24, decay-100, decay-350: +0.006, +0.003, +0.005.) No interval excludes zero and none is larger than about
+-0.04: every arm is stationary from cycle 20. The 40-cycle "reach" curve climbs for a different reason. Training reach
at cycles 5 ... 40 (reference): 3.75, 5.62, 6.67, 7.53, 8.38, 8.60, 8.90, 9.53; deployed reach (fixed budget, held-out):
3.80, 5.75, 5.00, 5.55, 5.15, 4.10, 4.85, 5.30. Training reach is read at the wake budget (1200, twice the deployed
600) from per-depth rates that are not refreshed once a depth passes 0.6, so it overstates the system: the gap is 4.22
levels at cycle 40, and the training solve rate at cycle 40 is 0.15-0.25 above the deployed pass at every depth.

**A fixed world saturates.** Reference, the world of cycle 10 met by the system of cycle 10 / 20 / 30 / 40: 0.343, 0.457,
0.471, 0.483; the world of cycle 20 met by cycles 10 / 20 / 30 / 40: 0.296, 0.406, 0.452, 0.453. Later systems do better
on every world (retention_20 +0.05: no forgetting), but the curve flattens by about cycle 20, and the newest world is
always the hardest.

**By depth (reference, cycle 40): pass | share writable in <= 4 symbols.** 2: 0.85 | 1.00; 4: 0.62 | 1.00; 6: 0.51 |
0.74; 8: 0.42 | 0.55; 10: 0.35 | 0.25; 12: 0.33 | 0.08; 16: 0.24 | 0.01; 20: 0.11 | 0.02. The fewest symbols that write a
task average 1.7 at depth 2 and 13.1 at depth 20. The system has mastered depths <= 8 and covers about 4 of the 9
depths in the grid.

**The 4-symbol horizon is softer than the first hypothesis said.** Tasks writable in <= 4 symbols (41% of the world)
pass 0.66 at budget 600 and 0.77 at 2400; tasks needing more (59%) still pass 0.24 and 0.32, because a behaviourally
equivalent shorter program often exists (`irreducible` guarantees only "no equivalent program of <= 5 steps"). Only
the no-knowledge arm has a hard wall: 0.00 beyond 4 symbols.

**Paired differences (arm minus comparison; deployed pass `cap` unless stated).**

- Knowledge (reference - no-knowledge): +0.220 [+0.159, +0.282], 33 wins / 4 losses; deep +0.255, cover +0.190, late
  reach +5.4. Real, and one-time (the reference's own gain from cycle 20 to 40 is +0.005).
- Policy (reference - no-policy): +0.129 [+0.090, +0.169], 32/3; deep +0.154. Real, saturating.
- Amplification (reference - no-amplification): late reach +2.70 [+1.68, +3.81] but `cap` +0.028 [-0.001, +0.058]
  (shallow -0.018, deep +0.065, p 0.036). Against matched compute: `cap` +0.011 [-0.012, +0.036], late reach +1.24
  [+0.37, +2.27]. It is a budget and measurement effect; amp-2x-budget (everything 2x) has late reach 8.72 and `cap`
  0.40.
- Recency, window 30 - all history: `cap` -0.066 [-0.104, -0.029] (6 wins / 30 losses); shallow -0.101 [-0.146, -0.057];
  crash cycles +0.90; sealed 0.53 vs 0.67; the policy's token share on macros 0.71 vs 0.51. Windows of 100 and 300:
  shallow -0.052 (p 0.054) and -0.062 (p 0.002), `cap` -0.031 and -0.032. Smooth decay is neutral: half-life 350 `cap`
  +0.006, half-life 100 shallow -0.029 (n.s.), macro mass 0.71.
- macro-24 is identical to the reference (`cap` +0.001): the cap is not binding. Over the 40 seeds, 19 of its 858
  macros exceed 12 steps (max 18); the reference's 857 macros have a mean of 5.5 steps, 30 at the cap, 7% never used.
- mine-32 (4x the mined candidates): 26.3 vs 21.4 macros, cover +0.026 [+0.008, +0.049] (p 0.006), `cap` +0.014 (n.s.).
- world-slow (1 routine a cycle): first break at cycle 21.5 vs 21.4, `cap` -0.024 (n.s.). Caveat: new routines get
  1.5x the largest weight, so the novelty share of tasks hardly depends on the growth rate, a weak test of novelty.
- fresh (re-test the four depths under the frontier): crash cycles 1.05 -> 0.00 (0 wins / 16 losses), shallow +0.074
  [+0.026, +0.125] (p 0.005), cover +0.035 (p 0.026), `cap` +0.014 (n.s.), deep -0.033 (n.s.). The crashes are real and
  fixable, and they are not the ceiling. Crash cycles (<= 1 of 24 solved) average 1.05 a run in the reference; 93% of
  seeds break at least once.
- Budget: at 4x budget the reference reaches 0.50 (vs 0.41), no-policy 0.43 (vs 0.28), no-knowledge 0.20 (vs 0.19).
  Budget helps, logarithmically; only knowledge has a wall that budget cannot move.

**Prediction scorecard (written before the instrumented runs).** 1 confirmed. 2 confirmed (borderline: `cap` +0.028
[-0.001, +0.058] against the margin, +0.011 against matched compute; late reach +2.7 as predicted). 3 confirmed for the
shallow fall and the macro mass; the windows 100 and 300 are not ordered. 4 falsified: cover is flat from cycle 10, not
falling; `pass | covered` is 0.66 (> 0.6 as predicted). 5 wrong in size: 4x budget gives +0.09, not "a little". 6
partly confirmed: crash cycles gone and shallow up, total `cap` not significantly higher. 7 falsified: macro-24 inert,
mine-32 only +0.026 cover. 8 falsified: the first break does not move with the world's speed. 9 leans to "the macro
collapse hurts shallow", mildly. Net: the cheap explanations (macro length, mining volume, world speed, smooth
dilution, stale curriculum) are ruled out as the ceiling.

### What sets the ceiling (working diagnosis; the mechanisms below are hypotheses, the observations above are not)

Observed: the system is stationary from cycle ~20 at a deployed pass of ~0.41 whatever the lead, with a library that
keeps growing (12.5 -> 21.4 macros from cycle 20 to 40) and a training reach that keeps climbing. Candidate mechanisms:

1. **The utility problem** (explanation-based learning). Every admitted macro adds one evaluation to every expansion,
   so a bigger library makes each search slower; at budget 600 and ~65 symbols the search makes ~9 expansions. The
   admission gate is compute-matched for exactly this reason, so it admits only a macro that pays for itself, and the
   library settles where marginal compression equals marginal search cost. Consistent with: 4x budget +0.09, the
   library's growth with no growth in pass.
2. **A task-blind search.** `GuidedSearch` ranks symbols by a bigram over the system's own certified programs and never
   reads the examples. The repo already has a task-conditioned policy (`conditioned.py`: logistic regression on state
   and goal relations, trained on hindsight relabels). In the simulator it was the best survivor and stationary over
   40 generations; a 9 Dec reach-based test in the real loop was within noise. A deep program's I/O examples do not
   reveal its early steps, so conditioning is expected to help the last 1-2 steps most.
3. **An absorbing frontier.** The library only absorbs what is already solved, and the frontier moves deeper than the
   search's horizon, so chunks deeper than that are never solved, never mined and never absorbed.

Honest framing: the NullBackend loop is a toy world with a fixed search budget; it probably cannot show unbounded
growth by construction, and the more relevant evidence is at the model level (below). What this study does contribute is
the measurement protocol: deployed pass at a fixed budget on held-out worlds, with compute-matched controls, in place
of `reach`.

### New design, pilot only (3 seeds: 0-2, local, 40 cycles; not evidence)

`TopKSearch` (medha/compounding/conditioned.py, `search_topk`): rank all symbols by bigram cost plus (when trained) the
conditioned policy's adjustment, apply only the k cheapest and every symbol with no data (so new macros are never
starved), charge a ranking fee only when pruning happens. With nothing known it is exhaustive. It attacks mechanism 1
(fewer evaluations per expansion) and 2 (reads the task). New arms: `conditioned`, `topk` (blind pruning, a negative
control), `cond-topk`, `cond-topk-deep` (search depth 6), `hier`, `mdl`, `cond-topk-hier`, `cond-topk-mdl`.

| arm (seeds 0-2) | cap | shallow | deep | cover | efficiency | cap_big | late reach | wake / eval evals (k) |
|---|---|---|---|---|---|---|---|---|
| reference | 0.57 | 0.72 | 0.45 | 0.53 | 0.78 | 0.68 | 12.3 | 473 / 174 |
| topk (blind pruning) | 0.07 | 0.17 | 0.00 | 0.27 | 0.26 | 0.07 | 1.5 | 523 / 318 |
| conditioned | 0.52 | 0.80 | 0.29 | 0.37 | 0.90 | 0.56 | 13.9 | 470 / 145 |
| cond-topk | 0.60 | 0.77 | 0.47 | 0.38 | 0.83 | 0.67 | 17.5 | 393 / 124 |
| cond-topk-deep | 0.61 | 0.77 | 0.49 | 0.44 | 0.83 | 0.65 | 18.1 | 390 / 133 |
| mdl | 0.45 | 0.75 | 0.21 | 0.54 | 0.72 | 0.57 | 10.1 | 508 / 165 |
| cond-topk-mdl | 0.56 | 0.77 | 0.40 | 0.48 | 0.80 | 0.59 | 15.7 | 441 / 136 |

The stored reference happens to be above average on these three seeds (`cap` 0.57; the 40-seed mean is 0.41), so only
the differences between arms that share the seeds mean anything, and even those rest on three seeds. Reading: blind
pruning destroys the system (as predicted: it starves the right symbol); reading the task raises efficiency and
lowers cover at the same net pass rate (a better search substitutes for library compression at the admission gate);
guided pruning is ~20% cheaper in evaluations at about the same pass rate; MDL admission alone does not help. No arm
lifts the ceiling. `hier` and `cond-topk-hier` smoke-test (6 cycles, seed 9) but have no pilot.

### Pre-registered predictions for the exploratory 40-seed round of the new arms (written before launching)

Arms: conditioned, topk, cond-topk, cond-topk-deep, mdl, cond-topk-mdl, hier, cond-topk-hier; seeds 0-39, 40 cycles,
`study=diagnose`, paired by seed with the stored reference (not re-run: a re-run would overwrite it on `lead-results`).
Seeds 0-2 are the pilot's, so the round is not independent of the pilot; whatever it points to still gets a
confirmation on fresh seeds (seed_start >= 60, reference re-run beside it).

- P1. The new code is inert with every switch off. Checked before launching, on this commit: the reference on seed 3 (40
  cycles) equals the stored run in every field (reach, capability, series, macros, policy, evaluations by phase).
  The measurement now also restores the policy, the conditioned model and the random stream after its own refit, so a
  conditioned arm is measured without being changed (tests/test_diagnose_leads.py).
- P2. topk (blind pruning) is far below the reference: `cap` <= -0.15 (pilot: -0.50).
- P3. conditioned: `cap` within +-0.05 of the reference, efficiency up >= 0.05, cover down >= 0.03.
- P4. cond-topk: at least 10% fewer evaluations than the reference (wake plus eval) with `cap` within +-0.05 of it.
  A `cap` >= +0.05 with a CI excluding zero would be the first sign of a lifted ceiling.
- P5. No new arm lifts the cycle-20 -> 40 gain in deployed pass above +0.05 (the reference: +0.005 [-0.062, +0.069]):
  nothing compounds yet. An arm whose gain CI excludes zero above +0.05 goes to confirmation first.
- P6. mdl alone does not raise `cap` (<= +0.02); cond-topk-mdl is within +-0.05 of cond-topk.
- P7. hier and cond-topk-hier are inert on cover (|change| < 0.03), because macros are capped at 12 steps and the
  frontier is deeper than that.
- P8. cond-topk-deep >= cond-topk on deep pass (a deeper search pays once the pruning has made it cheap).

Everything is exploratory: no verdicts, no correction. Not a result until it survives the confirmation.

### Model level: the selfteach run (Qwen3-4B, 120 tasks, pass@8, seed 0, 3 generations; Kaggle, free, 0 Colab units)

`selfteach-20261212-113121` (gpu-run collect 48996140972; 234 min on a T4 pair; generation minutes 17.9 / 51.7 / 46.2;
not stopped early). Overall pass: base 0.125 (15/120), generation 1 0.450 (54), generation 2 0.517 (62), generation 3
0.525 (63), frozen control (the same generations of experience gathered by the search alone, with no student in the
loop, and distilled the same way) 0.433 (52). One judge scored all five on the same fresh tasks of the final world,
depths 1-10. Reach 1 / 2 / 2 / 3 / 3 (the control reaches 3 as well: reach does not separate them). The pre-registered verdict is PASS (g3 - g1 = +0.075 >= 0.05 and g3 - frozen = +0.092
>= 0.05). Exact sign tests on tasks: g3 vs g1 22 / 13, p = 0.176; g3 vs frozen 19 / 8, p = 0.052; g1 vs base 40 / 1,
p < 0.0001; g3 vs base 49 / 1, p < 0.0001. One seed and one model: suggestive, not proven. It is the one place where a deployed
capability still rose after generation 1 and ended above the control, so the next evidence to gather is at the model
level (more generations and seeds; the 8B model) rather than another toy-loop knob.

### Results of the exploratory round (13 Dec; GitHub run 49018714846, commit 4f9ddcb; 8 new arms x 40 seeds, seeds 0-39)

Exploratory, as announced: paired by seed against the stored reference, bootstrap 95% CI, no verdicts, no correction for
eight arms. Two things about how the data were gathered. (1) Chunk 3 of `cond-topk-deep` (seeds 30-39) ran for 100 min
and I cancelled it while it was on its last seed, believing it was hung. It was not: seed 32 alone took 5,947 s, and the
job was on seed 39 by then. Seed 39 comes from a local run of the same code; runs are bit-identical across hosts (the 18
pilot runs made here equal GitHub's in reach, capability and evaluations, except `topk`'s evaluation counts, which differ
by 0.03%, most likely because that pilot started before the change to when the ranking fee is charged). (2) The slow seed is a real defect of the deeper search,
not of the runner: a program of 6 macros can square 30 times, and one such evaluation never returns in practice (each
square doubles the digits). `run_bounded` (depth.py) now treats a program whose values pass 2^20 bits as not applicable;
the same seed 32 runs in 296 s instead of 5,947 s with 101 stops and every field of its result unchanged, and the
reference (seed 3) and `cond-topk-deep` (seed 31) are unchanged with 0 stops.

Paired difference from the reference (deployed pass `cap` at cycle 40 unless stated; evaluations = wake + eval):

| arm | cap | shallow | deep | cover | efficiency | evaluations | own change, cycle 20 -> 40 |
|---|---|---|---|---|---|---|---|
| conditioned | +0.016 [-0.020, +0.053] | +0.048 | -0.009 | -0.035 | +0.045 | -60k | +0.002 [-0.067, +0.067] |
| topk (blind pruning) | -0.286 [-0.358, -0.217], 2/38 | -0.329 | -0.252 | -0.076 | -0.313 | +70k | -0.025 [-0.057, +0.006] |
| **cond-topk** | **+0.077 [+0.042, +0.114], 27/7** | +0.059 | +0.092 | -0.040 | +0.057 | -128k | -0.037 [-0.117, +0.040] |
| cond-topk-deep | +0.064 [+0.030, +0.101], 28/8 | +0.057 | +0.069 | -0.033 | +0.058 | -123k | -0.011 [-0.082, +0.056] |
| mdl | -0.004 [-0.048, +0.039] | +0.021 | -0.026 | +0.061 | -0.006 | +8k | +0.039 [-0.026, +0.101] |
| cond-topk-mdl | +0.078 [+0.037, +0.124], 28/8 | +0.065 | +0.089 | +0.025 | +0.033 | -86k | +0.004 [-0.059, +0.065] |
| hier | +0.001 [-0.013, +0.014] | -0.005 | +0.005 | +0.011 | -0.005 | -8k | -0.000 [-0.066, +0.062] |
| cond-topk-hier | +0.068 [+0.035, +0.104], 25/13 | +0.061 | +0.075 | -0.040 | +0.061 | -121k | -0.032 [-0.112, +0.044] |

Levels (means over the 40 seeds): reference `cap` 0.411, 747k evaluations, cover 0.415, efficiency 0.658, 21.4 macros,
`cap_big` (4x budget) 0.501; cond-topk 0.487, 619k (-17%), 0.376, 0.715, 20.4 macros, 0.542; cond-topk-mdl 0.489, 661k,
0.440, 0.691, 61.4 macros, 0.550, 0.78 crash cycles a run (reference 1.05). Deployed pass at cycles 10 / 20 / 30 / 40:
reference 0.343, 0.406, 0.367, 0.411; cond-topk 0.458, 0.524, 0.466, 0.487; conditioned 0.423, 0.425, 0.445, 0.427.
Deployed reach 6.2 against 5.3. Within the new arms: cond-topk - conditioned `cap` +0.060 [+0.026, +0.097] (deep
+0.101); cond-topk-deep - cond-topk -0.013 [-0.038, +0.015]; cond-topk-mdl - cond-topk +0.001 [-0.038, +0.043];
cond-topk-hier - cond-topk -0.009 [-0.026, +0.007].

**Reading.** Reading the task and trying only the best symbols lifts the deployed pass rate by +0.077 (0.41 -> 0.49;
27 seeds better, 7 worse) and costs 17% fewer evaluations. It needs both halves: pruning without reading the task
destroys the system (-0.29), and reading the task without pruning gives +0.016 (n.s.) and the gain from cost, not from
capability (more efficiency, less cover: the search substitutes for library compression). At 4x budget the lift shrinks
to +0.041 [-0.003, +0.086]: it is mostly a better use of a fixed budget. The lift is a **level, not a slope**: cond-topk
is above the reference at cycle 10 already (+0.115) and its own deployed pass is flat from cycle 20 to 40 (-0.037
[-0.117, +0.040]); no arm's own slope is above +0.04. Macros of macros (`hier`) are inert, MDL admission adds macros
(61 vs 20) and cover but not pass, and a deeper search (6 symbols) does not pay for itself. So the ceiling moved from
0.41 to 0.49 and the loop is still stationary: a better search is a real, one-time improvement, not compounding.

**Judging the pre-registered predictions.** P1 held (the reference on seed 3 and, after the size bound, again on seed
3 and on `cond-topk-deep` seed 31: every field equal). P2 held: topk -0.286 [-0.358, -0.217] against the -0.15 bound.
P3 half held: conditioned `cap` +0.016 (within +-0.05) and cover -0.035 (<= -0.03), but efficiency +0.045 is below
the +0.05 bound. P4 falsified in the favourable direction: cond-topk uses 17% fewer evaluations (>= 10%) but its `cap` is
+0.077, outside +-0.05, with a CI that excludes zero: the "first sign of a lifted ceiling". P5 held: no arm's own
cycle-20 -> 40 gain is above +0.05 (the largest is mdl, +0.039 [-0.026, +0.101]). P6 held: mdl -0.004 (<= +0.02),
cond-topk-mdl - cond-topk +0.001. P7 held: hier cover +0.011, cond-topk-hier - cond-topk -0.001 (both < 0.03). P8
falsified: cond-topk-deep - cond-topk on deep pass is -0.023 [-0.069, +0.028].

### Pre-registered confirmation of the lift (written before launching)

cond-topk is the best-looking of eight arms, so its +0.077 is probably inflated by selection. The claim is tested once,
on fresh seeds: seeds 60-99, 40 cycles, `study=diagnose`, arms reference and cond-topk on the commit that carries
`run_bounded` (the reference and cond-topk are unchanged by it). The analysis is paired by seed, on seeds 60-99 only
(the workflow merges these files beside seeds 0-39; the pooled report it writes is not the test).

- C1 (the verdict). cond-topk - reference deployed pass at cycle 40 is >= +0.05 with a 95% bootstrap CI that excludes
  zero. If so the lift is confirmed; if not, it is not confirmed whatever the point estimate. I expect +0.04 to +0.08.
- C2. cond-topk uses at least 10% fewer evaluations (wake + eval) than the reference.
- C3 (no compounding). cond-topk's own cycle-20 -> 40 change in deployed pass is <= +0.05, and so is its paired
  difference from the reference's change: the lift is a level.
- C4. The lift at 4x budget (`cap_big`) is smaller than at the fixed budget, as in the exploratory round: most of the
  gain is efficiency.

Reported as they come, none gating: crash cycles, cover, efficiency, deep and shallow pass, deployed reach.

### Pre-registered predictions for the long horizon (written before launching)

Why. The deployed pass on the moving world is stationary from cycle ~20, but a world held fixed still gets a little
better: between the systems of cycle 20 and 30 the reference gains +0.031 [+0.012, +0.051] on the fixed worlds of cycles
10 and 20, and between 30 and 40 only +0.006 [-0.005, +0.018] (slowing: g2 - g1 = -0.024 [-0.045, -0.004]).
cond-topk-mdl does not slow: +0.020, then +0.019 [+0.007, +0.032] (g2 - g1 = -0.001 [-0.025, +0.023]). One exploratory
look, and the difference from the reference is not significant (late growth +0.013 [-0.005, +0.030]); the library
there is the one that keeps growing (61 macros against 20) while pruning keeps its cost down. If anything compounds in
this loop, that is the arm to run longer.

Test. `study=diagnose-long`: reference, cond-topk, cond-topk-mdl; seeds 100-139 (their own: they never pair with the
40-cycle studies); 80 cycles, snapshots at 20, 40, 60, 80; paired by seed; `scripts/diagnose_long.py` writes the
readings. g1 is the growth on the fixed worlds of cycles 20 and 40 from the system of cycle 40 to the system of cycle
60, g2 from 60 to 80, L = g1 + g2, A = g2 - g1 (positive: speeding up).

- H1. The reference's g2 is not above zero (its CI does not exclude zero from above): its growth has run out by the
  last block. I expect g1 of +0.01 to +0.02 and g2 near 0.
- H2. cond-topk likewise: g2 is not above zero.
- H3. cond-topk-mdl's g2 is above zero (CI excluding zero) and its L exceeds the reference's by >= +0.03 (CI excluding
  zero). I give this about 40%: the 30 -> 40 step was one look at 40 seeds among many comparisons.
- H4. No arm speeds up: A > 0 with a CI excluding zero holds for none. A speed-up in any arm would be the first sign
  of compounding and goes to a confirmation on fresh seeds at 120 cycles.
- H5. cond-topk's lift on the moving world persists at cycle 80: cond-topk - reference deployed pass >= +0.05, CI
  excluding zero.

My expectation is that H1, H2, H4 and H5 hold and H3 fails, that is: the toy loop saturates at twice the horizon too.
In `long.json` the readings are named "<arm>: g2 > 0" (H1-H3, first part), "<arm>: speeding up (A > 0)" (H4), "H3: ..."
(the L comparison) and "H4: ..." (this list's H5). Everything else the script prints is descriptive.

### What a fixed world does when the system gets older (exploratory; from the 40-cycle round, added after the long run was dispatched)

The deployed pass on the moving world mixes two things: the system gets better, and the world gets harder. Holding the
world fixed separates them. Each system (cycle 10, 20, 30, 40) was also tested on the worlds of cycles 10 and 20
(45 tasks, budget 600), so the same world is seen by older and younger systems. Mean over 40 seeds (0-39):

| arm | world of cycle 10, systems 10 / 20 / 30 / 40 | world of cycle 20, systems 20 / 30 / 40 |
|---|---|---|
| reference | 0.343 / 0.457 / 0.471 / 0.483 | 0.406 / 0.452 / 0.453 |
| cond-topk | 0.458 / 0.554 / 0.574 / 0.563 | 0.524 / 0.553 / 0.558 |
| cond-topk-mdl | 0.452 / 0.508 / 0.519 / 0.535 | 0.484 / 0.513 / 0.536 |

Reading. A fixed world is learned fast and then flattens: the whole gain is between systems 10 and 20 (+0.11 for the
reference), and the later steps are small. Late growth (system 40 minus system 30, paired by seed): reference +0.012
[-0.002, +0.028] on the world of cycle 10 and +0.001 on the world of cycle 20; cond-topk -0.011 and +0.004;
cond-topk-mdl +0.016 [+0.001, +0.033] (20 wins, 8 losses) and +0.023 [+0.005, +0.041] (22 / 9). cond-topk-mdl is the only
arm still rising, but its difference from the reference is +0.013 [-0.005, +0.030], not significant, and it is one
look among many; that is why it gets the long-horizon test and is not a finding.
`scripts/diagnose_long.py` on the same data gives reference g2 (30 -> 40) +0.006 and g2 - g1 = -0.024 (slowing),
cond-topk-mdl g2 +0.019 [+0.007, +0.032] and g2 - g1 = -0.001 (not slowing).

Note for reading the pooled reports: when the confirmation (seeds 60-99) is merged into `results/diagnose`, the
workflow's `diagnose_report` pools seeds 0-39 and 60-99 for the two arms that ran both; the confirmation is judged on
seeds 60-99 alone, paired by seed.

How the confirmation is scored (added before its result was read). `scripts/diagnose_confirm.py results/diagnose --seeds 60 99`
evaluates C1-C4 exactly as written above, on seeds 60-99 only, paired by seed. It was tested on synthetic runs and, as a
check of the code and not as a test of anything, on the exploratory seeds 0-39, where it reproduces the numbers above
(cap +0.077 [+0.042, +0.114], 27 wins and 7 losses; cap_big +0.041; own change -0.037; evaluations 619k against 747k).

### Confirmation result (13 Dec; leads run 49032223931, commit 1bc4823; seeds 60-99, 40 cycles): CONFIRMED

Scored by `scripts/diagnose_confirm.py` on seeds 60-99 only: 40 pairs, no seed from the exploratory round. The pooled
report the workflow also wrote mixes seeds 0-39 and 60-99 for these two arms and is not the test.

| pre-registered | cond-topk minus reference | verdict |
|---|---|---|
| C1 deployed pass at cycle 40 | +0.103 [+0.067, +0.142]; 30 wins, 8 losses; p < 0.001 | holds (>= +0.05, CI excludes 0) |
| C2 evaluations (wake + eval) | 641k against 753k, -15% (-112k [-137k, -85k]; fewer in 37 of 40 seeds) | holds (>= 10% fewer) |
| C3 own change, cycle 20 -> 40 | +0.013 [-0.040, +0.066]; the reference's own change is +0.026, the difference -0.013 [-0.058, +0.031] | holds (both <= +0.05) |
| C4 lift at 4x budget | +0.058 [+0.003, +0.110], against +0.103 at the fixed budget | holds (smaller) |

Levels (mean deployed pass, cycle 20 -> 40): reference 0.294 -> 0.321, cond-topk 0.410 -> 0.424; at 4x the budget the
reference passes 0.418 and cond-topk 0.476. Reported, gating nothing: shallow +0.082 [+0.032, +0.133], deep +0.120
[+0.061, +0.185], cover -0.041 [-0.075, -0.006], efficiency +0.123 [+0.074, +0.175], deployed reach +0.4 [-0.65, +1.35],
training reach +1.7 [+0.7, +3.1], crash cycles 0.78 in both, library 20.3 macros against 21.0. Re-derived from the raw
capability rows without the report code: mean paired difference +0.1033 (t = 5.3), evaluations 640,515 against
753,003; no program reached the size bound in either arm.

Reading.
- The lift replicates on fresh seeds. It came out larger than the exploratory +0.077 and above the +0.04 to +0.08 I
  expected, so there is no sign of the winner's-curse shrinkage the confirmation was designed to catch. The reference
  itself is lower on these seeds (0.321 against 0.411 at cycle 40 on seeds 0-39), so absolute levels do not carry over
  between the two samples; the paired lift does.
- It is better search, not a bigger library: the same number of macros that cover slightly fewer tasks, but a search
  that finds what the library can write much more often (efficiency +0.123), most on deep tasks (+0.120), with 15%
  fewer evaluations. At the fixed budget cond-topk passes about what the reference passes at four times the budget
  (0.424 against 0.418).
- It is a level, not a slope. From cycle 20 to 40 cond-topk gains +0.013, the reference +0.026, both with intervals
  around zero. Nothing in this loop compounds yet; this is the first change in the study that raised the ceiling, and
  the ceiling is still a ceiling.
- Not established: that it compounds (C3 says it does not), or that anything of this carries to LLM-level tasks.

The 80-cycle test (predictions H1-H5 above) goes ahead as pre-registered; it asks whether the arm that keeps a larger
library (cond-topk-mdl) still grows when the run is twice as long.

### A confound in H3 that I should have seen, and its control (found 13 Dec after the long run was dispatched; written before launching the control)

The library holds at most 64 entries (`library_max`) and, when full, drops the least used, oldest first. In the 40-cycle
round the two mdl arms are at that cap for most of the run: cond-topk-mdl reaches 64 in 30 of 40 seeds (mean library
20.8, 46.4, 57.6, 60.4, 61.4 at cycles 10, 20, 30, 35, 40; the first seeds are full by cycle 14-19), mdl in 28 of 40,
while the reference never passes 35 macros (21 at cycle 40) and cond-topk 36. At the cap cond-topk-mdl still admits
about 3.6 macros a cycle (cycles 31-40) and the library does not grow: it churns. And the eviction rule locks it: a
macro that has never been used leaves first, however new, and one used once stays. So in the long run the capped
cond-topk-mdl is not "a library that keeps growing"; it is a full library whose newest macros are the first to go. I
knew the 61 macros and the 64 and did not put them together when I wrote H3. A failed H3 cannot be read as "growth
saturates" without a control for the cap, and a passed one would not be about library size.

Control (exploratory; H1-H5 above are untouched): `cond-topk-mdl-cap256`, the same arm with room for 256, run on the same
seeds and protocol as the long run (100-139, 80 cycles, `study=diagnose-long`, merged into the same folder so
diagnose_long.py pairs it with the others by seed). The larger library is not free: pruning charges a ranking fee of
0.1 per symbol at every expansion, so 256 symbols cost 25 evaluations a node against 6 for 64.

- K1 (the manipulation). The cap is lifted in fact: library > 64 in at least 90% of seeds and >= 100 on average at cycle 80.
- K2. Level at cycle 80, cap256 minus the capped cond-topk-mdl, deployed pass on the moving world: within +-0.05 (55%);
  lower by >= 0.05, the ranking fee costing more than the extra macros give (30%); higher by >= 0.05 (15%).
- K3. Fixed-world growth: cap256's L (g1 + g2) does not exceed the capped arm's by >= +0.03 (80%). If it does, the cap
  was a ceiling and library management (what to keep) becomes the next lever.
- K4. cap256 spends more evaluations than the capped arm.

**Result of the cap-256 control (run 49065759611, 40 seeds 100-139, 80 cycles; read 13 Dec 13:55 UTC with `scripts/diagnose_long.py`; K1 to K4 all hold).** K1: the library at cycle 80 holds 158.6 macros against 63.4 for the
capped arm, over 64 in 95% of the seeds. K2: the deployed pass on the moving world at cycle 80 is -0.023 [-0.049, +0.002] against the capped arm (inside the +-0.05 band; cap256 minus the reference on the same measure is
+0.044 [-0.001, +0.086]). K3: growth on the fixed world (L = g1 + g2) is +0.007 [-0.013, +0.027] for cap256 against +0.044 [+0.022, +0.066] for the capped arm, a paired difference of -0.037 [-0.060, -0.016]: lifting the
cap did not raise it, and the interval says it lowered it. K4: cap256 spent 43 thousand more evaluations [+28k, +59k]. So the cap was not what limited growth in the moving world: with room for 256 the library grew to
about 160 macros and the growth on a fixed world was, if anything, smaller. The pruning-limited reading of H3 is not supported by this control; the ranking fee of 0.1 per symbol (25 evaluations a node at 256 symbols
against 6 at 64) is a candidate cost, untested. The ladder studies (research/UNBOUNDED.md sections 12 to 18) are where the library-size limit shows up as a wall, in a different world with a different search.

### The oracle study: is the ceiling the library or the search? (13 Dec; exploratory diagnostic, predictions written before launching)

Two readings of the existing data, made while the long run computes, point at the same question.

1. What the library holds (`scripts/library_vs_truth.py`, seeds 0-39, 40 cycles). A macro's name is its first ops, its
   length and a checksum of its steps, so the generator's routines (and every piece of them) can be named the same way.
   The final library of the reference (21.4 macros) holds 2.0 whole routines of the world's 83, 4.1 prefixes of
   routines, 0.4 suffixes, 1.9 interior pieces and 13.0 chunks that are not part of any single routine (they span two).
   Of the 18.8 routines born in the last ten cycles it holds 0.1 whole. cond-topk: 1.5 whole routines, 0 of the newest;
   cond-topk-mdl (61.4 macros): 2.8 whole, 0.1 of the newest. The system compresses the recent task distribution; it
   does not recover the world's units.
2. What a perfect library could write (`scripts/oracle_cover.py`, 24 seeds, the diagnosis's own test tasks, 1,062-1,067
   tasks per world age). With the world's true routines (all of them) 94.5% (world of cycle 20) and 94.7% (cycle 40) of
   the tasks are writable in at most 4 symbols; with their prefixes 98.6%; with primitives alone 22.5%; the systems'
   own libraries 37-44%. A new routine is a + b of older ones, so a prefix of one is written through its ancestors in
   a few symbols: the whole hierarchy is what makes the tasks cheap. The newest 12 routines alone (the last 6 cycles
   of growth, 91.5% of what tasks are drawn from) write only 40.3% (46.5% at cycle 20): no better than what the
   systems already have, and deep tasks 29%.

So cover has a lot of room; whether pass does depends on the search. cond-topk's lift came from efficiency (found what the
library could write), and the 61-macro arms add cover without pass. The study asks directly: hand the best search we
have the true routines and see what deployed pass does.

Arms (diagnostic, never candidates; `oracle_window` in the config, `_oracle_sync` in the loop, tested): cond-topk plus
- `cond-topk-oracle6`: the library also holds the routines born in the last 6 cycles of growth, dropped as they age out;
- `cond-topk-oracle-all`: every routine of the world, the whole hierarchy (room for 256);
- `cond-topk-oracle-all-free`: the same with the ranking of symbols free (`search_topk_fee` 0), which separates what
  the library gives from what finding the right macro in it costs (the fee is 0.1 per symbol per expanded node: with
  about 106 symbols, 11 evaluations next to the 12 applied).

Protocol: `study=diagnose`, seeds 0-39 (paired with the stored cond-topk of the 40-seed round: the loop is deterministic,
the switch is off by default and the reference and cond-topk reproduced bit for bit after the later edits), 40 cycles.
Scored by `scripts/diagnose_oracle.py results/diagnose --seeds 0 39`, deployed pass at cycle 40, paired by seed, bootstrap
CI. My beliefs, and what each outcome would send me to do:

- Q1 (manipulation). cond-topk-oracle-all writes >= 90% of the test tasks in <= 4 symbols. (99%: it is the generator's own.)
- Q2. cond-topk-oracle-all - cond-topk >= +0.15, CI excluding 0. I give this 25%: with ~106 symbols the right macro has to
  be ranked into the top 12 by features that only say "sorted", "doubled", "a prefix" ..., and I expect the search, not
  the library, to be binding. If it holds the ceiling is discovery, and the next lever is absorbing the world's
  routines (the system recovers none of the newest today). If it fails (< +0.05) with Q1 true, the ceiling is the
  search: what to do with a library that already covers 95%.
- Q3. cond-topk-oracle6 - cond-topk >= +0.05. 15%: its cover is no higher than what the systems have.
- Q4. cond-topk-oracle-all - cond-topk-oracle6 >= +0.05. 60%.
- Q5. cond-topk-oracle-all-free - cond-topk-oracle-all >= +0.03. 55%. If it holds the cost of looking things up in a
  growing library is a real ceiling, and a retrieval that does not scale with the library (an index, not a scan) is the lever.
- Q6. No compounding even so: every oracle arm's own cycle-20 -> 40 change <= +0.05. 85%.

None of this is a result until it is read; the oracle arms are upper bounds, and a library that does not help even when
perfect says something different from one that does.

#### Update to the oracle study, before launching (13 Dec): a search bench, and what it says about Q2

While the runs queued I built a bench of the SEARCH alone (`scripts/searchbench.py`, ~4 s per seed and variant, tested): the
world at age 20 or 40, the PERFECT library (every primitive and every true routine: 69 and 109 symbols), the channel's
policies fit on 200 teacher-solved tasks (each decomposed optimally into library symbols), then 72 fresh held-out tasks per
seed (depths 2, 4, ..., 20), searched at budget 600. Eight seeds, 576 tasks per cell:

| search (perfect library) | age 20, budget 600 | age 40, budget 600 | age 40, budget 2400 |
|---|---|---|---|
| bigram only (the reference's) | 0.632 | 0.556 | 0.705 |
| cond-topk | 0.684 | 0.677 | 0.785 |
| cond-topk, prefix-closed (below) | 0.734 | 0.747 | 0.830 |

Two readings. (1) With the library perfect and the policy trained on teacher programs cond-topk passes 0.68 at budget 600,
where the system with its own library passes 0.49 (seeds 0-39): so I now give Q2 (oracle-all - cond-topk >= +0.15) about
40%, not the 25% written above (the loop's policy is trained on the system's own solves, which are easier and fewer than
the teacher's, so the loop's number should be lower than the bench's). Q1, Q3-Q6 stay as written. (2) Even with the
perfect library 25% of tasks fail at budget 600 and 4x the budget gives only +0.08-0.10: the search is binding too. The
hardest depth is 6 (0.22-0.48 in every variant): read off the generator, a depth-6 task is mostly two or three RANDOM
primitives followed by the first steps of the newest routine (the task filter rejects routine-only prefixes that collapse to
something shorter, so the irreducible ones are those with random leading primitives). Which primitives those are carries
~4.5 bits each that nothing can predict; at budget 600 a search can afford ~600 candidates. That part is the world, not the
system.

### Prefix-closed search (13 Dec; the mechanism, a bench result, a local pilot that did not carry over, predictions)

A task is cut at its depth, so nearly every task ends part-way through a routine, and until now the search had to spell
that last piece out in primitives. Applying a macro runs its steps one after another anyway. `TopKSearch(prefix=True)` also
compares each state on the way with the goal (equality tests only: no extra evaluation, same count), so the first j steps
of any library macro are candidates too; a hit is returned as `macro~j`, which the channel resolves to the macro's first
j steps (code, steps, reuse credit to the macro, the policy learns the macro, the miner sees primitive steps). It is
off unless a config sets `search_prefix` (needs `search_topk`); older arms are untouched. Tests: `tests/test_prefix_search.py`.

What I know before running it in the loop:
- Bench, perfect library, cond-topk: +0.050 (age 20) and +0.070 (age 40) at budget 600; the bigram search gains +0.07 and +0.16.
- A first try at "the miner should not spend a slot on a prefix of a macro the library has" was wrong and I removed it
  before it ran: a routine is a prefix of every routine built on it (a + b), and those ancestors are needed as symbols in
  the middle of a program, where only the end is prefix-closed. The test I wrote for it failed on exactly that.
- Local loop pilot, 6 seeds (0-5), `cond-topk-prefix` vs the stored cond-topk, deployed pass at cycle 40: +0.000, +0.067,
  +0.044, -0.044, +0.022, -0.022; mean +0.011, 3 wins / 2 losses / 1 tie. Late reach fell on 4 of 6. Not evidence (6 seeds,
  not paired by design, no verdicts) but it moves my prior: on the system's own library the mechanism does very little.
  The bench says why it should: a macro helps at the end of a task only if it is ALIGNED to the routine the task is cut
  in, and the system's library holds ~2 of the world's 83 routines (whole), none of the newest.

Two more arms in the same study (`study=diagnose`, seeds 0-39, 40 cycles, paired with the stored cond-topk):
`cond-topk-prefix` (the system's own library) and `cond-topk-prefix-oracle-all` (the whole hierarchy, the ceiling of
search + knowledge together). Scored by `scripts/diagnose_oracle.py` (P1-P4 added, tested). Beliefs:

- P1. cond-topk-prefix - cond-topk >= +0.03 in deployed pass, CI excluding 0: 15%.
- P2. cond-topk-prefix-oracle-all - cond-topk-oracle-all >= +0.03, CI excluding 0: 55%.
- P3. cond-topk-prefix-oracle-all - cond-topk >= +0.20, CI excluding 0: 30%.
- P4. prefix closure gains more with the aligned library than with the system's own (second difference's CI excluding 0): 65%.

What each outcome sends me to do (before the data, so I cannot bend it later). If P3 holds the ceiling of knowledge +
search is large and the lever is DISCOVERY of the world's routines (an aligned miner; I have a design, below). If P3 fails
with Q2 also failing, the library is not the bottleneck and the search is: more search ideas on the bench. If P1 holds,
prefix-closed search becomes the default of every later arm.

Design of the discovery lever, to build on the bench while these run (not claimed yet): programs are concatenations of
routines from the START, cut at the end, so (i) a routine's start is a program's start or the end of an earlier routine,
and (ii) a routine ends where the continuations after the same prefix scatter (successor variety, Harris 1955), not where
a count merely falls (truncation also lowers counts: terminations must be told from different continuations). A miner
that proposes anchored program prefixes up to such branching points, peeling known macros off the front so later
routines are anchored too, should propose true routines where the present miner proposes chunks that span two.


### Result of the 80-cycle run (13 Dec; judged by code against H1-H5 above, run 49032591190, commit b3b5761)

`study=diagnose-long`, reference / cond-topk / cond-topk-mdl, seeds 100-139 (40 each), 80 cycles. g1 and g2 are the growth
on the fixed worlds of cycles 20 and 40 from the system of cycle 40 to 60 and from 60 to 80; A = g2 - g1.

| arm | g1 | g2 | A | deployed pass at 80 | library at 40 / 60 / 80 |
|---|---|---|---|---|---|
| reference | +0.029 [+0.013, +0.048] | +0.005 [-0.004, +0.015] | -0.024 [-0.041, -0.008] | 0.369 | 20.3 / 25.7 / 30.4 |
| cond-topk | +0.028 [+0.003, +0.052] | -0.003 [-0.020, +0.016] | -0.031 [-0.064, +0.007] | 0.470 | 19.4 / 25.2 / 30.5 |
| cond-topk-mdl | +0.021 [+0.003, +0.039] | +0.023 [+0.006, +0.041] | +0.002 [-0.026, +0.031] | 0.435 | 58.3 / 62.2 / 63.4 |

Paired with the reference at cycle 80: cond-topk +0.101 [+0.062, +0.144] (31 wins, 6 losses), cond-topk-mdl +0.066
[+0.021, +0.110] (29 / 9). Readings: H1 holds, H2 holds, H4 holds (no arm speeds up; the reference and cond-topk slow down),
H5 holds (+0.101 against the bar of +0.05), and H3 fails as registered: mdl's g2 is above zero but its L exceeds the
reference's by only +0.011 [-0.022, +0.037].

Where I was wrong: I expected every arm to have saturated by the last block, and the reference's g1 to be +0.01 to +0.02
(it was +0.029). cond-topk-mdl does not saturate: +0.021 and then +0.023 per twenty cycles, CI excluding zero both times,
constant rather than accelerating. It is the first arm in this study that keeps growing on a fixed world at twice the
horizon, and the confound I wrote down is there: 38 of its 40 seeds sit at the 64-macro cap by cycle 80, so I cannot tell
a pruning-limited steady state from real growth until the cap-256 control (K1-K4) runs. What does not change: nothing
compounds, and the design's lift (cond-topk +0.10) is the same size at cycle 80 as at 40: a level, not a rate.


### Where the loop loses the world's structure (13 Dec: a trace, a bug it exposed, a finding about programs, a ceiling)

The question from the 12-13 Dec diagnosis was: with a perfect library the search passes 0.68 at budget 600, the system with
its own library passes 0.49, and its library holds about 2 of the world's 83 routines. Why does it not find the others? I
instrumented one run at a time (`scripts/discovery_trace.py`, which only reads the loop) and asked, for every true routine:
is it in the programs the miner is given, was it proposed, admitted, kept? `ADMISSION=1` also puts the six newest true
routines the library lacks through the loop's own admission at every sleep (nothing added, nothing charged).

What it showed (seed 0, 40 cycles, one run per arm: a description, not a result):

- The world's routines are long: 17-22 steps on average. The miner is given the last 60 certified programs; at least 3 of
  them hold a routine whole for 0% of the routines younger than 20 cycles and for 5% of the older ones. The first four steps
  of a routine are common (90% of the older ones), but no miner ever proposed a prefix of 5 or more steps of any routine.
- cond-topk: 296 candidates over 40 sleeps, 8 of them whole routines, 16 admitted; 229 rejected as "neither extends the
  search nor compresses held-out programs", 51 as "the search solves fewer validation tasks with it". Admission judges each
  candidate on 16 validation tasks.
- Probe, plain search: the true routines pass the loop's own gate in 6 of 228 cases (2.6%) and the search solves 9.90 against
  10.00 of 16 validation tasks with them. That is right: a 20-step macro is useless to a search that must end exactly on the
  goal when most tasks are cut at a depth below 20.
- Probe, prefix-closed search: with the true routine the search solved MORE validation tasks in 120 of 228 cases (mean +2.9
  when more) and used fewer evaluations in 187. 4 of those 120 were admitted.

The bug. `SearchAdmission.decide` counted `name in program`, and the prefix-closed search returns `name~j` for a macro used up
to its j-th step. So a candidate used only through its prefixes was "never used" and could not pass, however much it helped.
Counting `name` and `name~j` fixes it (a regression test fails on the old line and passes on the new one). After the fix the
true routines pass the gate in 165 of 228 cases (72%), used in 78%. Older arms never produce a `~`, so their stored numbers are
unchanged. What it does and does not change: I had read the 6-seed pilot of `cond-topk-prefix` as "the mechanism does very
little on the system's own library" before I knew of the bug, so I reran it with the fix. 5 of the 6 seeds come out exactly
the same (the loop's own proposals are short chunks used whole, not through prefixes) and one changes by +0.02. Deployed pass
minus cond-topk, seeds 0-5: +0.000 +0.089 +0.044 -0.044 +0.022 -0.022, mean +0.015. The bug mattered for a miner that finds
long macros, not for that pilot.

A finding about the programs themselves. The program the search returns is the first one it meets that fits the examples and
the hidden tests, not the program the task was made from. Of 62 certified programs at cycles 10, 20, 30 and 40, none was
textually the task's hidden program, and 18 of the 24 at cycles 30 and 40 were shorter: `cumsum mul(3) cumsum mul(3)` and
`cumsum mul(3) mul(3) cumsum` compute the same function (mul commutes with cumsum) and the search returns either. Mining
n-grams over such programs spreads one routine's support over its orderings.

The remedy (`symbolic.normalize_program`, config `normalize_programs`): rewrite each program, window by window (up to the 5
steps of the depth table), to the table's witness for its behaviour: the lexicographically least of the shortest programs that
compute the same function. A rewrite is made only if the two windows also agree on 112 more inputs (the table's 30 probe lists
are enough to find candidates and not to trust them: 2 of 150 random programs came out computing something else before that
check). Never longer, same function, idempotent: `tests/test_normalize_program.py`. It uses the depth table the loop already
builds, which is knowledge of the DSL's algebra; I will say so wherever a result with it is quoted.

Reading the libraries against the truth, seeds 0-2 (`scripts/library_vs_truth.py`; a macro is looked up by its name among all
the pieces of the world's routines, raw or in canonical form; "other" = it is no single piece of one routine):

| arm | macros | whole routines | prefixes | interior | suffix | other | newest 20 routines held |
|---|---|---|---|---|---|---|---|
| cond-topk-prefix | 18.0 | 3.3 | 0.7 | 1.3 | 0.3 | 12.3 | 0.3 |
| cond-topk-prefix-norm | 17.3 | 5.3 | 3.3 | 4.0 | 0.3 | 4.3 | 0.7 |
| cond-topk-prefix-anchored-norm | 23.7 | 6.3 | 9.0 | 1.7 | 0.3 | 6.3 | 0.7 |
| cond-topk-prefix-hier | 28.7 | 3.0 | 0.7 | 1.7 | 0.3 | 23.0 | 0.3 |
| cond-topk-prefix-oracle-propose | 29 | 22.7 | | | | | 7 |

Two cautions on that table. "Other" is not "useless": tasks are concatenations of routine draws, so a chunk spanning two
routines that often follow each other can compress real tasks, and the hier arm, which has the most of them, is the best
realistic arm in the pilots below. And "other" is inflated for the arms without canonical form: the library stores a macro's
name, not its steps, so a macro that is a routine piece written in another order is not recognised (neither its raw text nor
its canonical form is that macro's text). The drop from 12.3 to 4.3 is an upper bound on what the canonical form repaired, not
a measurement of it. What holds either way: the newest routines (born in cycles 31-40) are held whole at 0.3-0.7 of 20 by every
realistic arm, against 7 for the arm that is handed them, and the longest macros of the anchored arm are prefixes of 9-13
steps, against routines of 21-24.

The composition miner (`mine_compositions`, arms `-compose`) is inert: on seed 1 it put 0 candidates on the table in 40
sleeps and spent 26,574 evaluations to do it, and the run came out identical to cond-topk-prefix. The reason is the
generator's: most tasks start with two or three RANDOM primitives, so a candidate that begins where a program begins (a + b)
cannot hit them. I drop those arms from the study and say so below.

A pre-existing bug found on the way: in `_symbolic_sleep` the hierarchical miner's loop variable (`for c in ...`) overwrote the
cycle number, so a macro admitted after that loop was stored with a chunk where its cycle belongs. It touched only arms with
`hier_mining`, and no stored study has one. Renamed.


### Registered before the discovery study (13 Dec; written before the run is dispatched)

Pilots so far, local, deployed pass at cycle 40 with the difference to the stored cond-topk in brackets (cond-topk on seeds
0-5: 0.511, 0.578, 0.711, 0.689, 0.222, 0.511). Seeds 0-5 are inside the study's seeds 0-39 and I looked at them while I built
these arms, so they are where I looked, not evidence; the study below is exploratory too, and nothing is claimed from it
without a pre-registered confirmation on fresh seeds (60-99), as for the cond-topk lift.

| arm | seed 0 | seed 1 | seed 2 | seed 3 | seed 4 | seed 5 | mean difference |
|---|---|---|---|---|---|---|---|
| cond-topk-prefix (gate fixed) | 0.511 (+0.000) | 0.667 (+0.089) | 0.756 (+0.044) | 0.644 (-0.044) | 0.244 (+0.022) | 0.489 (-0.022) | +0.015 |
| cond-topk-prefix-hier | 0.511 (+0.000) | 0.756 (+0.178) | 0.778 (+0.067) | 0.667 (-0.022) | 0.267 (+0.044) | 0.556 (+0.044) | +0.052 |
| cond-topk-prefix-norm (3 seeds) | 0.533 (+0.022) | 0.778 (+0.200) | 0.644 (-0.067) | | | | +0.052 |
| cond-topk-prefix-anchored-norm (3 seeds) | 0.533 (+0.022) | 0.511 (-0.067) | 0.756 (+0.044) | | | | +0.000 |
| cond-topk-prefix-oracle-propose (3 seeds) | 0.956 (+0.444) | 0.867 (+0.289) | 0.756 (+0.044) | | | | +0.259 |

The last row is the number of the day. If a MINER were perfect (every routine born in the last 6 cycles put to the loop's own
admission at each sleep, uncharged; nothing is added without passing the gate), the same loop, policy, search and gate reach
0.96, 0.87 and 0.76 on the first three seeds. Its library holds 22.7 whole routines of the world's 86 at the end (7 of the newest
20), against 0 to 3 for every realistic arm. So between about 0.5 and about 0.9 the gap is discovery. It is not the gate (after
the fix 72% of the true routines pass it), not the search (the prefix-closed search gets there with the right library), and, from
the 80-cycle run, not a matter of running longer. The arm is a diagnostic, not a design: its proposals come from the world's
generator.

The token-space miner is the only realistic arm that moved on all six seeds (hier minus prefix: +0.000 +0.089 +0.022 +0.023
+0.023 +0.067, mean +0.037; all six ran the final code, and seeds 3-5 played no part in designing the arm). It counts a cut macro `b~j` as `b` and proposes `a + b`
whole, which is what the world does (a new routine is a + b of older ones) and what my first hierarchical arms of 9 Dec, which
counted `b~5` and `b~7` as different tokens, could not do. Its library is mostly chunks that are no piece of a single routine (23 of 29), and
since tasks are concatenations of routine draws, some of those are real structure of the task stream and some are chance
adjacency; I have not separated them and do not claim to know which dominate.

Two things I changed on the way, stated so they are not found later. (1) The ladder-speed variants of the anchored arm
(`-k16`, `-w120`: more candidates per sleep, a longer window) did nothing on seed 0 (k16 is identical to its base: the miner
returns fewer than 8 candidates anyway) and were stopped. (2) `cond-topk-prefix-norm-hier` (canonical-form programs for the flat
miner and the token-space miner on top) was written after the pilots above and only smoke-tested (10 cycles, no crash); it is
in the study with a reading of its own (N8), and its seeds 0-2 are not a pilot.

The study. `study=diagnose`, seeds 0-39, 40 cycles, the 7 arms below, paired with the stored cond-topk by seed (and, for P2 and
P4, with `cond-topk-oracle-all` from the oracle study that is running now), scored by `scripts/diagnose_oracle.py` (N1-N8
added, tested): cond-topk-prefix, cond-topk-prefix-norm, cond-topk-prefix-anchored-norm, cond-topk-prefix-hier,
cond-topk-prefix-norm-hier, cond-topk-prefix-oracle-propose, cond-topk-prefix-oracle-all. NOT run, so not judged: D1-D6 (the
anchored miner without canonical form: its pilots, run before the gate fix, were -0.06 and +0.03 against cond-topk) and E1-E5 (the composition arms,
which are inert, above). Q3 and Q5 are judged from the oracle study that is already running.

Readings. A reading holds if the paired mean difference in deployed pass at cycle 40 meets its bound and its bootstrap 95% CI
excludes 0. My beliefs, written now from the pilots above, which are not evidence:

- N1. Perfect proposals lift deployed pass by >= +0.15 over cond-topk: 75%. The pilot says +0.26, but one of its three seeds had
  no headroom and seeds with a high base cannot gain.
- N2 (= P1). The prefix-closed search with the fixed gate lifts it by >= +0.03: 15% as registered; the pilot says +0.015.
- N3. Mining canonical-form programs adds >= +0.03 to the prefix arm (norm - prefix): 20%. The pilot says +0.007 on 3 seeds.
- N4. The anchored miner adds >= +0.03 on top of canonical form (anchored-norm - norm): 10%. The pilot says -0.05 on 3 seeds.
- N5. Some realistic arm closes at least a quarter of the gap (its lift over cond-topk / N1's lift >= 0.25): 30%. Hier is the
  candidate: +0.052 of +0.26 is 0.20 in the pilots.
- N6. The token-space miner adds >= +0.03 to the prefix arm (hier - prefix): 55%. Six seeds say +0.037 with a standard error
  of 0.014, three of them (3-5) not used in the arm's design, so about even odds that 40 seeds clear +0.03 with the CI above 0.
- N7. Some realistic arm compounds (its own cycle-20 -> 40 change >= +0.05, CI excluding 0): 8%.
- N8. Canonical form adds >= +0.03 to the token-space miner (norm-hier - hier): 25%.
- P2: 55%, P3: raised from 30% to 65% (the oracle-propose result says the ceiling is high), P4: 65%, as registered.

What each outcome sends me to do, before I see them. N1 holds and N5 fails for every arm: the lever is a better miner and
nothing else, and what I build next proposes whole routines (an association score for merging tokens, as WordPiece uses where
BPE counts, so that a + b that always go together is told from two routines that were drawn next to each other; mining at
every offset instead of at the start, because tasks begin with random primitives). Both are hypotheses and neither is built.
N5 holds for an arm: that arm goes to a pre-registered confirmation on seeds 60-99 and an 80-cycle run before I claim anything.
N6 holds: the token-space miner becomes the default for later arms. N1 fails: the pilot seeds misled me and the gap is
elsewhere; the bench is the instrument then. Whatever holds, nothing here is a claim of compounding unless N7 holds and fresh
seeds agree, and with the 80-cycle result above (nothing compounds; cond-topk's lift is a level) I expect it not to.


### Model level: the four leads, one seed (13 Dec; Kaggle 2x T4, free, 0 Colab units; pre-registered in `medha/compute/plan.py`, 12 Dec)

The `lead-students` run finished (launched 12 Dec 19:03 UTC, the kernel ended 22:52 UTC and the results were collected 13 Dec 01:16 UTC; 5 steps, 13,144 s of GPU time in total). One
student (Qwen3-4B, LoRA, 200 steps) was distilled from a no-LLM replay of 20 cycles of each arm (reference, no-knowledge,
no-policy, no-amplification, recency), and all five were judged with no library and no search on the same 96 tasks (12 per
depth, depths 1-8), pass@8. The registered reading is an exact two-sided sign test on the tasks exactly one of two students
solves, Holm across the four leads, significant at Holm p < 0.05 with more wins than losses. Result, by
`scripts/student_report.py leads`:

| lead | comparison | wins / losses | p (exact) | p (Holm) | verdict |
|---|---|---|---|---|---|
| knowledge | reference - no-knowledge | 19 / 9 | 0.087 | 0.261 | not significant |
| policy | reference - no-policy | 23 / 9 | 0.020 | 0.080 | not significant |
| amplification | reference - no-amplification | 17 / 13 | 0.585 | 0.665 | not significant |
| recency | recency - reference | 11 / 6 | 0.332 | 0.665 | not significant |

Pass@8 overall: base 0.135, reference 0.562, no-knowledge 0.458, no-policy 0.417, no-amplification 0.521, recency 0.615.

What this says and what it does not. None of the four leads is significant at the model level, so none is claimed. The signs
are what the leads predict in all four rows, and policy comes closest (raw p = 0.020, Holm 0.080), but this is one training
seed and 96 tasks: a sign test on a single student cannot tell a lead from the run-to-run variance of one LoRA fit, and the
registered rule was set for that. By depth the reference student is stronger on the deep tasks (d5-d8) and the ablated ones on
d3-d4, which is what recall of a narrower corpus looks like. A descriptive observation, not a reading, since the sets differ
by student: the reference's corpus (345 traces) covers 60 of the 96 tasks and it solves 11 of the 36 it does not cover, while
the ablated students solve 1-3 of the 27-55 theirs leave uncovered. It is the thing I would test first with more seeds, and I
am not starting them without a yes (free on Kaggle, about 3.7 GPU-hours per seed). Together with the toy-world result above
(nothing compounds; the lift is a level), the honest position at both levels is the same: the leads help, no lead is shown to
make the system improve itself without bound.


### A control for the world, not the loop (13 Dec; local, 3 seeds, 40 cycles; written before it is run)

Two hypotheses I tried this morning and dropped, so they are not tried again. (i) The association filter on the token-space miner
(`hier_assoc`, keep a candidate only if its parts meet at least twice as often as chance, WordPiece's count(ab) / (count(a)
count(b)) in place of BPE's count(ab)) changes nothing: in a traced 14-cycle run of seed 0 the miner had 0-9 candidates per sleep
(37 over 12 sleeps), nearly all with a lift well above 2, and the filter altered the chosen set at 1 sleep of 12; the two pilot
seeds that ran were identical to the arm without it, so I stopped them. Chance adjacency of two routines is not what limits that
miner; its supply is. (The code and a test are in; no study uses it.) (ii) A deep re-solve of failed tasks was tried on 9 Dec
(4x budget, +0.36 [-1.52, +2.04]) and I do not repeat it.

The question this control asks. The generator accepts a task only if it is irreducible (no program of fewer steps, up to the depth
table's cap of 5, computes it). Among up to 400 candidate draws it keeps the one with the highest lower bound on its minimum
depth, and the draws that win are mostly those that begin with two or three RANDOM primitives (p_primitive = 0.2 per draw), because
a pure routine prefix is often reducible. That is where "most tasks start with random primitives" comes from, and it is a property
of my world's filter, not of the loop: no macro of a routine can be anchored at the start of such a task, a search has to find the
random lead (23^2 to 23^3 sequences) before any macro helps, and a start-anchored miner (anchored, composition) cannot see
routines at all. Four arms switch the filter off and change nothing else: cond-topk-reducible, cond-topk-prefix-reducible,
cond-topk-prefix-hier-reducible, cond-topk-prefix-oracle-propose-reducible. The benchmark changes with the world, so levels are
NOT comparable with the studies above; only differences inside this world are, and with 3 seeds nothing here is a verdict.

What I expect, written now (descriptions of three seeds, so these are rough):
- R1. The gap between perfect proposals and the prefix arm is smaller than in the irreducible world (about +0.24 there): below
  +0.15 here: 55%.
- R2. The token-space miner adds >= +0.05 over the prefix arm (it was +0.04 there): 40%.
- R3. The prefix arm holds at least 3x as many whole routines at cycle 40 as in the irreducible world (3.3 of 86): 50%.
- R4. Some realistic arm's own cycle-20 -> 40 change is >= +0.05: 20%.
If R1 and R3 both hold, a good part of the discovery gap is the world's random leads and the loop is closer to working than the
studies above say, and the right next step is the same study in this world with 40 seeds. If neither holds, the gap is the
loop's own (proposal supply from programs a 4-symbol search can write), and the world is not what blocks it.

Result of the control (13 Dec, local, seeds 0-2, 40 cycles, one run per arm and seed; a description, not a verdict). Deployed pass at
cycle 40, with the difference to cond-topk of the same world in brackets, and the library read against the world's true routines
in canonical form (`library_vs_truth`, NORMALIZE=1; whole routines of 86):

| arm (world without the irreducibility filter) | seed 0 | seed 1 | seed 2 | mean difference | library | whole routines | newest 20 held |
|---|---|---|---|---|---|---|---|
| cond-topk | 0.511 | 0.733 | 0.689 | 0 | 16.7 | 3.3 | 0.0 |
| cond-topk-prefix | 0.533 (+0.022) | 0.778 (+0.044) | 0.733 (+0.044) | +0.037 | 18.0 | 2.7 | 0.3 |
| cond-topk-prefix-hier | 0.778 (+0.267) | 0.800 (+0.067) | 0.711 (+0.022) | +0.119 | 26.0 | 2.0 | 0.3 |
| cond-topk-prefix-oracle-propose | 0.911 (+0.400) | 0.822 (+0.089) | 0.911 (+0.222) | +0.237 | 33.7 | 31.7 | 9.0 |

- R1 fails. The gap between perfect proposals and the plain loop is +0.24 here, as in the world with the filter (+0.26), and
  +0.20 over the prefix arm: the random leading primitives of my generator are not what separates the realistic miners from the
  perfect one.
- R3 fails. The prefix arm holds 2.7 whole routines of 86 at cycle 40 (3.3 with the filter), 0.3 of the newest 20: the miners
  do not find whole routines in this world either.
- R2 holds on three seeds: the token-space miner is +0.081 over the prefix arm (+0.244, +0.022, -0.022; one seed carries it).
  Against the same loop without it, +0.119, about half of the gap here, against about a fifth in the world with the filter.
- R4 fails. Own change 20 -> 40: cond-topk -0.089, prefix -0.081, hier +0.007, perfect proposals -0.030. Even the perfect miner
  does not RISE: it holds a high level while the world deepens (its late reach is 19.8-27.2 steps against 11.8-24.6 for the plain
  loop). A level held against a growing world is the most these arms show, and "improves without bound" would need more.

So the discovery gap belongs to the loop. A search that writes programs of 4 symbols shows the miner prefixes of routines and
almost never a routine whole, in a world with and without random leads. What the hier arm does (compose a + b of macros the
library has) is the only thing so far that moves in both worlds, and it is the arm the 40-seed study tests next to the others.


### Is the gate the brake on the ladder? (13 Dec; seed 0, 40 cycles, one run per arm; a description with `RUNGS=1 scripts/discovery_trace.py`)

The libraries hold prefixes of routines, 9 to 13 steps at most, and not the routines. If the loop's own admission were refusing the
next piece, a better miner would not help. So at every sleep, for each of the 12 newest true routines, I took the longest macro the
library holds that does what a prefix of the routine does (equivalence checked on 112 inputs), extended that prefix by 3 steps, by 6
steps, or to the whole routine, and put each candidate through the loop's own gate (same validation tasks, search and baseline;
nothing added, nothing charged). About 1,100 candidates per arm over 38 sleeps.

| arm | extended by 3 steps | by 6 steps | the whole routine |
|---|---|---|---|
| cond-topk-prefix | 35% pass (n=368) | 49% (n=373) | 68% (n=432); solves 10.6 vs 9.8 of 16 validation tasks, used in 75% |
| cond-topk-prefix-hier | 30% (n=311) | 22% (n=365) | 51% (n=432); solves 10.5 vs 9.1 of 16, used in 58% |

Reading it: the gate lets a good share of what a miner would have to propose through, and more of the longer candidates than of
the shorter ones (a longer macro saves more evaluations and is used more), so a miner that proposed the next piece would be
rewarded; the arms' own sleeps proposed 296 (prefix) and 382 (hier) candidates of which 2 and 6 were whole routines. The ladder does not
climb because the next rung is never on the table, not because it is refused. That is also why more candidates per sleep
(`mine_k` 16) changed nothing: the miners already return fewer than 8. What the miners can see is limited to what a search of 4
symbols writes for the training tasks it solves, and those programs hold the first 4 to 13 steps of a routine; a longer
continuation is visible only if some task reaches it and is solved. That is a hypothesis about supply, and I do not have the
experiment that separates it from alternatives; the perfect-proposal arm says only what is possible, not how to get there.

One more thing I tried on the ladder and dropped (13 Dec, local, seeds 0-2, 40 cycles, not evidence): admission by compression of held-out
programs (`mdl_admission`) on top of the prefix-closed search, alone and with the token-space miner, on the thought that a rung that
saves evaluations but solves nothing new would then be admitted. Deployed pass minus cond-topk (0.511, 0.578, 0.711): prefix + mdl
-0.02, +0.11, -0.02 (mean +0.02); prefix + hier + mdl -0.09, -0.02, -0.15 (mean -0.09), against +0.05 for prefix + hier without it. No
study; the two configs (`search_prefix` + `mdl_admission`, with and without `hier_mining`) are not kept as arms.


### Pre-registered confirmation of the token-space miner (13 Dec; written before it is run, and before the 40-seed discovery study has finished)

Why now and not after: the token-space miner (`cond-topk-prefix-hier`) is the one realistic arm that moved on every one of six pilot
seeds in the world with the irreducibility filter (hier minus the prefix arm: +0.000 +0.089 +0.022 +0.023 +0.023 +0.067) and on
three of three in the world without it. Those seeds are inside the discovery study's seeds 0-39, which I looked at while building
the arm, so that study can only be exploratory. A confirmation on seeds the arm was never built on costs a free runner hour and
is the only thing that could turn the pilot into a claim, so I fix it now. It does not depend on what the 40-seed study shows
(if that study finds nothing, this run is simply a second look at nothing).

Design. `study=diagnose`, seeds 60-99 (40), 40 cycles, arms cond-topk-prefix-hier and cond-topk-prefix; cond-topk and reference on
the same seeds are already stored (the earlier confirmation). Judged with `scripts/diagnose_oracle.py results/diagnose --seeds 60 99`,
paired by seed, deployed pass at cycle 40 on the 45 held-out tasks of the cycle-40 world, bootstrap 95% CI:

- H1. cond-topk-prefix-hier - cond-topk >= +0.04, CI excluding 0. Belief 45% (pilot +0.052, standard error 0.028 over 6 seeds, and
  an arm picked because it looked best will regress).
- H2. cond-topk-prefix-hier - cond-topk-prefix >= +0.03, CI excluding 0. Belief 45% (pilot +0.037, standard error 0.014).
- H3. Total evaluations of the hier arm no more than 10% above cond-topk's (mean over seeds). Belief 90% (pilot ratio 0.945; the
  prefix arm's is 0.941).

What the outcomes mean. All three hold: on fresh seeds, a prefix-closed search with composition mining in token space beats
cond-topk by at least +0.04 at matched compute, and the token-space miner is what carries it over the prefix search; it becomes the
default of every later arm, and what I claim is that lift, a LEVEL like the cond-topk lift, not compounding (the 80-cycle result
says nothing compounds, and the world control above says even perfect proposals only hold a level). H1 holds and H2 fails: the
prefix-closed search with the flat miner is as good and the token-space miner adds nothing. H1 fails: the pilot was selection.


### A limit of this world for any claim about "without bound" (13 Dec; read off the pilots above, 3 seeds each)

The open-ended preset caps the curriculum at 32 steps (`max_depth = 32`) and the generator caps a routine at 24 (`grow(max_len=24)`), so the
deepest task there is is 32 steps, and `reach`, the deepest depth the sealed probe solves, cannot pass it. The best runs are already
near it at cycle 40: on seed 2, the seed that is easiest for every arm, reach at the last cycle is 23 for the plain loop, 24 for the
token-space miner, 25 for perfect proposals and, in the world without the filter, 28 for perfect proposals; on seeds 0 and 1 it is
13-19 for every arm. So the 40-cycle numbers cannot say whether a better learner would keep rising on the easy seeds, and the
80-cycle runs only test the weaker arms. A claim
of unbounded improvement in this world would first need a world whose caps move with the learner (routine and task length not bounded by
a constant), and a test that the per-cycle compute stays fixed while the depth grows. That is a build, not a run, and I have not done it.


## The oracle study, read (13 Dec; run 49041999330, commit 0c3d101, seeds 0-39, 40 cycles, paired with the stored cond-topk)

Exploratory: no verdict beyond the readings registered above. The arms are diagnostic upper bounds, not candidates.

| reading | registered belief | result |
|---|---|---|
| Q1: oracle-all writes >= 90% of test tasks in <= 4 symbols | 99% | holds (cover 0.959) |
| Q2: oracle-all - cond-topk >= +0.15 in deployed pass | 25%, then 40% after the search bench | does NOT hold: +0.077 [+0.025, +0.131] |
| Q3: oracle6 - cond-topk >= +0.05 | 15% | does not hold: +0.039 [-0.021, +0.099] |
| Q4: oracle-all - oracle6 >= +0.05 | 60% | does not hold: +0.037 [-0.007, +0.081] |
| Q5: oracle-all-free - oracle-all >= +0.03 | 55% | does not hold: +0.005 [-0.014, +0.024] |
| Q6: no compounding in any oracle arm (own change 20 -> 40 <= +0.05) | 85% | holds: -0.037, -0.037, -0.029, -0.054 |

Levels, mean over 40 seeds (deployed pass; cover; efficiency = pass among the tasks the library writes in <= 4 symbols; library size):
cond-topk 0.487, 0.376, 0.715, 20 symbols; oracle6 0.527, 0.616, 0.645, 30; oracle-all 0.564, 0.959, 0.585, 95; oracle-all-free
0.569, 0.959, 0.590, 94. Evaluations are the same in all four (600-619 thousand). Deep tasks (depth >= 10): 0.347, 0.454, 0.524, 0.528.
At 4x the budget: 0.542, 0.578, 0.630, 0.642.

What it says. (1) Handing the loop the whole true hierarchy raises what the library can write by +0.58 and what the search
finds by +0.077; of the tasks the library can write, the search finds 58% (72% with the system's own small library). (2) Free
ranking does nothing (+0.005), so it is not the price of looking a macro up. (3) Nothing compounds even with a perfect library
(Q6): the own change after cycle 20 is negative in all four arms. (4) Two of my beliefs were wrong in the same direction (Q4,
Q5: I expected the library and the ranking to matter more).

### A bench that explains Q2: a policy that has only seen primitives does not use the library (13 Dec, exploratory)

`scripts/searchbench.py` now takes `TEACHER` (tested): the policies are fit on the same 200 training tasks of each seed, written
(a) in the library's macros (the bench's default), (b) in primitives only, or (c) macros for every second task. Perfect library,
age 40, budget 600, seeds 0-7, the same 576 held-out tasks in every cell:

| policy trained on programs written | cond-topk | cond-topk + prefix-closed |
|---|---|---|
| in the library's macros | 0.682 | 0.750 |
| half in macros, half in primitives | 0.637 | 0.753 |
| in primitives only | 0.476 | 0.747 |

Reading: with the old search the same perfect library is worth 0.68 or 0.48 depending on how the policy's training programs
were written, so a library the policy has never seen used is close to dead weight (the loop's own oracle-all arm, 0.564, sits
between the two: its policy learns macros only from the programs it finds with them). The prefix-closed search does not depend on
it (0.747-0.753): it tests every prefix of every macro it applies against the goal, so a task cut in the middle of a routine is
found by equality, not by ranking. That predicts P2 and P3 in the running discovery study (prefix + oracle-all against oracle-all
and against cond-topk). I had thought of the DreamCoder step of rewriting solved programs in the new library before refitting the
policy; with prefix-closed search the bench says it is not needed, so I am not building it.

Limits: 8 seeds and one world age; the teacher is the world's true decomposition, not the loop's own programs; the bench says
nothing yet about the system's own, unaligned library (on 6 pilot seeds prefix-closed search added +0.015 there).


## The token-space miner on fresh seeds: NOT confirmed (13 Dec; seeds 60-99, 40 cycles, run locally; registered at 401cf6a)

The three readings registered before the run, scored by `scripts/diagnose_oracle.py <dir> --seeds 60 99`:

| reading | registered belief | result |
|---|---|---|
| H1: prefix-hier - cond-topk >= +0.04 in deployed pass, CI excluding 0 | 45% | does NOT hold: +0.012 [-0.024, +0.051], 19 wins / 18 losses |
| H2: prefix-hier - prefix >= +0.03, CI excluding 0 | 45% | does NOT hold: +0.012 [-0.024, +0.047], 14 / 16 |
| H3: prefix-hier uses <= 10% more evaluations than cond-topk | 90% | holds: -21 thousand [-42, -1] (-3%) |

Levels (mean of 40 seeds; deployed pass, cover): cond-topk 0.424, 0.367; prefix 0.423, 0.358; prefix-hier 0.436, 0.351. Also on
these seeds: prefix - cond-topk -0.001 [-0.037, +0.032] (P1: does not hold, as I expected at 15%); nobody compounds (own change
20 -> 40: +0.013, -0.014, +0.000; N7 does not hold).

The pilot's +0.052 (seeds 0-5) did not survive. Per seed, hier - cond-topk was 0.000, +0.178, +0.067 on seeds 0-2, the seeds the
arm was designed on, and -0.022, +0.045, +0.045 on seeds 3-5 (mean +0.023), which played no part in its design; on 40 fresh seeds it
is +0.012. The CI allows a lift of up to +0.05 and a loss of 0.02: this study cannot tell a small effect from none. A winner's
curse on three design seeds is the plain reading.

How it was run. GitHub's queue was blocked for hours behind one slow job of another study, so the 80 runs (81 with a check) ran
here on 2 cores, 03:10-05:54 UTC, with the code frozen at 401cf6a (documents and the bench script changed meanwhile, nothing the runs
import). Local Python is 3.13, GitHub's 3.12, so before trusting the pairing I re-ran the stored cond-topk on seed 60: every field
except wall-clock matched the stored GitHub run exactly. The baseline is the stored GitHub cond-topk of seeds 60-99. All 81 jobs
finished with code 0; no seed was dropped.

Cost not seen by "evaluations": median wall-clock of hier is 1.02x that of prefix (187 s against 178 s), but seed 61 took 2,138 s against
135 s (15.9x). Evaluations count programs tried, not their length, and that seed's token-space library held square-heavy macros
whose compositions build numbers of up to the 2^20-bit bound before `run_bounded` stops them. Any compute-matched claim for a
library of long macros needs steps executed or seconds, not only evaluations.

What this closes. Every realistic arm built for discovery in this round is now inert or unreplicated: canonical-form mining,
anchored mining, composition mining, the association filter, the ladder-speed knobs, mdl admission on the prefix arms, and now
the token-space miner. The one realistic lever that survived a fresh-seed pre-registered confirmation is cond-topk (+0.103 on
these same seeds, earlier). The gap that remains is the oracle's: perfect proposals through the loop's own gate (+0.26 on 3 pilot
seeds with prefix-closed search) are not matched by anything the loop can build from its own solved programs. The discovery study
on GitHub (running) re-tests hier and the norm arms on seeds 0-39 for the record, exploratory only.


## Is it supply? A diagnostic with 2x and 4x the training tasks (13 Dec; registered at 05:58 UTC, while the first pilots run)

The rung probe (above) said the gate admits the next piece of a routine and the miners never propose it, and I read that as a
shortage of solved programs that show more than the first 4-13 steps. That is a hypothesis, not yet separated from "the miners
cannot use more programs". The cheapest test of it is an intervention: `cond-topk-tasks2` and `cond-topk-tasks4` (the same arm with
`train_per_cycle` 48 and 96 instead of 24; about 2x and 4x the wake evaluations; deliberately not compute-matched, never a
candidate). Local pilots, seeds 0-2, 40 cycles, against the stored cond-topk (0.511, 0.578, 0.711; mean 0.600). Pilots are not evidence.

Beliefs, before the numbers: tasks4 lifts deployed pass by >= +0.05 on average: 55%. tasks4's library holds >= 2x the
whole true routines of cond-topk's (3.3 on seeds 0-2): 40%. Either arm's own cycle 20 -> 40 change >= +0.05: 20%.
If tasks4 gains nothing, more solved programs are not what the miners lack, and discovery from solved programs has a limit that
volume does not move (the next move would be to mine the tasks themselves, not their solutions). If it gains, the lever is
cheaper supply per evaluation (more tasks at a smaller wake budget; relabelling the failed searches' explored programs), and I would
test that at matched evaluations.

### Correction before the supply pilots are read (13 Dec, 06:10 UTC): the windows cap what extra solves can add

First pilots: tasks4 on seeds 0 and 1 gives 0.422 and 0.444 against the stored cond-topk's 0.511 and 0.578 (3.6x the
evaluations), tasks2 on seed 0 gives 0.600. Seed noise alone is about +-0.07 (45 test tasks), so these say little, but they are
not what "more solves lift the miners" predicts. Reading the code before reading more into them: the miner mines only the last
`symbolic_window` = 60 certified programs and the bigram policy is refit on the last `search_window` = 30, so a cycle with 4x the
solves pushes older programs out of both windows instead of adding to what they see. The supply test above is confounded by the
windows. Two more diagnostic arms, same seeds (0-2), registered now: `cond-topk-win4` (windows x4, supply as the reference: no extra
evaluations) and `cond-topk-tasks4-win4` (supply x4 and windows x4).
Beliefs: win4 lifts deployed pass by >= +0.03 on average: 30%. tasks4-win4 by >= +0.05: 45%; its library holds >= 2x the
whole true routines of cond-topk's: 35%. If win4 alone lifts, a longer memory is a free lever (zero evaluations) and I confirm it on
fresh seeds; if only tasks4-win4 lifts, supply matters and costs evaluations, so the next step is cheaper supply at matched evaluations.

### Erratum, 06:20 UTC: the "windows x4" arms were not what I registered

The reference's `search_window` is 0 (the policy is refit on EVERY certified program), not 30 (that is the recency lead's value).
`cond-topk-win4` and `cond-topk-tasks4-win4` set it to 120, so besides lengthening the miner's memory (60 -> 240 programs) they
SHORTENED the policy's (all -> the last 120). Their pilots (seeds 0-2) are therefore confounded and read only as what they are:
win4 as built scored -0.111 on all three seeds against the stored cond-topk, each ending with exactly 16 admitted macros (the stored
reference admitted 16, 26, 23); tasks4-win4 on seed 0 +0.022. The clean pair, registered now before it runs:
`cond-topk-mwin4` (miner window 240, nothing else) and `cond-topk-tasks4-mwin4` (supply x4, miner window 240). Beliefs: mwin4
>= +0.03 on average 25%; tasks4-mwin4 >= +0.05 35%. Same reading rules as above (diagnostic; three seeds; not evidence).

### Supply and window pilots, read (13 Dec; local, seeds 0-2, 40 cycles; diagnostic, not evidence)

Deployed pass at cycle 40 by seed (0, 1, 2), paired with the stored cond-topk; mean evaluations; whole true routines in the final
library (of 86; `scripts/library_vs_truth.py`):

| arm | pass | mean diff | evaluations (k) | whole routines |
|---|---|---|---|---|
| cond-topk (stored) | 0.511 0.578 0.711 | - | 517 | 2.3 |
| tasks2 (24 -> 48 training tasks a cycle) | 0.600 0.622 0.578 | +0.000 | 984 | 2.7 |
| tasks4 (-> 96) | 0.422 0.444 0.689 | -0.081 | 1841 | 3.3 |
| mwin4 (miner window 60 -> 240) | 0.533 0.533 0.689 | -0.015 | 536 | 2.3 |
| tasks4-mwin4 (both) | 0.444 0.578 0.644 | -0.044 | 1887 | 3.7 |
| win4 as built (miner 240, policy all -> 120; confounded) | 0.400 0.467 0.600 | -0.111 | 533 | - |
| tasks4-win4 as built (confounded) | 0.533 0.400 0.533 | -0.111 | 1939 | - |

Against my beliefs: tasks4 >= +0.05 (55%) did not happen (-0.081); tasks4-mwin4 >= +0.05 (35%) did not happen (-0.044) and it
holds 3.7 whole routines against 2.3 (1.6x, not the 2x I asked for; the 3.3 I quoted as cond-topk's was the prefix arm's number,
the stored cond-topk's is 2.3); own change 20 -> 40 >= +0.05 (20%): tasks2 +0.104 and mwin4 +0.059 on three seeds whose per-seed
values run from -0.11 to +0.33, which is noise (the stored cond-topk's own change is +0.037 on these three seeds and -0.037 over
all forty), so I do not count it.

Reading. Four times the solved programs, shown whole to a miner with four times the memory, cost 3.6x the evaluations and did not
move pass, and moved the library by about one more whole routine in 86. So the rung probe's "supply" was not a shortage of
programs: it is what the programs show. A solved task is cut part-way into a routine, behind random leading primitives, so
what it can teach is the next few steps of the newest routines and not the routines; more of the same programs show the same
steps more often. The window is a recency filter as much as a memory (win4 as built, which also shortened the policy's, did worst).
What would move discovery is information the solved programs do not carry: deeper tasks the system cannot yet solve, or the tasks
themselves (the unsolved ones) rather than their solutions. Neither is built; the oracle arms are what they would be worth.


## Where the 12-13 Dec investigation stands (13 Dec, 07:00 UTC)

The question: why do the four leads not compound, and is there a mechanism that makes the loop improve without bound?

Established, each by a pre-registered test on fresh seeds:
1. cond-topk is a real lift over the reference system: +0.103 [+0.067, +0.142] in deployed pass at a fixed budget, with 15% fewer
   evaluations (seeds 60-99). It is a level: its own change after cycle 20 is +0.013.
2. Nothing compounds. Over 40 seeds the mean reach of cond-topk grows 0.40 depth a cycle (cycles 5-10), then 0.24, 0.14, 0.05: the
   curve flattens (the oracle arms too: 11.3 at cycle 40 for oracle-all against 10.4). At 80 cycles the lift is still a level.
3. The token-space miner, the only realistic arm that moved in a 6-seed pilot, did not replicate: +0.012 [-0.024, +0.051] on 40 fresh seeds.

Exploratory (no verdicts), and consistent with each other:
4. The gap is discovery. Perfect proposals of the world's newest routines, put through the loop's own gate with prefix-closed search,
   gave +0.26 on three seeds; the realistic libraries hold 2-3 of the world's 86 routines whole at cycle 40.
5. A perfect library alone is worth little to the old search (+0.077 over 40 seeds): a policy that never saw macros used does not try
   them. Prefix-closed search removes that dependence in the bench (0.75 whatever the policy was trained on), so only with it does
   discovery pay.
6. It is not the gate (72% of true routines pass it; the next rung of a known prefix passes 22-68%), not the search (the same search
   gets +0.26 once it is handed the routines), not the run length (80 cycles), not the generator's random leading primitives (the reducible-world control shows the same gap, +0.24).
7. It is not the number of solved programs: four times the training tasks, shown whole to a miner with four times the window, cost 3.6x
   the evaluations and moved neither pass (-0.04, three seeds) nor the count of whole routines (2.3 to 3.7 of 86). What limits the miners
   is what a solved program shows, the first 4-13 steps of the newest routines, not how many there are.
8. Canonical-form, anchored, composition and association-filtered mining, a faster ladder and mdl admission on the prefix arms are
   inert; the token-space miner is, to within +-0.04, no better than none.
9. At the model level (Qwen3-4B students, one training seed, 96 judged tasks): the full system 0.562 against 0.135 for the base; removing the
   policy, knowledge or amplification lead lowers it by 0.15, 0.10 and 0.04, and adding the recency lead raises it by 0.05, but no
   lead survives Holm correction over the four.

Not established, anywhere: improvement without bound, or compounding. This world cannot show it in any case: a routine is capped at
24 steps and a task at 32, and the best 40-cycle runs already reach 23-28 on the easiest seeds (note above).

What I would do next, in order of what I think it is worth:
- Stop building miners over solved programs in this toy: five failed, and the oracle says what a proposer that knew the structure is
  worth (+0.26). The proposer in the real system is the language model, which can read the DSL and propose a routine whole. That is a
  model-level test (does the model propose routines the miner cannot, and does the gate admit them?), on Kaggle, free.
- Two more training seeds of the model-level comparison (already asked): they turn the four sign tests from "one training run" into
  something that counts. Free, about 3.7 GPU-hours a seed, one Kaggle slot shared with Mochizuki. Not started: it needs a yes.
- Any claim of compounding needs a fixed benchmark across rounds (not the world's own moving tasks), a world whose caps move with
  the learner, per-cycle compute held fixed, and fresh seeds. None of that exists yet.


## The prefix discovery study, read (13 Dec; run 49053216907, seeds 0-39, 40 cycles, paired with the stored cond-topk; judged 10:41 UTC)

The run ended "cancelled" by the job time limit: the five realistic arms have all 40 seeds, the two oracle arms 32 (8 seeds of each hit the
limit). Scored by `scripts/diagnose_oracle.py` with the readings registered above, before the results were opened. Deployed pass at cycle 40,
mean over seeds, 95% bootstrap interval.

| reading | registered | result |
|---|---|---|
| N1 perfect proposals lift deployed pass by at least +0.15 | 75% | **holds**: oracle-prefix minus cond-topk +0.258 [+0.185, +0.331], 27 of 31 seeds (n=32) |
| N2 (= P1) prefix-closed search alone lifts it by at least +0.03 | 15% | does not hold: +0.017 [-0.014, +0.049] |
| N3 canonical-form mining adds at least +0.03 to the prefix arm | 20% | does not hold: +0.032 [-0.006, +0.072] (the bound is met, the interval includes 0) |
| N4 the anchored miner adds at least +0.03 on top of canonical form | 10% | does not hold: -0.051 [-0.084, -0.020] |
| N5 some realistic arm closes at least a quarter of the gap | 30% | does not hold: the best close 0.22 of it (prefix-norm, prefix-norm-hier; token-space 0.14; prefix alone 0.08) |
| N6 the token-space miner adds at least +0.03 to the prefix arm | 55% | does not hold: +0.015 [-0.009, +0.036] |
| N7 some realistic arm compounds (cycle 20 to 40 change at least +0.05) | 8% | does not hold: the largest own change is +0.039, with perfect proposals |
| N8 canonical form adds at least +0.03 to the token-space miner | 25% | does not hold: +0.016 [-0.021, +0.060] |
| P2 prefix-closed search adds at least +0.03 on top of the whole hierarchy | 55% | **holds**: +0.182 [+0.135, +0.231] (n=32) |
| P3 the ceiling (whole hierarchy + prefix) lifts deployed pass by at least +0.20 | 65% | **holds**: +0.258 [+0.185, +0.331] |
| P4 prefix gains more where the library is aligned to the routines than on the system's own | 65% | **holds**: second difference +0.170 [+0.124, +0.218] |

What this settles, by the branch I wrote before seeing it. N1 holds and N5 fails for every realistic arm: the lever in the cut world is the
miner, and nothing else. Prefix-closed search is worth +0.18 once the library holds the true routines and +0.017 on the system's own library,
so the line "only with prefix-closed search does discovery pay" stands (P3 holds). The realistic arms that clear their own comparison with cond-topk
are canonical-form mining on the prefix arm, +0.049 [+0.013, +0.091], and canonical-form plus token-space, +0.049 [+0.015, +0.089]; Neither is a
claim of discovery: the two close a fifth of the gap (H3, no more than 10% more evaluations than cond-topk, holds for the token-space arm). Nothing compounds (N7).
The next arm this points to is the one I wrote down: propose whole routines (an association score for merging tokens, mining at every offset).
It is not built, and the ladder study (research/UNBOUNDED.md) is now where the effort goes, because in a world with cumulative structure the
loop's own miner, once its length cap is lifted, does what the cut world's miner cannot.
