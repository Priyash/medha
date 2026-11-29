"""Diagnostic for LEADS.md (H1 / EDN feasibility): do same-template facts collide in memory slots?

    python research/diag_slot_overlap.py --ckpt results/base_world.pt --n 60

Reports, for N new FactWorld facts (all share the same 3 templates = one "relation"):
  - TF-IDF slot sets chosen by SparseSlotTarget.prepare (topt), their pairwise Jaccard and union
  - live/dead slot counts in the background statistics
  - cosine of memory-layer queries at the answer-start position: same fact (other template) vs other facts
  - EDN admission: if a new key were placed at the mean answer-start query of fact m, would it enter the top-k of any
    preserved query (all positions of background probes + earlier facts' probes)? and does it enter m's own top-k?
"""

import argparse
import itertools
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.backbones import load_backbone  # noqa: E402
from medha.utils import continuation_batch  # noqa: E402
from medha.world import FactWorld  # noqa: E402


def mem_inputs(model, prompts, conts):
    """Normalised memory-layer queries at every position, top-k ids, and the continuation mask."""
    mem, cap = model.memory, {}
    h = mem.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0].detach()))
    b = continuation_batch(model, prompts, conts)
    with torch.no_grad(), model.record_slots():
        model(b.inp)
    h.remove()
    q = F.normalize(mem.q(mem.norm(cap["x"])), dim=-1)
    valid = b.inp != model.tokenizer.pad
    return q, mem.last_idx, b.mask.bool(), valid


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/base_world.pt")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--topt", type=int, default=32)
    ap.add_argument("--n_bg", type=int, default=100)
    a = ap.parse_args()
    model, ck = load_backbone(a.ckpt)
    mem, tok = model.memory, model.tokenizer
    world = FactWorld(seed=ck.get("world_seed", 0))
    world.rng = random.Random(10_000)
    facts = [world.new_fact() for _ in range(a.n)]
    K = F.normalize(mem.keys.detach(), dim=-1)
    scale = mem.log_scale.exp().item()
    print(f"slots {mem.n_slots} topk {mem.topk} live(bg>0) {int((mem.bg_counts > 0).sum())} usage {mem.usage()}")

    sets, starts = [], []
    for k, v in facts:
        qs = world.queries(k, v)
        conts = [tok.encode(ans) + [tok.eos] for _, ans in qs]
        q, idx, mask, _ = mem_inputs(model, [p for p, _ in qs], conts)
        sets.append(set(mem.select_slots(idx, mask, a.topt).tolist()))
        first = mask.float().argmax(1)  # answer-start position of each template
        starts.append(q[torch.arange(len(qs)), first])  # (3, d)
    jac = [len(s & t) / max(1, len(s | t)) for s, t in itertools.combinations(sets, 2)]
    union = set().union(*sets)
    print(f"TF-IDF sets: mean |S| {sum(map(len, sets)) / len(sets):.1f}  mean pairwise Jaccard {sum(jac) / len(jac):.3f}  "
          f"pairs with Jaccard>0.5: {sum(j > 0.5 for j in jac) / len(jac):.2%}  union {len(union)} slots for {a.n} facts")
    S = torch.stack(starts)  # (n, 3, d)
    same = torch.stack([(S[i] @ S[i].t())[torch.triu_indices(3, 3, 1).unbind()].mean() for i in range(a.n)]).mean()
    cent = F.normalize(S.mean(1), dim=-1)
    cross = (cent @ cent.t())[torch.triu_indices(a.n, a.n, 1).unbind()].mean()
    print(f"answer-start query cosine: same fact/other template {same:.3f}   across facts (centroids) {cross:.3f}")

    # EDN admission against a preserved bank: background probes (all positions) + earlier facts' probes
    bg = world.background_closed(a.n_bg)
    qb, _, _, vb = mem_inputs(model, [p for p, _ in bg], [tok.encode(x) + [tok.eos] for _, x in bg])
    bank = [qb[vb]]
    admitted, own_hit, margins = 0, 0, []
    for i, (k, v) in enumerate(facts):
        Q = torch.cat(bank)
        kth = (Q @ K.t()).topk(mem.topk, dim=-1).values[:, -1]
        key = cent[i]
        gap = (Q @ key - kth).max().item()  # >0 => new key would enter some preserved query's top-k
        margins.append(gap)
        admitted += gap < 0
        own_kth = (S[i] @ K.t()).topk(mem.topk, dim=-1).values[:, -1]
        own_hit += int(((S[i] @ key) > own_kth).all())
        qs = world.queries(k, v)
        qf, _, _, vf = mem_inputs(model, [p for p, _ in qs], [tok.encode(x) + [tok.eos] for _, x in qs])
        bank.append(qf[vf])
    print(f"EDN admission (centroid key, margin 0): {admitted}/{a.n} admitted; own top-k hit on all 3 templates "
          f"{own_hit}/{a.n}; worst-bank gap median {sorted(margins)[len(margins) // 2]:+.3f} (cosine units, x{scale:.1f} in scores)")


if __name__ == "__main__":
    main()
