"""Pre-registered test of Lead 2 (schema-consistency routing) in the McClelland-McNaughton-Lampinen setting.

A small network learns items from a hierarchy (input: one-hot item; output: binary attributes inherited
along a tree path, plus item-specific ones). After the old items are learned, new items arrive one by
one. A new item is either schema-CONSISTENT (a new leaf under an existing branch: its attributes project
onto known dimensions) or INCONSISTENT (a new combination that contradicts its branch: a new dimension).

Every arm spends the same compute per new item (`steps` updates of `batch` examples):
  fast        focused: the batch is the new item only
  slow        interleaved: the new item mixed with its most similar old items (similarity-weighted replay)
  random      a random half of items go fast, the rest slow (the null for routing)
  schema      route by consistency measured BEFORE learning: (1 - normalised initial error) >= threshold
              goes fast; the rest go slow
Deviation (logged before judging the hypothesis): the first version scored consistency by mean BCE over
all attribute bits; inactive bits diluted it (scores 0.74 vs 0.73, routing accuracy 0.5), so it now
counts mispredicted bits relative to the item's active bits. Deviation 2: the old schema was under-fit
(plain SGD), so no score could separate the kinds; it is now fit with Adam to near-zero error first.
Metrics after the stream: error on new items (learning) and the rise in error on old items (interference).
Prediction: schema keeps interference close to slow's while learning consistent items as fast as fast,
and beats random on the combined score. Falsified if schema is not better than random on
(new error + interference), or if fast-routed consistent items interfere more than slow-routed ones.

    python research/schema_experiment.py --seeds 0 1 2 3 4 5 6 7 8 9
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

import torch
import torch.nn.functional as F

DEPTH, NODE_BITS, LEAF_BITS = 3, 3, 2


def tree_attributes(rng):
    """Attributes per leaf of a binary tree: each node owns NODE_BITS features; a leaf inherits its path."""
    n_nodes = 2 ** (DEPTH + 1) - 1
    width = n_nodes * NODE_BITS + 64 * LEAF_BITS
    leaves = []
    for leaf in range(2 ** DEPTH):
        v = torch.zeros(width)
        node = 0
        for d in range(DEPTH):
            v[node * NODE_BITS:(node + 1) * NODE_BITS] = 1
            node = 2 * node + 1 + ((leaf >> (DEPTH - 1 - d)) & 1)
        v[node * NODE_BITS:(node + 1) * NODE_BITS] = 1
        leaves.append(v)
    return leaves, width, n_nodes


def make_item(base, slot, width, n_nodes, rng, inconsistent=False, other=None):
    v = base.clone()
    start = n_nodes * NODE_BITS + slot * LEAF_BITS
    v[start:start + LEAF_BITS] = 1
    if inconsistent:  # a new dimension: swap in half of another branch's path features
        diff = ((other - base) > 0).nonzero().flatten().tolist()
        gone = ((base - other) > 0).nonzero().flatten().tolist()
        for i in rng.sample(diff, len(diff) // 2):
            v[i] = 1
        for i in rng.sample(gone, len(gone) // 2):
            v[i] = 0
    return v


class Net(torch.nn.Module):
    def __init__(self, n_items, width, hidden=24):
        super().__init__()
        self.emb = torch.nn.Embedding(n_items, hidden)
        self.out = torch.nn.Sequential(torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, width))

    def forward(self, idx):
        return self.out(self.emb(idx))


def err(net, idx, targets):
    with torch.no_grad():
        return float(F.binary_cross_entropy_with_logits(net(idx), targets))


def run(arm: str, seed: int, n_new: int = 16, steps: int = 30, batch: int = 8, lr: float = 0.05,
        threshold: float = 0.5) -> dict:
    rng, g = random.Random(seed), torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)
    leaves, width, n_nodes = tree_attributes(rng)
    old = [make_item(l, i, width, n_nodes, rng) for i, l in enumerate(leaves)]
    new, kinds = [], []
    for j in range(n_new):
        bad = j % 2 == 1
        base = rng.choice(leaves)
        other = rng.choice([l for l in leaves if not torch.equal(l, base)])
        new.append(make_item(base, len(old) + j, width, n_nodes, rng, inconsistent=bad, other=other))
        kinds.append("inconsistent" if bad else "consistent")
    net = Net(len(old) + n_new, width)
    opt = torch.optim.SGD(net.parameters(), lr=lr)
    old_idx, old_t = torch.arange(len(old)), torch.stack(old)
    pre = torch.optim.Adam(net.parameters(), lr=1e-2)
    for _ in range(1500):  # learn the old schema to near-zero error first (deviation 2)
        pre.zero_grad()
        F.binary_cross_entropy_with_logits(net(old_idx), old_t).backward()
        pre.step()
    # a new item's embedding starts at the mean of its nearest old item's family (the "known dimensions")
    with torch.no_grad():
        for j, v in enumerate(new):
            sims = torch.stack([(v * o).sum() / (v + o).clamp(max=1).sum() for o in old])
            net.emb.weight[len(old) + j] = net.emb.weight[int(sims.argmax())]
    before_old = err(net, old_idx, old_t)
    with torch.no_grad():
        schema_fit = float(((net(old_idx) > 0).float() == old_t).float().mean())
    routes, scores = [], []
    for j, v in enumerate(new):
        i = len(old) + j
        with torch.no_grad():
            wrong = int(((net(torch.tensor([i]))[0] > 0).float() != v).sum())
        consistency = max(0.0, 1 - wrong / float(v.sum()))  # share of the item's attributes already predicted
        scores.append(consistency)
        if arm == "fast":
            route = "fast"
        elif arm == "slow":
            route = "slow"
        elif arm == "random":
            route = "fast" if rng.random() < 0.5 else "slow"
        else:
            route = "fast" if consistency >= threshold else "slow"
        routes.append(route)
        n_steps = steps
        if arm == "schema-realloc":  # EXPLORATORY (post hoc): fast items 10 steps, slow 50; same mean
            n_steps = 10 if route == "fast" else 50
        sims = torch.stack([(v * o).sum() / (v + o).clamp(max=1).sum() for o in old])
        near = sims.topk(batch - 1).indices
        for _ in range(n_steps):
            if route == "fast":
                idx, tgt = torch.full((batch,), i), v.expand(batch, -1)
            else:  # similarity-weighted interleaving
                pick = near[torch.multinomial(sims[near] + 1e-3, batch - 1, replacement=True, generator=g)]
                idx = torch.cat([torch.tensor([i]), pick])
                tgt = torch.cat([v[None], old_t[pick]])
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(net(idx), tgt).backward()
            opt.step()
    new_idx = torch.arange(len(old), len(old) + n_new)
    new_t = torch.stack(new)
    per_new = [err(net, torch.tensor([len(old) + j]), new[j][None]) for j in range(n_new)]
    return {"arm": arm, "seed": seed, "schema_fit": schema_fit, "new_error": err(net, new_idx, new_t),
            "interference": err(net, old_idx, old_t) - before_old,
            "consistent_new_error": statistics.mean(e for e, k in zip(per_new, kinds) if k == "consistent"),
            "inconsistent_new_error": statistics.mean(e for e, k in zip(per_new, kinds) if k == "inconsistent"),
            "routing_accuracy": sum((r == "fast") == (k == "consistent") for r, k in zip(routes, kinds)) / n_new,
            "consistency_scores": {k: statistics.mean(s for s, kk in zip(scores, kinds) if kk == k)
                                   for k in ("consistent", "inconsistent")}}


def boot_ci(xs, n=4000, seed=0):
    rng = random.Random(seed)
    bs = sorted(statistics.mean(rng.choice(xs) for _ in xs) for _ in range(n))
    return round(statistics.mean(xs), 4), round(bs[int(0.025 * n)], 4), round(bs[int(0.975 * n) - 1], 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    ap.add_argument("--out", default="results/schema")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {arm: [run(arm, s) for s in args.seeds] for arm in ("fast", "slow", "random", "schema", "schema-realloc")}
    (out / "runs.json").write_text(json.dumps(res, indent=1))
    summary = {}
    for arm, rs in res.items():
        combined = [r["new_error"] + r["interference"] for r in rs]
        summary[arm] = {"new_error": boot_ci([r["new_error"] for r in rs]),
                        "interference": boot_ci([r["interference"] for r in rs]),
                        "combined": boot_ci(combined),
                        "consistent_new_error": boot_ci([r["consistent_new_error"] for r in rs]),
                        "inconsistent_new_error": boot_ci([r["inconsistent_new_error"] for r in rs])}
    d = [a["new_error"] + a["interference"] - (b["new_error"] + b["interference"])
         for a, b in zip(res["schema"], res["random"])]
    summary["schema_minus_random_combined"] = boot_ci(d)
    d2 = [a["new_error"] + a["interference"] - (b["new_error"] + b["interference"])
          for a, b in zip(res["schema-realloc"], res["random"])]
    summary["realloc_minus_random_combined"] = boot_ci(d2)
    summary["schema_fit"] = statistics.mean(r["schema_fit"] for r in res["schema"])
    summary["routing_accuracy"] = statistics.mean(r["routing_accuracy"] for r in res["schema"])
    summary["consistency_scores"] = res["schema"][0]["consistency_scores"]
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
