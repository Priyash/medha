"""Can ANY frozen key separate a new fact from the preserved bank?  (EDN repair diagnostic, research/LEADS.md)

    python -I research/diag_separability.py --ckpt results/base_world.pt --n 12

For each new FactWorld fact and each position type (template prefix, key bytes, key-last byte, answer-start
(delimiter), later answer bytes, EOS-predicting position) we report
  near : max cosine between the fact's own queries there and any bank query
  raw  : best margin of the raw-query key  (min over own [q.k - kth] and bank [kth_b - b.k])
  opt  : best margin after optimising a unit key (soft max-min; "QP" repair d)
A key is admissible and read by all 3 templates iff margin > 0.
"""

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.backbones import load_backbone  # noqa: E402
from medha.utils import continuation_batch  # noqa: E402
from medha.world import FactWorld  # noqa: E402


def read_q(model, pairs):
    tok = model.tokenizer
    b = continuation_batch(model, [p for p, _ in pairs], [tok.encode(a) + [tok.eos] for _, a in pairs])
    with torch.no_grad(), model.record_slots() as mem:
        model(b.inp)
    return mem.last_q, b.inp != tok.pad, b.mask.bool()


def position_types(prompt, key, ans_len):
    """Per input position (BOS=0, prompt bytes 1..P, answer bytes ...) -> type name."""
    P, s = len(prompt.encode()), prompt.index(key)
    types = ["bos"]
    for i in range(P):
        if s <= i < s + len(key):
            types.append("key_last" if i == s + len(key) - 1 else "key")
        else:
            types.append("delim/answer_start" if i == P - 1 else "template")
    types += ["answer"] * (ans_len - 1) + ["eos_pred"]
    return types


def best_margin(own, kth_o, bank, kth_b, steps=300):
    u = F.normalize(own.mean(0), dim=0).clone().requires_grad_(True)
    opt = torch.optim.Adam([u], lr=0.05)
    for _ in range(steps):
        k = F.normalize(u, dim=0)
        m = torch.cat([own @ k - kth_o, kth_b - bank @ k])
        loss = 0.02 * torch.logsumexp(-m / 0.02, 0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        k = F.normalize(u, dim=0)
        return float(torch.cat([own @ k - kth_o, kth_b - bank @ k]).min())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/base_world.pt")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--n_bg", type=int, default=200)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, ck = load_backbone(a.ckpt)
    mem = model.memory
    world = FactWorld(seed=ck.get("world_seed", 0))
    bg = world.background_closed(a.n_bg)
    qb, vb, _ = read_q(model, bg)
    bank = qb[vb]
    kth_b = mem.kth_cosine(bank)
    print(f"bank {bank.shape[0]} queries; kth cosine mean {kth_b.mean():.3f} min {kth_b.min():.3f} max {kth_b.max():.3f}")
    world.rng = random.Random(10_000)
    rows = {}
    for _ in range(a.n):
        key, val = world.new_fact()
        qs = world.queries(key, val)
        q, v, _ = read_q(model, qs)
        by_type = {}
        for j, (p, ans) in enumerate(qs):
            types = position_types(p, key, len(ans.encode()) + 1)
            for t_idx, t in enumerate(types[: int(v[j].sum())]):
                by_type.setdefault(t, []).append(q[j, t_idx])
        for t, lst in by_type.items():
            own = torch.stack(lst)
            kth_o = mem.kth_cosine(own)
            near = float((own @ bank.t()).max())
            raw = min(float(torch.cat([own @ x - kth_o, kth_b - bank @ x]).min()) for x in own)
            rows.setdefault(t, []).append((near, raw, best_margin(own, kth_o, bank, kth_b)))
    print(f"{'position':20s} {'near-bank cos':>14s} {'raw margin':>11s} {'opt margin':>11s} {'admissible(opt)':>16s}")
    for t, r in rows.items():
        n = len(r)
        print(f"{t:20s} {sum(x[0] for x in r) / n:14.3f} {sum(x[1] for x in r) / n:11.3f} {sum(x[2] for x in r) / n:11.3f} "
              f"{sum(x[2] > 0 for x in r):>10d}/{n}")


if __name__ == "__main__":
    main()
