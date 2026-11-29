"""Does a SAMPLED bank give a conformal leak bound?  (CPS bank-scaling diagnostic, research/LEADS.md Phase 2)

    python -I research/diag_conformal_bank.py --ckpt results/base_world.pt

No training: we only ask whether side gates would OPEN on held-out preserved sequences.
- preserved population = background closed-book probes (300 facts x 3 templates) + reading-task sequences
- calibration bank = N sequences sampled from it; held-out test = disjoint sequences from the same population
- keys = per-offset centroid keys of M new facts (CPS rule), theta = max over the bank + delta
Conformal prediction (rank argument, e.g. Bates et al. 2104.08279): for a key fixed independently of the bank, a fresh
exchangeable sequence opens it with probability <= 1/(N+1) (marginal); after K keys, P(any opens) <= K/(N+1).
We print the measured per-key open rate x (N+1) (should be <= ~1) and the any-gate rate vs the bound, and the coreset
(farthest-point) covering radius needed for a SOUND compressed bank (theta = max_coreset + r).
"""

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.cortex import load_backbone  # noqa: E402
from medha.utils import continuation_batch  # noqa: E402
from medha.world import FactWorld  # noqa: E402


def seq_queries(model, pairs):
    """List of (positions x d) unit read queries, one tensor per sequence."""
    tok, out = model.tokenizer, []
    for i in range(0, len(pairs), 256):
        ch = pairs[i:i + 256]
        b = continuation_batch(model, [p for p, _ in ch], [tok.encode(a) + [tok.eos] for _, a in ch])
        with torch.no_grad(), model.record_slots() as mem:
            model(b.inp)
        v = b.inp != tok.pad
        out += [mem.last_q[j][v[j]] for j in range(len(ch))]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/base_world.pt")
    ap.add_argument("--facts", type=int, default=100)
    ap.add_argument("--delta", type=float, default=0.02)
    a = ap.parse_args()
    torch.manual_seed(0)
    model, ck = load_backbone(a.ckpt)
    model.eval()
    world = FactWorld(seed=ck.get("world_seed", 0))
    pop = world.background_closed() + world.background_reading(random.Random(5), 900)  # 900 + 900 sequences
    random.Random(0).shuffle(pop)
    Q = seq_queries(model, pop)
    allq = torch.cat(Q)
    mu = allq.mean(0)
    ev, U = torch.linalg.eigh(torch.cov((allq - mu).t()) + 1e-3 * torch.eye(allq.shape[1]))
    W = U @ torch.diag(ev.rsqrt()) @ U.t()
    A = [F.normalize((q - mu) @ W, dim=-1) for q in Q]
    test, pool = A[:600], A[600:]
    world.rng = random.Random(10_000)
    new = [world.new_fact() for _ in range(a.facts)]
    NQ = seq_queries(model, [qa for k, v in new for qa in world.queries(k, v)])
    cand = []  # (centroid key, own addresses) per fact x offset
    for f in range(a.facts):
        own = [F.normalize((NQ[3 * f + t] - mu) @ W, dim=-1) for t in range(3)]
        for t in range(3):
            own[t] = own[t][-5:]  # 4 answer bytes + EOS-predicting position (inputs end with the answer)
        for off in range(5):
            o = torch.stack([own[t][off] for t in range(3)])
            cand.append((F.normalize(o.mean(0), dim=0), o))
    T = torch.cat(test)
    seg = torch.repeat_interleave(torch.arange(len(test)), torch.tensor([len(t) for t in test]))
    print(f"population {len(A)} seqs; test {len(test)} seqs; candidate keys {len(cand)}")
    print(f"{'N bank seqs':>11s} {'admit':>6s} {'K':>5s} {'per-key open x(N+1)':>20s} {'any-gate open':>14s} {'bound K/(N+1)':>14s}")
    for N in (75, 150, 300, 600, 1200):
        bank = torch.cat(pool[:N])
        keys, ths = [], []
        for k, o in cand:
            th = (bank @ k).max() + a.delta
            if bool(((o @ k) > th).all()):
                keys.append(k)
                ths.append(th)
        K = torch.stack(keys)
        th = torch.stack(ths)
        open_pos = (T @ K.t()) > th  # (positions, K)
        open_seq = torch.stack([open_pos[seg == i].any(0) for i in range(len(test))])
        per_key = open_seq.float().mean(0)
        anyg = open_seq.any(1).float().mean()
        print(f"{N:11d} {len(keys) / len(cand):6.2f} {len(keys):5d} {per_key.mean() * (N + 1):20.2f} {anyg:14.3f} "
              f"{min(1.0, len(keys) / (N + 1)):14.3f}")
    # coreset: farthest-point sampling on the largest bank, covering radius in euclidean units (|b.k - c.k| <= ||b-c||)
    bank = torch.cat(pool[:1200])
    idx = [0]
    d = (bank - bank[0]).norm(dim=-1)
    for m in range(1, 4097):
        if m in (64, 256, 1024, 4096):
            print(f"coreset {m:5d} of {len(bank)} vectors: covering radius {d.max():.3f} (theta inflation, cosine units)")
        j = int(d.argmax())
        idx.append(j)
        d = torch.minimum(d, (bank - bank[j]).norm(dim=-1))


if __name__ == "__main__":
    main()
