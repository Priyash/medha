"""Conjunctive (subject x offset) gates: wider for paraphrases, narrower for siblings?  (CPS Problem 4 diagnostic)

    python -I research/diag_conjunctive_gate.py --ckpt results/base_world.pt

No training; we measure gate coverage and leak only.
  plain CPS : every answer offset j has key k_j, theta_j = max_bank cos + delta (unconditional).
  conjunctive: offset 0 (answer start, the most subject-bearing position) is the SUBJECT gate s (unconditional radius).
              Offsets 1..4 open only if s opened earlier in the same sequence; their radius is certified only against
              bank positions of sequences where s opened (usually none) -> theta_j = max(that max + delta, floor).
              Exactness is kept: a bank sequence either never opens s, or is explicitly checked.
Keys are fitted on templates 0,1; template 2 is the unseen paraphrase. Bank = N preserved sequences; test = held-out ones.
"""

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.cortex import load_backbone  # noqa: E402
from medha.world import FactWorld  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from diag_conformal_bank import seq_queries  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/base_world.pt")
    ap.add_argument("--facts", type=int, default=100)
    ap.add_argument("--N", type=int, default=600)
    ap.add_argument("--delta", type=float, default=0.02)
    a = ap.parse_args()
    model, ck = load_backbone(a.ckpt)
    model.eval()
    world = FactWorld(seed=ck.get("world_seed", 0))
    pop = world.background_closed() + world.background_reading(random.Random(5), 900)
    random.Random(0).shuffle(pop)
    Q = seq_queries(model, pop)
    allq = torch.cat(Q)
    mu = allq.mean(0)
    ev, U = torch.linalg.eigh(torch.cov((allq - mu).t()) + 1e-3 * torch.eye(allq.shape[1]))
    W = U @ torch.diag(ev.rsqrt()) @ U.t()
    A = [F.normalize((q - mu) @ W, dim=-1) for q in Q]
    test, bankseqs = A[:600], A[600:600 + a.N]
    bank = torch.cat(bankseqs)
    world.rng = random.Random(10_000)
    new = [world.new_fact() for _ in range(a.facts)]
    NQ = seq_queries(model, [qa for k, v in new for qa in world.queries(k, v)])
    own = [[F.normalize((NQ[3 * f + t] - mu) @ W, dim=-1)[-5:] for t in range(3)] for f in range(a.facts)]

    def opens(seq, k, th):
        return (seq @ k) > th  # per position

    for floor in (None, 0.9, 0.8, 0.7, 0.6):
        cov_tr = cov_ho = 0
        leak = torch.zeros(len(test), dtype=torch.bool)
        admitted = 0
        for f in range(a.facts):
            keys = [F.normalize((own[f][0][j] + own[f][1][j]) / 2, dim=0) for j in range(5)]
            ths = [(bank @ k).max() + a.delta for k in keys]
            ok = all(bool((torch.stack([own[f][0][j], own[f][1][j]]) @ keys[j] > ths[j]).all()) for j in range(5))
            if not ok:
                continue
            admitted += 1
            if floor is not None:  # conjunctive radii for offsets 1..4
                s_open = [opens(sq, keys[0], ths[0]) for sq in bankseqs]
                for j in range(1, 5):
                    cond = [sq[torch.cumsum(so.long(), 0) > 0] for sq, so in zip(bankseqs, s_open) if so.any()]
                    mx = max([float((c @ keys[j]).max()) for c in cond if len(c)] or [-1.0])
                    ths[j] = torch.tensor(max(mx + a.delta, floor))
            covered = lambda t: all(bool(own[f][t][j] @ keys[j] > ths[j]) for j in range(5))  # noqa: E731
            cov_tr += covered(0) and covered(1)
            cov_ho += covered(2)
            for i, sq in enumerate(test):
                if floor is None:
                    leak[i] |= any(bool(opens(sq, keys[j], ths[j]).any()) for j in range(5))
                else:
                    leak[i] |= bool(opens(sq, keys[0], ths[0]).any())  # offsets 1..4 can only open after this
        name = "plain CPS" if floor is None else f"conjunctive, floor {floor}"
        print(f"{name:24s} admitted {admitted}/{a.facts}  held-out-template full coverage {cov_ho / max(1, admitted):.2f}  "
              f"held-out preserved seqs with any leak {leak.float().mean():.3f}")


if __name__ == "__main__":
    main()
