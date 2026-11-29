"""EDN repair test: allocate optimised keys ONLY at subject-bearing positions, check exactness, train values.

    python -I research/diag_subject_gated_write.py --ckpt results/base_world.pt --writes 10

Positions used for new keys: the last key byte and the answer-start (delimiter) position of each template.
Bank = every position of 200 background closed-book probes + 200 reading-task sequences + every earlier write's probes.
A key is admitted only if cos(b, key) < kth_b - margin for ALL bank queries (exact non-interference).
Then only the new value rows are trained (CE on answer+EOS, 3 templates). We report at-write recall, final retention,
background (in-bank and held-out), reading, and max |logit change| on bank sequences (should be exactly 0).
"""

import argparse
import random
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.backbones import load_backbone  # noqa: E402
from medha.inference import Decoder  # noqa: E402
from medha.utils import continuation_batch, model_batch, per_sample_loss  # noqa: E402
from medha.world import FactWorld  # noqa: E402


def read_q(model, pairs):
    tok = model.tokenizer
    b = continuation_batch(model, [p for p, _ in pairs], [tok.encode(a) + [tok.eos] for _, a in pairs])
    with torch.no_grad(), model.record_slots() as mem:
        logits = model(b.inp)
    return mem.last_q, b.inp != tok.pad, logits


def separate(own, own_kth, bank, bank_kth, margin, own_margin, steps=400):
    k = own.clone().requires_grad_(True)
    opt = torch.optim.Adam([k], lr=0.05)
    for _ in range(steps):
        ku = F.normalize(k, dim=-1)
        reach = F.relu(own_kth + own_margin - (own * ku).sum(-1)).sum()
        leak = F.relu(bank @ ku.t() - (bank_kth - margin)[:, None]).sum()
        if leak.item() == 0 and reach.item() == 0:
            break
        opt.zero_grad()
        (10 * reach + leak).backward()
        opt.step()
    return F.normalize(k.detach(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/base_world.pt")
    ap.add_argument("--writes", type=int, default=10)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--own_margin", type=float, default=0.05)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--positions", default="key_last,answer_start")  # also: answer_all
    ap.add_argument("--no_bank", action="store_true", help="pathway upper bound: skip the exclusion check")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, ck = load_backbone(a.ckpt)
    model.eval()
    mem, tok, reader = model.memory, model.tokenizer, Decoder(model)
    for p in model.parameters():
        p.requires_grad_(False)
    world = FactWorld(seed=ck.get("world_seed", 0))
    bg_in, bg_out = world.background_closed()[:600], world.background_closed()[600:]
    reading = world.background_reading(random.Random(5), 200)
    reading_eval = world.background_reading(random.Random(77), 200)
    bank_pairs = bg_in + reading
    qb, vb, logits0 = read_q(model, bank_pairs)
    bank = qb[vb]
    print(f"bank {bank.shape[0]} queries | base: bg_in {reader.evaluate(bg_in):.3f} bg_out {reader.evaluate(bg_out):.3f} "
          f"reading {reader.evaluate(reading_eval):.3f}")
    world.rng = random.Random(10_000)
    want = set(a.positions.split(","))
    written, at_write = [], []
    for w in range(a.writes):
        key, val = world.new_fact()
        qs = world.queries(key, val)
        q, v, _ = read_q(model, qs)
        own = []
        for j, (p, _) in enumerate(qs):
            P, s = len(p.encode()), p.index(key)
            pos = {"key_last": [s + len(key)], "answer_start": [P],
                   "answer_all": list(range(P, int(v[j].sum())))}  # input index (BOS at 0)
            own += [q[j, i] for t in want for i in pos[t]]
        own = torch.stack(own)
        bank_kth = mem.kth_cosine(bank)
        keys = separate(own, mem.kth_cosine(own), bank, bank_kth, a.margin, a.own_margin)
        if a.no_bank:
            keys = own
        ok = (bank @ keys.t() < (bank_kth - a.margin)[:, None]).all(0) | a.no_bank
        ok &= (own * keys).sum(-1) > mem.kth_cosine(own) - 1e-6
        new = mem.grow(keys[ok]) if ok.any() else torch.zeros(0, dtype=torch.long)
        if len(new):
            mem.values.requires_grad_(True)
            mask = torch.zeros(mem.n_slots, 1)
            mask[new] = 1
            opt = torch.optim.Adam([mem.values], lr=a.lr)
            b = model_batch(model, qs)
            for st in range(a.steps):
                loss = per_sample_loss(model(b.inp), b.tgt, b.mask).mean()
                if st in (0, a.steps - 1):
                    print(f"   step {st} loss {loss.item():.3f}")
                opt.zero_grad()
                loss.backward()
                mem.values.grad.mul_(mask)
                opt.step()
            mem.values.requires_grad_(False)
        rec = reader.evaluate(qs)
        at_write.append(rec)
        written += qs
        bank = torch.cat([bank, q[v]])
        print(f"write {w + 1:2d}: admitted {int(ok.sum())}/{len(ok)} keys, at-write recall {rec:.2f}, slots {mem.n_slots}")
    _, _, logits1 = read_q(model, bank_pairs)
    drift = (logits1 - logits0).abs()[vb].max().item()
    print(f"final: retention {reader.evaluate(written):.3f} (mean at-write {sum(at_write) / len(at_write):.3f}) | "
          f"bg_in {reader.evaluate(bg_in):.3f} bg_out {reader.evaluate(bg_out):.3f} reading {reader.evaluate(reading_eval):.3f} | "
          f"max |dlogit| on bank seqs {drift:.2e}")


if __name__ == "__main__":
    main()
