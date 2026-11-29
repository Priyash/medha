"""EDN repair test: a separate WHITENED address space for appended write-slots, exact bank check, values trained.

    python -I research/diag_whitened_side_write.py --ckpt results/base_world.pt --writes 20

Native top-k reads (raw unit queries) are untouched. Appended slots are read through a second address:
    a(x) = normalise(W (q(x) - mu)),  W = (Cov_bank + eps I)^(-1/2)   (mean-centred, ZCA-whitened read query)
slot j fires (hard gate, weight 1) iff cos(a, kappa_j) > theta_j. Per write, one key per answer offset (centroid over
the trained templates), and theta_j is set just above the bank's best match: theta_j = max_b cos(a_b, kappa_j) + delta.
The key is admitted iff all its own trained queries still clear theta_j. Bank sequences are then bit-identical.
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


class SideMemory:
    def __init__(self, mem, mu, W):
        self.mem, self.mu, self.W = mem, mu, W
        d = mu.shape[0]
        self.keys, self.theta = torch.zeros(0, d), torch.zeros(0)
        self.values = torch.zeros(0, mem.values.shape[1], requires_grad=True)
        self.orig = mem.forward
        mem.forward = self.forward

    def address(self, x):
        return F.normalize((self.mem.queries(x) - self.mu) @ self.W, dim=-1)

    def forward(self, x):
        out = self.orig(x)
        if len(self.keys) == 0:
            return out
        gate = (self.address(x) @ self.keys.t() > self.theta).float()
        return out + gate @ self.values

    def grow(self, k, th):
        self.keys, self.theta = torch.cat([self.keys, k]), torch.cat([self.theta, th])
        self.values = torch.cat([self.values.detach(), torch.zeros(len(k), self.values.shape[1])]).requires_grad_(True)
        return torch.arange(len(self.keys) - len(k), len(self.keys))


def addresses(model, side, pairs):
    tok, cap = model.tokenizer, {}
    h = model.memory.register_forward_pre_hook(lambda m, a: cap.__setitem__("x", a[0].detach()))
    b = continuation_batch(model, [p for p, _ in pairs], [tok.encode(a) + [tok.eos] for _, a in pairs])
    with torch.no_grad():
        logits = model(b.inp)
        A = side.address(cap["x"]) if side is not None else model.memory.queries(cap["x"])
    h.remove()
    return A, b.inp != tok.pad, b.mask.bool(), logits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="results/base_world.pt")
    ap.add_argument("--writes", type=int, default=20)
    ap.add_argument("--delta", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=150)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--train_templates", default="0,1,2")
    ap.add_argument("--no_whiten", action="store_true")
    ap.add_argument("--whiten_on", default="all", help="all | answer: estimate mu, W from answer-region bank queries")
    ap.add_argument("--siblings", type=int, default=0, help="add N 'dream' sibling keys x 3 templates, answered by the original model")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, ck = load_backbone(a.ckpt)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    reader = Decoder(model)
    world = FactWorld(seed=ck.get("world_seed", 0))
    bg_in, bg_out = world.background_closed()[:600], world.background_closed()[600:]
    reading_eval = world.background_reading(random.Random(77), 200)
    bank_pairs = bg_in + world.background_reading(random.Random(5), 200)
    if a.siblings:  # dreams: same templates, random unseen subjects, answers from the frozen original model
        from medha.world.facts import TEMPLATES, word
        r = random.Random(99)
        sib = [t(word(r, world.key_len)) for _ in range(a.siblings) for t in TEMPLATES]
        outs = reader.generate(sib, (), 0.0, world.val_len + 1)
        tok = model.tokenizer
        bank_pairs += [(p, tok.decode([t for t in o if t != tok.eos])) for p, o in zip(sib, outs)]
    Q, valid, amask, logits0 = addresses(model, None, bank_pairs)
    q = Q[amask] if a.whiten_on == "answer" else Q[valid]
    mu = q.mean(0)
    C = torch.cov((q - mu).t()) + 1e-3 * torch.eye(q.shape[1])
    ev, U = torch.linalg.eigh(C)
    W = torch.eye(q.shape[1]) if a.no_whiten else U @ torch.diag(ev.rsqrt()) @ U.t()
    side = SideMemory(model.memory, mu, W)
    A, v, _, _ = addresses(model, side, bank_pairs)
    bank = A[v]
    tr = [int(t) for t in a.train_templates.split(",")]
    world.rng = random.Random(10_000)
    written, held, at_write, admitted = [], [], [], 0
    for w in range(a.writes):
        key, val = world.new_fact()
        qs = world.queries(key, val)
        train = [qs[t] for t in tr]
        A, v, m, _ = addresses(model, side, train)
        ks, ths, miss, dead = [], [], [], []
        n_off = int(m[0].sum())
        for off in range(n_off):  # one key per answer offset, centroid over the trained templates
            own = torch.stack([A[j, int(m[j].float().argmax()) + off] for j in range(len(train))])
            k = F.normalize(own.mean(0), dim=0)
            th = (bank @ k).max() + a.delta
            if bool(((own @ k) > th).all()):
                ks.append(k)
                ths.append(th)
            else:  # fallback: one key per template query (smaller radius, less generalisation)
                miss.append(off)
                for o in own:
                    th1 = (bank @ o).max() + a.delta
                    if th1 < 1.0 - 1e-4:
                        ks.append(o)
                        ths.append(th1)
                    else:
                        dead.append(off)
        admitted += not dead
        if ks:
            new = side.grow(torch.stack(ks), torch.stack(ths))
            mask = torch.zeros(len(side.keys), 1)
            mask[new] = 1
            opt = torch.optim.Adam([side.values], lr=a.lr)
            b = model_batch(model, train)
            for _ in range(a.steps):
                loss = per_sample_loss(model(b.inp), b.tgt, b.mask).mean()
                opt.zero_grad()
                loss.backward()
                side.values.grad.mul_(mask)
                opt.step()
        rec = reader.evaluate(train)
        at_write.append(rec)
        written += train
        held += [qs[t] for t in range(3) if t not in tr]
        bank = torch.cat([bank, A[v]])
        print(f"write {w + 1:2d}: keys {len(ks)} centroid-miss offsets {miss} uncoverable {sorted(set(dead))}  "
              f"at-write {rec:.2f}  loss {loss.item() if ks else float('nan'):.3f}")
    _, _, _, logits1 = addresses(model, side, bank_pairs)
    drift = (logits1 - logits0).abs()[valid].max().item()
    print(f"final after {a.writes}: retention {reader.evaluate(written):.3f} (at-write mean {sum(at_write) / len(at_write):.3f}, "
          f"fully admitted {admitted}/{a.writes}) held-out-template {reader.evaluate(held) if held else float('nan'):.3f} | "
          f"bg_in {reader.evaluate(bg_in):.3f} bg_out {reader.evaluate(bg_out):.3f} reading {reader.evaluate(reading_eval):.3f} | "
          f"max |dlogit| bank {drift:.1e} | side slots {len(side.keys)}")


if __name__ == "__main__":
    main()
