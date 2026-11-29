"""Pretrain the lab cortex from scratch on the synthetic fact world.

The model learns what the experiments need:
  1. closed-book recall of 300 background facts (its "world knowledge"), and
  2. reading a fact from its context (its "hippocampal" recall), the teacher for dream distillation.

    python scripts/pretrain_world.py --steps 4000 --out results/base_world.pt
"""

import argparse
import random
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.config import PRESETS, CortexConfig  # noqa: E402
from medha.cortex import Cortex  # noqa: E402
from medha.inference import Decoder  # noqa: E402
from medha.training import Pretrainer  # noqa: E402
from medha.utils import pick_device  # noqa: E402
from medha.world import FactWorld, SkillWorld  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--ctx-frac", type=float, default=0.5)
    ap.add_argument("--preset", default="tiny")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/base_world.pt")
    ap.add_argument("--device", default=None)
    ap.add_argument("--world", default="facts", choices=["facts", "skills"])
    args = ap.parse_args()

    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    world = FactWorld(seed=args.seed) if args.world == "facts" else SkillWorld(seed=args.seed)
    model = Cortex(CortexConfig(**PRESETS[args.preset])).to(device)
    print(f"cortex: {model.num_params():,} parameters on {device}", flush=True)
    t0 = time.time()
    Pretrainer(model, lambda r, n: world.pretrain_pairs(r, n, args.ctx_frac), args.batch, args.lr,
               seed=args.seed).run(args.steps, log_every=500)
    reader = Decoder(model)
    if args.world == "facts":
        closed = reader.evaluate(world.background_closed())
    else:  # skills: unseen inputs to the background skills
        closed = reader.evaluate(world.background_closed(random.Random(321), 20))
    reading = reader.evaluate(world.background_reading(random.Random(123), 600))
    usage = model.memory.usage()
    print(f"done in {time.time() - t0:.0f}s  closed-book {closed:.3f}  reading {reading:.3f}  slots {usage}", flush=True)
    model.save(args.out, world=args.world, world_seed=args.seed, closed_book=closed, reading=reading, slot_usage=usage)


if __name__ == "__main__":
    main()
