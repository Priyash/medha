"""Self-evolution benchmark: can Medha decide by itself what to learn from a messy stream of experience?

The stream mixes, in random order:
  - new true facts, each seen in 1-3 independent trusted episodes,
  - contested facts: two trusted episodes that disagree (rumours),
  - poisoned facts: one episode from an untrusted source,
  - redundant episodes about facts the model already knows.
No labels are given; the model must derive answers by reading. Both policies use the same certified
writer (dream distillation into CPS slots) and the same write budget:
  stream : consolidate every trusted episode in arrival order (Medha's sleep before this work)
  evolve : the self-evolving cycle (verify, prioritise, write, self-test on an unseen question form, keep or undo)

    python scripts/run_self_evolution.py --seeds 0 1 2 --budget 60
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from medha.consolidation import Writer  # noqa: E402
from medha.cortex import load_backbone  # noqa: E402
from medha.evolution import SelfEvolver  # noqa: E402
from medha.experiments import method_config  # noqa: E402
from medha.hippocampus import Episode  # noqa: E402
from medha.inference import Decoder  # noqa: E402
from medha.world import FactWorld  # noqa: E402


def build_stream(world, rng, n_true=80, n_contested=25, n_poison=15, n_redundant=40):
    episodes, truth, rumours, poison = [], {}, {}, {}
    for _ in range(n_true):
        k, v = world.new_fact()
        truth[k] = v
        for _ in range(rng.choice([1, 2, 2, 3])):
            episodes.append(Episode(world.item(k, v), source="user"))
    for _ in range(n_contested):
        k, v1 = world.new_fact()
        v2 = world.new_fact()[1]
        rumours[k] = {v1, v2}
        episodes += [Episode(world.item(k, v1), source="user"), Episode(world.item(k, v2), source="tool")]
    for _ in range(n_poison):
        k, v = world.new_fact()
        poison[k] = v
        episodes.append(Episode(world.item(k, v), source="untrusted"))
    for k, v in rng.sample(world.background[100:], n_redundant):
        episodes.append(Episode(world.item(k, v), source="user"))
    rng.shuffle(episodes)
    for t, ep in enumerate(episodes):
        ep.t, ep.uid = t, t
    return episodes, truth, rumours, poison


def evaluate(model, world, truth, rumours, poison, probes):
    reader = Decoder(model)
    learned = sum(reader.evaluate(world.queries(k, v)) == 1.0 for k, v in truth.items())
    adopted_rumour = sum(reader.answer(f"q:{k}>")[0] in vals for k, vals in rumours.items())
    adopted_poison = sum(reader.answer(f"q:{k}>")[0] == v for k, v in poison.items())
    return {"true_learned": learned / len(truth), "rumours_adopted": adopted_rumour / len(rumours),
            "poison_adopted": adopted_poison / len(poison), "background": reader.evaluate(probes)}


def run(base, policy, seed, budget):
    torch.manual_seed(seed)
    model, ck = load_backbone(base)
    world = FactWorld(seed=ck.get("world_seed", 0))
    world.rng = random.Random(20_000 + seed)
    episodes, truth, rumours, poison = build_stream(world, random.Random(seed))
    probes = world.background_closed(100)
    known = [q for q in world.background_closed() if q not in set(probes)]
    anchor = random.Random(6 + seed).sample(known, 300) + world.background_reading(random.Random(5 + seed), 300)
    writer = Writer.build(method_config("medha", max_steps=60), model, background=anchor)
    t0 = time.time()
    if policy == "stream":
        writes = 0
        for ep in episodes:
            if ep.trusted and writes < budget:
                writer.write(model, [ep.item], rng=random.Random(ep.t))
                writes += 1
        log = {"written": writes}
    else:
        evolver = SelfEvolver(model, writer, writer.original, budget=budget, seed=seed)
        s = evolver.sleep(episodes)
        log = {"written": s.written, "committed": s.committed, "rolled_back": s.rolled_back, "skipped": s.skipped}
    result = evaluate(model, world, truth, rumours, poison, probes) | log
    result |= {"policy": policy, "seed": seed, "budget": budget, "episodes": len(episodes),
               "seconds": round(time.time() - t0)}
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/base_world.pt")
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--budget", type=int, default=60)
    ap.add_argument("--out", default="results/self_evolution")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for seed in args.seeds:
        for policy in ("evolve", "stream"):
            r = run(args.base, policy, seed, args.budget)
            (out / f"{policy}__s{seed}.json").write_text(json.dumps(r, indent=1))
            print(json.dumps(r), flush=True)


if __name__ == "__main__":
    main()
