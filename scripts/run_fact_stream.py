"""Run the continual fact-writing experiment for several methods and seeds, in parallel.

    python scripts/run_fact_stream.py --base results/base_world.pt --seeds 0 1 2 --writes 40
"""

import argparse
import json
import multiprocessing
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _job(args):
    base, method, seed, writes, overrides, out_dir, device, unseen = args
    import torch

    if device == "cpu":
        torch.set_num_threads(1)
    from medha.experiments import FactStreamExperiment

    res = FactStreamExperiment(base, n_writes=writes, device=device, unseen_template=unseen).run(method, seed, **overrides)
    (Path(out_dir) / f"{method}__s{seed}.json").write_text(json.dumps(res.to_dict(), indent=1))
    f = res.final
    return (f"{method:20s} seed {seed}  retention {f['retention']:.3f}  first10 {f['first10']:.3f}  "
            f"plasticity {res.plasticity:.3f}  background {f['background']:.3f}  reading {f['reading']:.3f}  "
            f"{f['seconds']:.0f}s" + (f"  paraphrase {f['paraphrase']:.3f}" if "paraphrase" in f else ""))


def main():
    from medha.experiments import METHODS

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="results/base_world.pt")
    ap.add_argument("--methods", nargs="*", default=list(METHODS))
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--writes", type=int, default=40)
    ap.add_argument("--workers", type=int, default=None, help="parallel runs (default: CPU cores on CPU, 1 on a GPU)")
    ap.add_argument("--device", default=None, help="cpu, cuda or mps (default: best available)")
    ap.add_argument("--out", default="results/fact_stream")
    ap.add_argument("--unseen-template", type=int, default=None, help="write without this question form, test on it")
    ap.add_argument("--override", default="{}", help='JSON WriteConfig overrides, e.g. {"steps": 30}')
    args = ap.parse_args()
    import os

    from medha.utils import pick_device

    device = pick_device(args.device)
    workers = args.workers or (max(1, (os.cpu_count() or 2)) if device == "cpu" else 1)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    jobs = [(args.base, m, s, args.writes, json.loads(args.override), args.out, device, args.unseen_template) for s in args.seeds for m in args.methods]
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as ex:  # spawn: safe with CUDA/MPS
        for line in ex.map(_job, jobs):
            print(line, flush=True)


if __name__ == "__main__":
    main()
