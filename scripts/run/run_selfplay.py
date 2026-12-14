"""Self-play with a verifier on a real model: propose, solve, verify, update the weights, score a frozen yardstick.

    python scripts/run/run_selfplay.py --model Qwen/Qwen3-4B --arm grpo-selfplay --seed 1 --rounds 8 \\
        --external data/list_functions --out results/selfplay/qwen3-4b-grpo-selfplay-s1

Arms (medha.compounding.selfplay.ARMS), each one switch from the next, at the same updates x rollouts:
  sft-world          rejection-sampling fine-tuning on our world's frontier tasks (expert iteration, the old learner)
  grpo-world         GRPO on the same tasks (RL from the verifier's graded reward)
  grpo-library       + proposed tasks recombined from the library (a supply that cannot leave what is known)
  grpo-selfplay      + tasks the model proposes itself, kept if new and learnable (STP / Absolute Zero)
  grpo-selfplay-az   + the proposer trained on Absolute Zero's learnability reward

The yardstick is frozen before round 1 (selfplay.yardstick: fresh world tasks at depths 1-8, --heldout per depth, and
BIG-bench list_functions if --external names a folder), scored with no library and no search on the base and on the
trained adapter. --judge inloop scores it in this process before and after training (CPU, tests); --judge vllm (GPU runs)
trains, saves, frees the GPU and scores base (cached per seed, shared by the arms) and adapter in one batched multi-LoRA
pass (scripts/eval/judge_selfplay.py). The model is placed by compute.memory (16-bit or NF4). Writes <out>/report.json
(every round's record, the yardstick's task-by-task outcomes, the placement) and <out>/adapter.
"""

import argparse
import dataclasses
import gc
import json
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding.backends import HFBackend  # noqa: E402
from medha.compounding.dsl import TaskGenerator  # noqa: E402
from medha.compounding.expert import lora_targets  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.selfplay import ARMS, SelfPlay, arm_config, yardstick  # noqa: E402
from medha.compounding.solver import Solver  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4, help="updates per round")
    ap.add_argument("--g", type=int, default=8, help="answers per task (the GRPO group)")
    ap.add_argument("--proposals", type=int, default=24)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--beta", type=float, default=0.04)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--heldout", type=int, default=10, help="held-out world tasks per depth (depths 1-8)")
    ap.add_argument("--external", default=None, help="a list_functions folder (data/list_functions)")
    ap.add_argument("--external-limit", type=int, default=0, help="first N functions (0: all)")
    ap.add_argument("--eval-k", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=0, help="inloop: also score every N rounds (0: start and end)")
    ap.add_argument("--judge", default="inloop", choices=["inloop", "vllm", "hf", "none"],
                    help="inloop: in this process; vllm / hf: after training, scripts/eval/judge_selfplay.py")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    backend = HFBackend(a.model)
    tok, base = backend.tok, backend.model

    def make_solver(model):
        b = HFBackend.from_model(model, tok)
        b.prompts_per_call = 2
        return Solver(b, Executor(), a.g, a.max_tokens, a.temperature)

    world = TaskGenerator(1000 * a.seed + 3, grammar="growing", grammar_seed=a.seed)
    try:
        heldout, external = yardstick(a.seed, a.heldout, a.external, a.external_limit)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if a.judge != "inloop":
        evals = ()
    else:
        evals = (0, *range(a.eval_every, a.rounds, a.eval_every), -1) if a.eval_every else (0, -1)
    cfg = arm_config(a.arm, rounds=a.rounds, steps=a.steps, g=a.g, proposals=a.proposals, lr=a.lr, beta=a.beta,
                     eval_k=a.eval_k, eval_rounds=evals, seed=a.seed)
    lora = {"r": a.lora_rank, "lora_alpha": 2 * a.lora_rank, "lora_dropout": 0.0, "target_modules": lora_targets(base),
            "task_type": "CAUSAL_LM"}
    sp = SelfPlay(base, tok, make_solver, world, heldout, external, cfg, lora=lora)
    records = sp.run()
    sp.model.save_pretrained(str(out / "adapter"))
    rounds = [dataclasses.asdict(r) for r in records]
    placement = dataclasses.asdict(backend.placement) if backend.placement else None
    if a.judge in ("vllm", "hf"):            # free the GPU, then one batched pass over base (cached) and this adapter
        del sp, base, backend
        gc.collect()
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001 - no CUDA: nothing to free
            pass
        yard = out / "yardstick.json"
        key = a.model.replace("/", "_")
        cmd = [sys.executable, str(Path(__file__).resolve().parents[1] / "eval" / "judge_selfplay.py"), "--model",
               a.model, "--seed", str(a.seed), "--heldout", str(a.heldout), "--k", str(a.eval_k), "--engine", a.judge,
               "--max-tokens", str(a.max_tokens), "--adapters", f"{a.arm}={out / 'adapter'}",
               "--base-cache", str(out.parent / f"base-{key}-s{a.seed}.json"), "--out", str(yard),
               *(["--external", a.external, "--external-limit", str(a.external_limit)] if a.external else [])]
        rc = subprocess.run(cmd).returncode
        if rc == 0 and yard.exists():
            y = json.loads(yard.read_text())
            rounds = [{"round": -1, "eval": y["base"]}] + rounds
            rounds[-1]["eval"] = y[a.arm]
        else:
            print(f"[selfplay] the judge failed (exit {rc}); the adapter is saved, the yardstick is not scored", flush=True)
    report = {"model": a.model, "arm": a.arm, "seed": a.seed, "config": dataclasses.asdict(cfg),
              "rounds": rounds,
              "yardstick": {"heldout": len(heldout), "external": len(external),
                            "external_names": [t.uid for t in external]},
              "placement": placement, "seconds": round(time.time() - t0), "settings": vars(a)}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    first = next((r["eval"] for r in rounds if r.get("eval")), {})
    last = next((r["eval"] for r in reversed(rounds) if r.get("eval")), {})
    for k in last:
        print(f"[selfplay] {k}: pass@{last[k]['k']} {first.get(k, {}).get('pass', float('nan')):.3f} -> "
              f"{last[k]['pass']:.3f}", flush=True)


if __name__ == "__main__":
    main()
