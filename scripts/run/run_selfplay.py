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
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding.backends import HFBackend  # noqa: E402
from medha.compounding.dsl import TaskGenerator  # noqa: E402
from medha.compounding.expert import lora_targets  # noqa: E402
from medha.compounding.rollout_server import RolloutServer, ServerBackend  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.selfplay import ARMS, SelfPlay, arm_config, yardstick  # noqa: E402
from medha.compounding.solver import Solver  # noqa: E402


def run_guarded(sp, server, out: Path) -> tuple[list, str]:
    """Run the loop so that nothing is lost to a late failure (14 Dec pre-mortem: an exception in a server call used to skip
    the adapter save, and SIGTERM at the job's deadline skipped the `finally`): whatever happens, the server is closed and
    the adapter is saved, and the records so far are returned with the reason the loop ended early ('' if it did not)."""
    crashed = ""
    try:
        records = sp.run()
    except Exception as e:  # noqa: BLE001 - any failure of an 8-hour run must still leave its adapter and its records
        crashed = f"{type(e).__name__}: {e}"
        traceback.print_exc()
        records = sp.records
    finally:
        if server is not None:
            server.close()
    try:
        sp.model.save_pretrained(str(out / "adapter"))
    except Exception as e:  # noqa: BLE001
        crashed = (crashed + "; " if crashed else "") + f"the adapter could not be saved: {e}"
    return records, crashed


def gpu_memory_mb() -> list[int]:
    try:
        rows = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                       text=True, timeout=10).split()
        return [int(x) for x in rows]
    except Exception:  # noqa: BLE001 - no nvidia-smi (CPU, tests): nothing to log
        return []


def start_server(model: str, out: Path):
    """A local vLLM rollout server on the weights training uses (compute.memory's placement): on the second GPU when
    there are two and training needs one, else sharing the only GPU with a capped memory share."""
    import torch

    from medha.compute.memory import placement_for
    p = placement_for(model)
    gpus = torch.cuda.device_count()
    if p is not None and p.train_gpus > 1:
        sys.exit("training needs both GPUs here, so a rollout server has no room: use --rollouts hf or one larger GPU")
    gpu, memory = ("1", 0.85) if gpus >= 2 else ("0", 0.35)
    if gpus < 2 and p is not None:
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        if memory * total < p.weights_gb + 2.0:
            sys.exit(f"one {total:.0f} GB GPU cannot hold a rollout server ({memory:.0%} of it) beside training: use "
                     "two GPUs, a larger one (A100), or --rollouts hf")
    from medha.utils.device import cuda_native_bf16
    srv = RolloutServer(model, gpu=gpu, memory=memory, max_model_len=2048,
                        quantization="bitsandbytes" if p is not None and p.quantized else None,
                        dtype="auto" if cuda_native_bf16() else "half", log=str(out / "vllm-server.log"))
    print(f"[selfplay] starting the rollout server on GPU {gpu} ({memory:.0%} of it)", flush=True)
    return srv.start()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--arm", required=True, choices=list(ARMS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rounds", type=int, default=8)
    ap.add_argument("--steps", type=int, default=4, help="updates per round")
    ap.add_argument("--g", type=int, default=8, help="answers per task (the GRPO group)")
    ap.add_argument("--proposals", type=int, default=24)
    ap.add_argument("--lr", type=float, default=None, help="default: the arm's")
    ap.add_argument("--beta", type=float, default=None, help="KL coefficient; default: the arm's")
    ap.add_argument("--rollouts", default="hf", choices=["hf", "vllm"],
                    help="hf: sample in this process (CPU, tests); vllm: a local vLLM server gets each new adapter")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--heldout", type=int, default=10, help="held-out world tasks per depth (depths 1-8)")
    ap.add_argument("--external", default=None, help="a list_functions folder (data/list_functions)")
    ap.add_argument("--external-limit", type=int, default=0, help="first N functions (0: all)")
    ap.add_argument("--eval-k", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=0, help="inloop: also score every N rounds (0: start and end)")
    ap.add_argument("--reserve-min", type=float, default=55,
                    help="minutes kept before the job's deadline (MEDHA_DEADLINE) for the judge: training stops earlier")
    ap.add_argument("--checkpoint-every", type=int, default=0,
                    help="save the adapter every N rounds (not the last) and score each with the judge: a learning curve")
    ap.add_argument("--judge", default="inloop", choices=["inloop", "vllm", "hf", "none"],
                    help="inloop: in this process; vllm / hf: after training, scripts/eval/judge_selfplay.py")
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    server = None
    if a.rollouts == "vllm":                 # before the trainer loads, so vLLM claims its memory share first
        server = start_server(a.model, out)
    backend = HFBackend(a.model)
    tok, base = backend.tok, backend.model

    def make_solver(model):
        if server is not None:
            return Solver(ServerBackend(server, tok), Executor(), a.g, a.max_tokens, a.temperature)
        b = HFBackend.from_model(model, tok)
        b.prompts_per_call = 2
        return Solver(b, Executor(), a.g, a.max_tokens, a.temperature)

    live = {"k": 0}

    def on_update(model):                    # the new adapter to the server: alternate two folders on disk
        live["k"] += 1
        path = out / "live" / f"adapter-{live['k'] % 2}"
        model.save_pretrained(str(path))
        server.load_adapter(str(path))
        if live["k"] % 10 == 0:              # a health line every 10 loads: 250 adapter loads are untested, so watch them
            row = {"update": live["k"], "seconds": round(time.time() - t0), "loads": server.loads,
                   "server_ok": server.healthy(), "gpu_mb": gpu_memory_mb()}
            with open(out / "health.jsonl", "a") as f:
                f.write(json.dumps(row) + "\n")

    world = TaskGenerator(1000 * a.seed + 3, grammar="growing", grammar_seed=a.seed)
    try:
        heldout, external = yardstick(a.seed, a.heldout, a.external, a.external_limit)
    except FileNotFoundError as e:
        sys.exit(str(e))
    if a.judge != "inloop":
        evals = ()
    else:
        evals = (0, *range(a.eval_every, a.rounds, a.eval_every), -1) if a.eval_every else (0, -1)
    cfg = arm_config(a.arm, rounds=a.rounds, steps=a.steps, g=a.g, proposals=a.proposals, eval_k=a.eval_k,
                     eval_rounds=evals, seed=a.seed, deadline=float(os.environ.get("MEDHA_DEADLINE") or 0),
                     reserve_s=a.reserve_min * 60, **({"lr": a.lr} if a.lr is not None else {}),
                     **({"beta": a.beta} if a.beta is not None else {}))
    lora = {"r": a.lora_rank, "lora_alpha": 2 * a.lora_rank, "lora_dropout": 0.0, "target_modules": lora_targets(base),
            "task_type": "CAUSAL_LM"}
    checkpoints: list[tuple[int, Path]] = []

    def on_round(model, done):               # a learning-curve point: the adapter as it is after `done` rounds
        if a.checkpoint_every and done % a.checkpoint_every == 0 and done < a.rounds:
            path = out / "ckpt" / f"round-{done}"
            model.save_pretrained(str(path))
            checkpoints.append((done, path))

    sp = SelfPlay(base, tok, make_solver, world, heldout, external, cfg, lora=lora,
                  on_update=on_update if server is not None else None, on_round=on_round, log_dir=str(out))
    def on_term(*_):                         # the job's deadline sends SIGTERM and kills us a minute later: save now
        sp.request_stop("SIGTERM")
        try:
            sp.model.save_pretrained(str(out / "adapter-sigterm"))
        except Exception:  # noqa: BLE001
            pass

    signal.signal(signal.SIGTERM, on_term)
    records, crashed = run_guarded(sp, server, out)
    terminated = sp.stop_reason == "SIGTERM"
    rounds = [dataclasses.asdict(r) for r in records]
    placement = dataclasses.asdict(backend.placement) if backend.placement else None
    loads = server.loads if server is not None else 0
    curve: list[dict] = []                   # base, each checkpoint, the final adapter, all on the same yardstick
    if a.judge in ("vllm", "hf") and not terminated:     # free the GPU, then one batched pass over base (cached) and adapter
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
               *[f"{a.arm}@r{k}={p}" for k, p in checkpoints],
               "--base-cache", str(out.parent / f"base-{key}-s{a.seed}.json"), "--out", str(yard),
               *(["--external", a.external, "--external-limit", str(a.external_limit)] if a.external else [])]
        rc = subprocess.run(cmd).returncode
        if rc == 0 and yard.exists():
            y = json.loads(yard.read_text())
            rounds = [{"round": -1, "eval": y["base"]}] + rounds
            rounds[-1]["eval"] = y[a.arm]
            done = sum(1 for x in rounds if x.get("round", -1) >= 0)
            curve = ([{"rounds": 0, "eval": y["base"]}]
                     + [{"rounds": k, "eval": y[f"{a.arm}@r{k}"]} for k, _ in checkpoints if f"{a.arm}@r{k}" in y]
                     + [{"rounds": done, "eval": y[a.arm]}])
        else:
            print(f"[selfplay] the judge failed (exit {rc}); the adapter is saved, the yardstick is not scored", flush=True)
    report = {"model": a.model, "arm": a.arm, "seed": a.seed, "config": dataclasses.asdict(cfg),
              "rounds": rounds, "curve": curve,
              "yardstick": {"heldout": len(heldout), "external": len(external),
                            "external_names": [t.uid for t in external]},
              "rollouts": {"engine": a.rollouts, "adapter_loads": loads},
              "ended": {"stopped": next((x["stopped"] for x in rounds if x.get("stopped")), ""), "crashed": crashed,
                        "terminated": terminated, "stop_reason": sp.stop_reason if "sp" in dir() else ""},
              "placement": placement, "seconds": round(time.time() - t0), "settings": vars(a)}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    first = next((r["eval"] for r in rounds if r.get("eval")), {})
    last = next((r["eval"] for r in reversed(rounds) if r.get("eval")), {})
    for k in last:
        print(f"[selfplay] {k}: pass@{last[k]['k']} {first.get(k, {}).get('pass', float('nan')):.3f} -> "
              f"{last[k]['pass']:.3f}", flush=True)


if __name__ == "__main__":
    main()
