"""The RL-science runs: GRPO on the train split, pass@k of base and trained models, and the comparison.

Does RL teach new skills or only sharpen? (research/RL_SCIENCE_PLAN.md; Yue et al. 2025.) The same commands run on an
Apple-silicon Mac (MLX: --backend mlx) and on CUDA (PyTorch trainer + vLLM rollouts: --backend torch --rollouts vllm):

    # train one arm (the adapter, every step's record and the report go to --out)
    python scripts/run/run_rlscience.py train --backend mlx --model mlx-community/Qwen3-1.7B-4bit --advantage grpo \\
        --steps 60 --group-size 8 --batch-tasks 4 --lr 5e-5 --kl 0.001 --lora-rank 16 --minutes 20 --out results/rls/smoke

    # pass@k of the base and the adapter in one model load, then the comparison (resumable: samples cached on disk)
    python scripts/run/run_rlscience.py passk --backend mlx --model mlx-community/Qwen3-1.7B-4bit --both \\
        --adapter results/rls/smoke/adapter --n 32 --limit 8 --out results/rls/smoke/passk

    # a cloud rung: train, base + adapter pass@k, compare (medha.rlscience.rung.rung_argv builds this argv)
    python scripts/run/run_rlscience.py pipeline --model Qwen/Qwen3-8B --arm grpo --seed 1 --backend torch \\
        --rollouts vllm --passk-backend vllm --out results/rlscience/qwen3-8b-grpo-s1

Subcommands: train | passk | compare | pipeline. --model tiny-mlx is a random 2-layer MLX model (tests, no download).
"""

import argparse
import gc
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.rlscience import passk as pk  # noqa: E402
from medha.rlscience.rung import ARMS, DEFAULTS  # noqa: E402
from medha.rlscience.tasksets import build_split, load_split, save_split, subset  # noqa: E402
from medha.rlscience.train import TrainConfig, train  # noqa: E402

TINY = "tiny-mlx"


# ------------------------------------------------------------------ shared pieces

def environment() -> dict:
    env = {"python": sys.version.split()[0], "platform": platform.platform(), "machine": platform.machine(),
           "argv": sys.argv}
    for mod in ("mlx", "mlx_lm", "torch", "transformers", "peft", "vllm"):
        try:
            m = __import__(mod)
            env[mod] = getattr(m, "__version__", "?")
        except Exception:  # noqa: BLE001 - not installed here
            pass
    try:
        from importlib.metadata import version
        env["mlx"] = version("mlx") if "mlx" in env else env.get("mlx")
    except Exception:  # noqa: BLE001
        pass
    return env


def mlx_memory(gb: float | None) -> None:
    """Cap MLX's memory (a 16 GB Mac shared with other work): allocations past the cap fail instead of swapping."""
    if gb:
        import mlx.core as mx
        mx.set_memory_limit(int(gb * 2**30))
        mx.set_cache_limit(int(min(gb, 2.0) * 2**30))


def mlx_peak_gb() -> float | None:
    try:
        import mlx.core as mx
        return round(mx.get_peak_memory() / 2**30, 3)
    except Exception:  # noqa: BLE001
        return None


def the_split(a):
    split = load_split(a.split_file) if a.split_file else build_split(
        a.split_seed, n_train=a.n_train, n_id=a.n_eval, n_ood_pair=a.n_eval, n_ood_depth=a.n_eval)
    return subset(split, a.limit)


def add_split_args(p):
    p.add_argument("--split-seed", type=int, default=DEFAULTS["split_seed"])
    p.add_argument("--split-file", default=None, help="a split saved by an earlier run (split.json): exact same tasks")
    p.add_argument("--n-train", type=int, default=256)
    p.add_argument("--n-eval", type=int, default=64, help="tasks in each evaluation split (id, ood-pair, ood-depth)")
    p.add_argument("--limit", type=int, default=0, help="first N tasks of train and of each evaluation split (smoke)")
    p.add_argument("--primitives", action="store_true", help="the DSL primitives are callable helpers in the prompt")


def add_model_args(p):
    p.add_argument("--model", required=True, help=f"model id or folder ({TINY}: a random tiny MLX model)")
    p.add_argument("--quantize", type=int, default=None, help="MLX: quantize a 16-bit checkpoint to this many bits")
    p.add_argument("--max-batch", type=int, default=16, help="MLX: sequences decoded together")
    p.add_argument("--mlx-memory-gb", type=float, default=None, help="MLX: memory cap in GB")
    p.add_argument("--max-tokens", type=int, default=DEFAULTS["max_tokens"])
    p.add_argument("--seed", type=int, default=0)


def mlx_backend(a, adapter=None, top_p=1.0):
    from medha.core.mlx_backend import MLXBackend, tiny_model

    mlx_memory(a.mlx_memory_gb)
    if a.model == TINY:
        b = MLXBackend.from_model(*tiny_model(0), max_batch=a.max_batch, top_p=top_p, seed=a.seed)
        if adapter:
            b.load_adapter(adapter)
        return b
    return MLXBackend(a.model, adapter=adapter, quantize_bits=a.quantize, max_batch=a.max_batch, top_p=top_p, seed=a.seed)


# ------------------------------------------------------------------ train

def cmd_train(a) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = the_split(a)
    save_split(split, out / "split.json")
    t0 = time.time()
    server = None
    lora = {"r": a.lora_rank, "lora_alpha": 2 * a.lora_rank, "lora_dropout": 0.0}
    on_update = None
    if a.backend == "mlx":
        from medha.core.mlx_backend import MLXBackend, MLXGRPOTrainer

        base = mlx_backend(a)
        if a.lora_layers:
            lora["num_layers"] = a.lora_layers
        trainer = MLXGRPOTrainer(base.model, base.tok, lr=a.lr, beta=a.kl, lora=lora, micro=a.micro, max_len=a.max_len,
                                 advantage=a.advantage, checkpointing=a.grad_checkpoint)
        if a.init_adapter:
            trainer.load_adapter(a.init_adapter)
        sampler = MLXBackend.from_model(trainer.model, base.tok, max_batch=a.max_batch, top_p=1.0, seed=a.seed)
    else:
        from medha.core.backends import HFBackend
        from medha.core.rl import GRPOTrainer, lora_targets

        if a.rollouts == "vllm":            # before the trainer loads, so vLLM claims its memory share first
            from run_selfplay import start_server
            server = start_server(a.model, out)
        hf = HFBackend(a.model)
        lora.update(target_modules=lora_targets(hf.model), task_type="CAUSAL_LM")
        model = hf.model
        if a.init_adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
        trainer = GRPOTrainer(model, hf.tok, lr=a.lr, beta=a.kl, lora=lora, micro=a.micro, max_len=a.max_len,
                              advantage=a.advantage, checkpointing=not str(hf.device).startswith(("cpu", "mps")))
        if server is not None:
            from medha.core.rollout_server import ServerBackend
            sampler = ServerBackend(server, hf.tok)
            live = {"k": 0}

            def on_update(tr):              # the new adapter to the server: two folders on disk, alternating
                live["k"] += 1
                path = out / "live" / f"adapter-{live['k'] % 2}"
                tr.model.save_pretrained(str(path))
                server.load_adapter(str(path))
        else:
            sampler = HFBackend.from_model(trainer.model, hf.tok)
            sampler.prompts_per_call = 2
    cfg = TrainConfig(steps=a.steps, batch_tasks=a.batch_tasks, group=a.group_size, max_tokens=a.max_tokens,
                      temperature=a.temperature, reward=a.reward, minutes=a.minutes, save_every=a.save_every,
                      primitives=a.primitives, seed=a.seed)
    crashed = ""
    try:
        summary = train(trainer, sampler, split.train, cfg, out, on_update=on_update)
    except Exception as e:  # noqa: BLE001 - a late failure must still leave the adapter and the record
        import traceback
        traceback.print_exc()
        crashed = f"{type(e).__name__}: {e}"
        from medha.rlscience.train import save_adapter
        try:
            save_adapter(trainer, out / "adapter")
        except Exception as e2:  # noqa: BLE001
            crashed += f"; the adapter could not be saved: {e2}"
        summary = {}
    finally:
        if server is not None:
            server.close()
    report = {"command": "train", "backend": a.backend, "model": a.model, "advantage": a.advantage,
              "settings": vars(a), "split": split.spec, "heldout_pairs": split.heldout_pairs, "summary": summary,
              "crashed": crashed, "seconds": round(time.time() - t0, 1), "mlx_peak_gb": mlx_peak_gb(),
              "rollouts": "mlx (same model object)" if a.backend == "mlx" else a.rollouts,
              "environment": environment()}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"[rlscience] train: {summary.get('updates', 0)} updates, pass rate {summary.get('pass_rate_first')} -> "
          f"{summary.get('pass_rate_last')}, adapter {out / 'adapter'}", flush=True)
    if crashed:
        sys.exit(f"[rlscience] train crashed: {crashed}")
    return report


# ------------------------------------------------------------------ pass@k

def passk_tasks(a, split):
    if a.which == "train":
        return split.train
    if a.which == "all":
        return split.train + split.eval
    return split.eval


def cmd_passk(a) -> dict:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    split = the_split(a)
    save_split(split, out / "split.json")
    tasks = passk_tasks(a, split)
    cache = Path(a.cache_dir) if a.cache_dir else out / "cache"
    t0 = time.time()
    if a.both and not a.adapter and not a.served_adapter:
        sys.exit("--both needs --adapter (or --served-adapter for --backend server)")
    if a.backend in ("hf", "vllm") and a.top_p != 0.95:
        sys.exit(f"--backend {a.backend} samples with top-p 0.95 (core.backends); --top-p {a.top_p} would be recorded "
                 "but not used")
    if a.adapter:                          # an adapter is read by the stack that wrote it
        mlx_format = (Path(a.adapter) / "adapters.safetensors").exists()
        if mlx_format != (a.backend == "mlx"):
            sys.exit(f"{a.adapter} is a{'n MLX' if mlx_format else ' PEFT'} adapter: measure it with "
                     f"--backend {'mlx' if mlx_format else 'hf or vllm'}")

    def describe(adapter):
        return {"backend": a.backend, "model": a.model, "adapter": adapter, "quantize": a.quantize, "top_p": a.top_p}

    first_adapter = None if a.both else a.adapter
    if a.backend == "mlx":
        backend = mlx_backend(a, adapter=first_adapter, top_p=a.top_p)
    elif a.backend == "hf":
        from medha.core.backends import HFBackend
        backend = HFBackend(a.model, adapter=first_adapter)
        backend.prompts_per_call = a.prompts_per_call
    elif a.backend == "vllm":
        from medha.core.backends import VLLMBackend
        backend = VLLMBackend(a.model, max_model_len=a.max_model_len, lora_slots=bool(a.adapter))
        if first_adapter:
            backend.use_adapter(first_adapter)
    else:
        from medha.rlscience.remote import server_backend
        if not a.url:
            sys.exit("--backend server needs --url")
        backend = server_backend(a.url, a.model, a.tokenizer, None if a.both else a.served_adapter, top_p=a.top_p)

    def measure(label, adapter):
        run = pk.PassKRun(backend, tasks, a.n, label, cache_dir=cache, max_tokens=a.max_tokens,
                          temperature=a.temperature, per_call=a.per_call, prompts_per_call=a.prompts_per_call,
                          primitives=a.primitives, describe=describe(adapter))
        res = run.run()
        pk.write(res, out, f"passk-{label}", pk.markdown_result(res))
        print(f"[rlscience] pass@k {label}: " + ", ".join(f"k={k} {res['curve'][str(k)]:.3f}" for k in res["k_grid"]),
              flush=True)
        return res

    results = {}
    if a.both:
        results["base"] = measure(a.base_label, None)
        if a.backend == "mlx":
            backend.load_adapter(a.adapter)
        elif a.backend == "hf":
            from peft import PeftModel
            backend.model = PeftModel.from_pretrained(backend.model, a.adapter).eval()
        elif a.backend == "vllm":
            backend.use_adapter(a.adapter)
        else:
            backend.server.adapter = a.served_adapter
        results["trained"] = measure(a.label, a.adapter or a.served_adapter)
    else:
        label = a.label if (a.adapter or a.served_adapter) else a.base_label
        results[label] = measure(label, a.adapter or a.served_adapter)
    cmp = None
    if a.both:
        cmp = pk.compare(results["base"], results["trained"], seed=a.seed)
        pk.write(cmp, out, "compare", pk.markdown_comparison(cmp))
        for part, p in cmp["parts"].items():
            print(f"[rlscience] {part}: {p['verdict']['label']} (pass@1 {p['verdict']['pass1_diff']:+.3f}, "
                  f"pass@{cmp['n']} {p['verdict']['passn_diff']:+.3f}, only trained {p['solved_at_n']['only_trained']}, "
                  f"only base {p['solved_at_n']['only_base']}, crossover k {p['crossover_k']})", flush=True)
    report = {"command": "passk", "backend": a.backend, "model": a.model, "adapter": a.adapter, "settings": vars(a),
              "split": split.spec, "tasks": len(tasks), "results": {k: f"passk-{v['label']}.json" for k, v in results.items()},
              "verdicts": {p: v["verdict"] for p, v in cmp["parts"].items()} if cmp else None,
              "seconds": round(time.time() - t0, 1), "mlx_peak_gb": mlx_peak_gb(), "environment": environment()}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    return report


def cmd_compare(a) -> dict:
    base, trained = json.loads(Path(a.base).read_text()), json.loads(Path(a.trained).read_text())
    cmp = pk.compare(base, trained, seed=a.seed)
    pk.write(cmp, a.out, "compare", pk.markdown_comparison(cmp))
    for part, p in cmp["parts"].items():
        print(f"[rlscience] {part}: {p['verdict']['label']}", flush=True)
    return cmp


# ------------------------------------------------------------------ pipeline (a cloud rung, or a long Mac run)

def cmd_pipeline(a) -> dict:
    """train (unless --arm base) -> pass@k of base and adapter in one fresh process -> compare. Each stage is its own
    process, so the GPU (or the Mac's memory) is free between them; the base's samples are cached per model and split
    seed in --base-cache (default: next to --out), so every arm and seed of a model shares one base measurement."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    me = [sys.executable, str(Path(__file__).resolve())]
    common = ["--model", a.model, "--seed", str(a.seed), "--max-tokens", str(a.max_tokens), "--split-seed",
              str(a.split_seed), "--n-train", str(a.n_train), "--n-eval", str(a.n_eval), "--limit", str(a.limit),
              "--max-batch", str(a.max_batch), *(["--primitives"] if a.primitives else []),
              *(["--quantize", str(a.quantize)] if a.quantize else []),
              *(["--mlx-memory-gb", str(a.mlx_memory_gb)] if a.mlx_memory_gb else [])]
    stages, rc = [], 0
    adapter = out / "train" / "adapter"
    if a.arm != "base":
        cmd = [*me, "train", *common, "--backend", a.backend, "--advantage", ARMS[a.arm]["advantage"], "--steps",
               str(a.steps), "--group-size", str(a.group_size), "--batch-tasks", str(a.batch_tasks), "--lr", f"{a.lr:g}",
               "--kl", f"{a.kl:g}", "--lora-rank", str(a.lora_rank), "--minutes", f"{a.minutes:g}",
               "--temperature", f"{a.train_temperature:g}", "--reward", a.reward, "--out", str(out / "train"),
               *(["--rollouts", a.rollouts] if a.backend == "torch" else [])]
        rc = subprocess.run(cmd).returncode
        stages.append({"stage": "train", "returncode": rc, "argv": cmd})
    if rc == 0:
        key = a.model.replace("/", "_")
        base_cache = Path(a.base_cache) if a.base_cache else out.parent / f"passk-cache-{key}-split{a.split_seed}"
        cmd = [*me, "passk", *common, "--backend", a.passk_backend, "--n", str(a.n), "--temperature",
               f"{a.temperature:g}", "--top-p", f"{a.top_p:g}", "--cache-dir", str(base_cache), "--out",
               str(out / "passk"), "--label", f"{a.arm}-s{a.seed}"]
        if a.arm != "base":
            cmd += ["--both", "--adapter", str(adapter)]
        rc = subprocess.run(cmd).returncode
        stages.append({"stage": "passk", "returncode": rc, "argv": cmd})
    report = {"command": "pipeline", "arm": a.arm, "model": a.model, "seed": a.seed, "settings": vars(a),
              "stages": stages, "environment": environment()}
    cmp = out / "passk" / "compare.json"
    if cmp.exists():
        report["verdicts"] = {p: v["verdict"] for p, v in json.loads(cmp.read_text())["parts"].items()}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    if rc:
        sys.exit(f"[rlscience] pipeline: stage {stages[-1]['stage']} failed (exit {rc})")
    return report


# ------------------------------------------------------------------ arguments

def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    def train_args(p, prefix_temp="--temperature"):
        p.add_argument("--advantage", default="grpo", choices=["grpo", "entropic"])
        p.add_argument("--steps", type=int, default=DEFAULTS["steps"])
        p.add_argument("--group-size", type=int, default=DEFAULTS["group"], help="answers per task (the GRPO group)")
        p.add_argument("--batch-tasks", type=int, default=DEFAULTS["batch_tasks"], help="tasks per update")
        p.add_argument("--lr", type=float, default=DEFAULTS["lr"])
        p.add_argument("--kl", type=float, default=DEFAULTS["kl"], help="KL coefficient (k3, to the adapter-off base)")
        p.add_argument("--lora-rank", type=int, default=DEFAULTS["lora_rank"])
        p.add_argument("--reward", default="binary", choices=["binary", "graded"])
        p.add_argument("--minutes", type=float, default=0.0, help="wall-clock limit for training (0: none)")
        p.add_argument(prefix_temp, type=float, default=1.0, dest="train_temperature" if prefix_temp != "--temperature"
                       else "temperature", help="sampling temperature of the training rollouts")

    t = sub.add_parser("train", help="GRPO on the train split")
    add_model_args(t)
    add_split_args(t)
    train_args(t)
    t.add_argument("--backend", default="mlx", choices=["mlx", "torch"])
    t.add_argument("--rollouts", default="hf", choices=["hf", "vllm"], help="torch: in-process sampling or a vLLM server")
    t.add_argument("--lora-layers", type=int, default=0, help="MLX: adapt only the top N blocks (0: all)")
    t.add_argument("--micro", type=int, default=4, help="sequences per forward/backward pass")
    t.add_argument("--max-len", type=int, default=2048)
    t.add_argument("--grad-checkpoint", action="store_true", help="MLX: recompute activations (less memory)")
    t.add_argument("--save-every", type=int, default=25)
    t.add_argument("--init-adapter", default=None, help="continue from this adapter")
    t.add_argument("--out", required=True)

    p = sub.add_parser("passk", help="pass@k of a base model and/or an adapter on the evaluation splits")
    add_model_args(p)
    add_split_args(p)
    p.add_argument("--backend", default="mlx", choices=["mlx", "hf", "vllm", "server"])
    p.add_argument("--adapter", default=None, help="LoRA adapter folder (MLX format for mlx, PEFT for hf / vllm)")
    p.add_argument("--both", action="store_true", help="base first, then the adapter on the same loaded model; compare")
    p.add_argument("--url", default=None, help="server: an OpenAI-compatible server, e.g. http://127.0.0.1:8080")
    p.add_argument("--tokenizer", default=None, help="server: tokenizer with the chat template (default --model)")
    p.add_argument("--served-adapter", default=None, help="server: the model name the adapter is served under")
    p.add_argument("--label", default="trained")
    p.add_argument("--base-label", default="base")
    p.add_argument("--which", default="eval", choices=["eval", "train", "all"])
    p.add_argument("--n", type=int, default=DEFAULTS["n"], help="samples a task (pass@k for k = 1..n)")
    p.add_argument("--temperature", type=float, default=0.6)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--per-call", type=int, default=32, help="samples a task per generate call")
    p.add_argument("--prompts-per-call", type=int, default=8)
    p.add_argument("--max-model-len", type=int, default=4096, help="vllm")
    p.add_argument("--cache-dir", default=None, help="sample cache (default <out>/cache); resumes from it")
    p.add_argument("--out", required=True)

    c = sub.add_parser("compare", help="compare two pass@k result files")
    c.add_argument("--base", required=True)
    c.add_argument("--trained", required=True)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--out", required=True)

    q = sub.add_parser("pipeline", help="train, pass@k of base and adapter, compare (one arm and seed)")
    add_model_args(q)
    add_split_args(q)
    train_args(q, prefix_temp="--train-temperature")
    q.add_argument("--arm", required=True, choices=list(ARMS))
    q.add_argument("--backend", default="torch", choices=["mlx", "torch"])
    q.add_argument("--rollouts", default="vllm", choices=["hf", "vllm"])
    q.add_argument("--passk-backend", default="vllm", choices=["mlx", "hf", "vllm"])
    q.add_argument("--n", type=int, default=DEFAULTS["n"])
    q.add_argument("--temperature", type=float, default=0.6, help="pass@k sampling temperature")
    q.add_argument("--top-p", type=float, default=0.95)
    q.add_argument("--base-cache", default=None)
    q.add_argument("--out", required=True)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if getattr(a, "model", None) and a.model != TINY and not os.path.isdir(a.model):
        from medha.core.licenses import open_model
        try:
            open_model(a.model)          # only openly licensed bases, checked before anything loads
        except ValueError as e:
            sys.exit(str(e))
    result = {"train": cmd_train, "passk": cmd_passk, "compare": cmd_compare, "pipeline": cmd_pipeline}[a.cmd](a)
    gc.collect()
    return result


if __name__ == "__main__":
    main()
