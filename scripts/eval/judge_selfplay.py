"""Score a self-play replicate's base and its trained adapters on the frozen yardstick, in one batched pass.

    python scripts/eval/judge_selfplay.py --model Qwen/Qwen3-4B --seed 1 --external data/list_functions \\
        --adapters grpo-selfplay=results/selfplay/qwen3-4b-grpo-selfplay-s1/adapter --base-cache results/selfplay/base-s1.json \\
        --out results/selfplay/qwen3-4b-grpo-selfplay-s1/yardstick.json

The yardstick is medha.compounding.selfplay.yardstick(seed, ...), the one the trainer kept its proposals off. Every model
writes solve() alone (no library, no search) and a task counts if a sample passes its hidden tests. With --engine vllm (the
default) the base is loaded once and each adapter is switched per request (multi-LoRA), all prompts in one batch; the
base's scores are cached (--base-cache) by the yardstick's fingerprint, so a seed's arms share one base measurement.
Writes {"base": eval, "<adapter name>": eval, ...}, each eval {"heldout": {...}, "external": {...}}.
"""

import argparse
import dataclasses
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding.expert import judge, task_fingerprint  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.selfplay import yardstick  # noqa: E402
from medha.compounding.solver import Solver  # noqa: E402


def as_eval(scores: dict, kinds: list[tuple[str, int, int]], k: int) -> dict:
    """One model's task-by-task outcomes split back into the yardstick's parts."""
    out = {}
    for kind, lo, hi in kinds:
        s = scores["solved"][lo:hi]
        if s:
            out[kind] = {"pass": sum(s) / len(s), "solved": s, "k": k}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--heldout", type=int, default=10)
    ap.add_argument("--external", default=None)
    ap.add_argument("--external-limit", type=int, default=0)
    ap.add_argument("--adapters", nargs="*", default=[], help="name=path pairs")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--engine", default="vllm", choices=["vllm", "hf"])
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--base-cache", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    heldout, external = yardstick(a.seed, a.heldout, a.external, a.external_limit)
    tasks = heldout + external
    kinds = [("heldout", 0, len(heldout)), ("external", len(heldout), len(tasks))]
    fp = task_fingerprint(tasks)
    cache = Path(a.base_cache) if a.base_cache else None
    cached = json.loads(cache.read_text()) if cache and cache.exists() else None
    want_base = not (cached and cached.get("fingerprint") == fp and cached.get("k") == a.k)
    pairs = [x.split("=", 1) for x in a.adapters]
    if a.engine == "vllm":
        from medha.compounding.backends import VLLMBackend
        # prompts + answers stay under ~1,500 tokens: a 4k context leaves the KV cache room beside LoRA and CUDA graphs
        # (14 Dec canary: the default 16k context needed 2.25 GiB of cache, 1.89 GiB were left on a T4)
        eng = VLLMBackend(a.model, lora_slots=bool(pairs), max_model_len=4096)
        placement = eng.placement

        def served(path):
            def make():
                eng.use_adapter(path)
                return Solver(eng, Executor(), a.k, a.max_tokens, 0.8)
            return make
        models = ([("base", served(None))] if want_base else []) + [(n, served(p)) for n, p in pairs]
    else:
        from medha.compounding.backends import HFBackend
        hf = HFBackend(a.model)
        placement = hf.placement
        state = {"model": hf.model}

        def solver():
            b = HFBackend.from_model(state["model"], hf.tok)
            b.prompts_per_call = 2
            return Solver(b, Executor(), a.k, a.max_tokens, 0.8)

        def adapter(path):
            def make():
                from peft import PeftModel
                if hasattr(state["model"], "unload"):
                    state["model"] = state["model"].unload()
                state["model"] = PeftModel.from_pretrained(state["model"], path).eval()
                return solver()
            return make
        models = ([("base", solver)] if want_base else []) + [(n, adapter(p)) for n, p in pairs]
    scores = judge(models, tasks, a.k)
    result = {n: as_eval(s, kinds, a.k) for n, s in scores.items()}
    if want_base:
        if cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"fingerprint": fp, "k": a.k, "eval": result["base"]}))
    else:
        result["base"] = cached["eval"]
    result["_meta"] = {"fingerprint": fp, "tasks": len(tasks), "k": a.k, "engine": a.engine,
                       "placement": dataclasses.asdict(placement) if placement else None}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1, default=str))
    for n, ev in result.items():
        if n != "_meta":
            print(f"[judge-selfplay] {n}: " + ", ".join(f"{k} {v['pass']:.3f}" for k, v in ev.items()), flush=True)


if __name__ == "__main__":
    main()
