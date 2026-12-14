"""Test-time training against plain sampling at matched compute, task by task (research/UNBOUNDED.md section 21, H5).

    python scripts/eval/judge_ttt.py --model Qwen/Qwen3-4B --external data/list_functions --limit 120 \\
        --out results/ttt/qwen3-4b

For every task: (a) test-time training (medha.compounding.ttt): GRPO on its leave-one-out variants (its shown examples
only), then k samples; (b) the same base with plain sampling and as many samples as (a) spent in total (variant samples
+ k). A task counts for a side if a sample passes its hidden tests. Exact two-sided sign test on the tasks exactly one
side solves; TTT is better only if it wins at matched compute (pre-registered: p < 0.05 and wins > losses). Writes
<out>/ttt.json with every task's outcome and the samples each side spent.
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding.backends import HFBackend  # noqa: E402
from medha.compounding.benchmarks import list_function_tasks, load_list_functions  # noqa: E402
from medha.compounding.dsl import TaskGenerator  # noqa: E402
from medha.compounding.expert import lora_targets  # noqa: E402
from medha.compounding.library import Library  # noqa: E402
from medha.compounding.sandbox import Executor  # noqa: E402
from medha.compounding.solver import Solver  # noqa: E402
from medha.compounding.ttt import test_time_solve  # noqa: E402
from medha.stats import sign_test  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--external", default=None, help="a list_functions folder; without it, fresh world tasks")
    ap.add_argument("--limit", type=int, default=60, help="tasks judged")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k", type=int, default=4, help="final samples after adaptation")
    ap.add_argument("--g", type=int, default=4, help="answers per leave-one-out variant per step")
    ap.add_argument("--steps", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.external:
        tasks = list_function_tasks(load_list_functions(a.external))[:a.limit]
    else:
        tasks = TaskGenerator(1000 * a.seed + 5, grammar="growing", grammar_seed=a.seed).batch(
            [d for d in range(1, 9) for _ in range(max(1, a.limit // 8))])
    backend = HFBackend(a.model)
    tok, base = backend.tok, backend.model
    lora = {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "target_modules": lora_targets(base),
            "task_type": "CAUSAL_LM"}

    def make(model, samples=a.k):
        b = HFBackend.from_model(model, tok)
        b.prompts_per_call = 2
        return Solver(b, Executor(), samples, a.max_tokens, 1.0)

    rows = []
    for i, t in enumerate(tasks):
        r = test_time_solve(base, tok, make, t, k=a.k, g=a.g, steps=a.steps, lr=a.lr, lora=lora)
        matched = r.variant_samples + r.final_samples
        plain = make(base, matched).attempt(t, Library(), samples=matched)
        rows.append({"task": t.uid, "ttt": int(r.solved), "plain": int(plain.solved), "samples": matched,
                     "variant_reward": r.variant_reward})
        print(f"[ttt] {i + 1}/{len(tasks)} {t.uid}: ttt {int(r.solved)} plain@{matched} {int(plain.solved)}", flush=True)
    test = sign_test([x["ttt"] for x in rows], [x["plain"] for x in rows])
    result = {"model": a.model, "tasks": len(rows), "rows": rows, "sign_test": test,
              "ttt_pass": sum(x["ttt"] for x in rows) / max(1, len(rows)),
              "plain_pass": sum(x["plain"] for x in rows) / max(1, len(rows)),
              "better": test["p"] < 0.05 and test["wins"] > test["losses"],
              "placement": dataclasses.asdict(backend.placement) if backend.placement else None,
              "seconds": round(time.time() - t0), "settings": vars(a)}
    (out / "ttt.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"[ttt] TTT {result['ttt_pass']:.3f} vs plain at matched samples {result['plain_pass']:.3f}; "
          f"{test['wins']}/{test['losses']} p={test['p']:.4f}")


if __name__ == "__main__":
    main()
