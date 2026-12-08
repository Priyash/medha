"""One generation of expert iteration: compile a CAC run's verified programs into the model's weights.

    python scripts/run_compile.py --run results/cac/kaggle-growing-all-open/cac__s0.json --model Qwen/Qwen3-4B \\
        --out results/compile/qwen3-4b-g1

Builds the corpus from the run's verified TRAINING solves (expert.traces_from_record), measures no-library pass@k
of the base on a fresh sealed stream of the run's final world, distils a LoRA student (ReachPreservingDistiller:
cross-entropy on the corpus, KL to the base), measures the student the same way, and promotes it only if it beats
the base by --margin overall and loses no depth by more than --depth-drop. A promoted student is saved as an
adapter; the next generation runs on it with `scripts/run_cac.py --adapter <out>/adapter`. Needs a GPU (HF
transformers + peft); the corpus, decision and both score sheets are written to <out>/report.json either way.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from medha.compounding.backends import HFBackend
from medha.compounding.compile import ReachPreservingDistiller
from medha.compounding.expert import corpus_rows, final_world, pass_at_k, promote, traces_from_record
from medha.compounding.sandbox import Executor
from medha.compounding.solver import Solver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="a CAC run record (cac__s<seed>.json) with its verified solves")
    ap.add_argument("--model", required=True, help="the base model the run used (Hugging Face id)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl", type=float, default=0.1)
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--tasks", type=int, default=10, help="fresh sealed tasks per depth for the gate")
    ap.add_argument("--k", type=int, default=8, help="samples per task (pass@k)")
    ap.add_argument("--depths", type=int, nargs="*", default=None, help="default: the run's sealed depths")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--depth-drop", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    record = json.loads(Path(args.run).read_text())
    cfg = record["config"]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    backend = HFBackend(args.model)
    tok, base = backend.tok, backend.model
    solver = Solver(backend, Executor(), args.k, args.max_tokens, 0.8, primitives=cfg.get("llm_primitives", False))
    traces = traces_from_record(record, solver)
    if not traces:
        sys.exit(f"{args.run} has no verified solves to compile")

    def chat(prompt: str) -> str:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    rows = corpus_rows(traces, max(t.cycle for t in traces), chat, tok.eos_token or "")
    gen = final_world(record)
    tasks = gen.batch([d for d in (args.depths or cfg["sealed_depths"]) for _ in range(args.tasks)])

    t0 = time.time()
    before = pass_at_k(solver, tasks, args.k)
    print(f"[compile] base no-library pass@{args.k}: {before}", flush=True)
    lora = {"r": args.lora_rank, "lora_alpha": 2 * args.lora_rank, "lora_dropout": 0.0,
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"], "task_type": "CAUSAL_LM"}
    distiller = ReachPreservingDistiller(base, lambda s: tok(s, add_special_tokens=False)["input_ids"], kl=args.kl,
                                         lr=args.lr, steps=args.steps, batch=args.batch, lora=lora)
    student, report = distiller.distil(rows)
    print(f"[compile] distilled: CE {report.loss_first:.3f} -> {report.loss_last:.3f}, KL {report.kl_last:.4f}", flush=True)
    student_solver = Solver(HFBackend.from_model(student, tok), Executor(), args.k, args.max_tokens, 0.8,
                            primitives=cfg.get("llm_primitives", False))
    after = pass_at_k(student_solver, tasks, args.k)
    print(f"[compile] student no-library pass@{args.k}: {after}", flush=True)
    decision = promote(before, after, args.margin, args.depth_drop)
    if decision.promote:
        student.save_pretrained(str(out / "adapter"))
    result = {"run": args.run, "model": args.model, "corpus": len(rows), "traces": len(traces),
              "distill": {"steps": report.steps, "ce_first": report.loss_first, "ce_last": report.loss_last,
                          "kl_last": report.kl_last},
              "base": before, "student": after, "promoted": decision.promote, "reasons": decision.reasons,
              "adapter": str(out / "adapter") if decision.promote else None, "seconds": round(time.time() - t0),
              "settings": vars(args)}
    (out / "report.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"[compile] {'PROMOTED' if decision.promote else 'kept the base'}: {decision.reasons or 'all checks passed'}")


if __name__ == "__main__":
    main()
