"""One generation of expert iteration: compile verified programs into the model's weights.

    python scripts/run/run_compile.py --run results/cac/kaggle-growing-all-open/cac__s0.json --model Qwen/Qwen3-4B \\
        --out results/compile/qwen3-4b-g1

    # the pilot (rung compile-pilot): the corpus from a CPU replay of the open-ended loop with no LLM, then the
    # same-size control corpus of random programs, judged on the same tasks with the base measured once
    python scripts/run/run_compile.py --replay-cycles 20 --seed 0 --model Qwen/Qwen3-4B --corpus experience \\
        --out results/compile/qwen3-4b-experience
    python scripts/run/run_compile.py --run results/compile/qwen3-4b-experience/replay/cac__s0.json --corpus dreams \\
        --base-report results/compile/qwen3-4b-experience/report.json --model Qwen/Qwen3-4B \\
        --out results/compile/qwen3-4b-dreams

Builds the corpus from the run's verified TRAINING solves (expert.traces_from_record), or with --corpus dreams one
program of the same length from the DSL's prior per solve (expert.dream_traces, the control), measures no-library
pass@k of the base on a fresh sealed stream of the run's final world, distils a LoRA student
(ReachPreservingDistiller: cross-entropy on the corpus, KL to the base), measures the student the same way, and
promotes it only if it beats the base by --margin overall and loses no depth by more than --depth-drop. A promoted
student is saved as an adapter; the next generation runs on it with `scripts/run/run_cac.py --adapter <out>/adapter`.
Without --run, a CPU replay of the open-ended loop with no LLM (expert.replay_record) supplies the run: what the
symbolic search and library verified and the model never wrote. Needs a GPU (HF transformers + peft); the corpus,
decision and both score sheets are written to <out>/report.json either way.
"""

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compounding.backends import HFBackend
from medha.compounding.compile import ReachPreservingDistiller
from medha.compounding.expert import (corpus_lengths, lora_targets, corpus_rows, covered, dream_traces, final_world,
                                      merge_records, pass_at_k, promote, replay_record, split_by, task_fingerprint,
                                      traces_from_record)
from medha.compounding.sandbox import Executor
from medha.compounding.solver import Solver


def distil_only(args, out, record, base, tok, traces, rows, t0, replay_seconds):
    """A generation's student: distilled, saved and handed on (next_adapter.txt) without judging it here."""
    t2 = time.time()
    student, report = ReachPreservingDistiller(base, lambda s: tok(s, add_special_tokens=False)["input_ids"],
                                               **distiller_kwargs(args, base)).distil(rows)
    print(f"[compile] distilled: CE {report.loss_first:.3f} -> {report.loss_last:.3f}, KL {report.kl_last:.4f}, "
          f"{report.skipped} non-finite steps skipped", flush=True)
    student.save_pretrained(str(out / "adapter"))
    (out / "next_adapter.txt").write_text(str(out / "adapter"))
    result = {"run": args.run, "model": args.model, "corpus_kind": args.corpus, "corpus": len(rows),
              "traces": len(traces), "corpus_lengths": corpus_lengths(record), "evaluated": False,
              "distill": {"steps": report.steps, "ce_first": report.loss_first, "ce_last": report.loss_last,
                          "kl_last": report.kl_last, "kl_on": args.kl_on, "skipped": report.skipped},
              "adapter": str(out / "adapter"), "seconds": round(time.time() - t0),
              "timing": {"replay": replay_seconds, "distil": round(time.time() - t2)}, "settings": vars(args),
              "placement": placement_of(base)}
    (out / "report.json").write_text(json.dumps(result, indent=1, default=str))


def placement_of(model) -> dict | None:
    """The precision and placement the student was trained in (compute.memory), for the report."""
    p = getattr(model, "_medha_placement", None)
    return dataclasses.asdict(p) if p is not None else None


def distiller_kwargs(args, model=None) -> dict:
    lora = {"r": args.lora_rank, "lora_alpha": 2 * args.lora_rank, "lora_dropout": 0.0,
            "target_modules": lora_targets(model), "task_type": "CAUSAL_LM"}
    return {"kl": args.kl, "lr": args.lr, "steps": args.steps, "batch": args.batch, "lora": lora,
            "kl_on": args.kl_on, "checkpointing": not args.no_checkpointing, "clip": args.clip or None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", nargs="+", default=None,
                    help="CAC run records (cac__s<seed>.json) whose verified solves form the corpus (several: every "
                         "generation so far, judged on the last run's world); default: replay the open-ended loop "
                         "with no LLM on the CPU")
    ap.add_argument("--replay-cycles", type=int, default=20, help="cycles of the no-LLM replay (without --run)")
    ap.add_argument("--seed", type=int, default=0, help="seed of the no-LLM replay (without --run)")
    ap.add_argument("--replay-arm", default="reference",
                    help="the no-LLM replay with one of the four leads switched (medha/compounding/leads.py): the "
                         "model-level test of what each lead's experience teaches")
    ap.add_argument("--corpus", default="experience", choices=["experience", "dreams"],
                    help="experience: the run's verified solves; dreams: the same number of random programs of "
                         "the same lengths from the DSL's prior (the control)")
    ap.add_argument("--base-report", default=None,
                    help="reuse the base's scores from this report.json if it was measured on the same tasks")
    ap.add_argument("--model", required=True, help="the base model (Hugging Face id)")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--kl", type=float, default=0.1)
    ap.add_argument("--kl-on", default="target", choices=["target", "all"],
                    help="where the KL anchor applies: the answer tokens (default) or every token")
    ap.add_argument("--no-checkpointing", action="store_true", help="keep activations (needs far more memory)")
    ap.add_argument("--clip", type=float, default=1.0, help="gradient-norm clipping (0: off)")
    ap.add_argument("--lora-rank", type=int, default=16)
    ap.add_argument("--tasks", type=int, default=10, help="fresh sealed tasks per depth for the gate")
    ap.add_argument("--k", type=int, default=8, help="samples per task (pass@k)")
    ap.add_argument("--depths", type=int, nargs="*", default=None, help="default: the run's sealed depths")
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--depth-drop", type=float, default=0.1)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--prompts-per-call", type=int, default=2, help="prompts sharing one generate call")
    ap.add_argument("--no-eval", action="store_true",
                    help="distil and save the student without judging it (a generation of scripts/run/run_selfteach.py: "
                         "every student is judged once, at the end, on the same tasks); it is always handed on")
    ap.add_argument("--previous-adapter", default=None,
                    help="the adapter this generation's run used: handed on (next_adapter.txt) if this student "
                         "is not promoted")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if args.run:
        record = merge_records([json.loads(Path(r).read_text()) for r in args.run])
    else:
        print(f"[compile] replaying the open-ended loop with no LLM: {args.replay_cycles} cycles, seed {args.seed}, "
              f"arm {args.replay_arm}", flush=True)
        record = replay_record(out / "replay", cycles=args.replay_cycles, seed=args.seed, arm=args.replay_arm)
        args.run = [str(out / "replay" / f"cac__s{args.seed}.json")]
    replay_seconds = round(time.time() - t0)
    cfg = record["config"]
    backend = HFBackend(args.model)
    backend.prompts_per_call = args.prompts_per_call
    tok, base = backend.tok, backend.model
    base._medha_placement = backend.placement
    solver = Solver(backend, Executor(), args.k, args.max_tokens, 0.8, primitives=cfg.get("llm_primitives", False))
    traces = traces_from_record(record, solver) if args.corpus == "experience" else dream_traces(record, solver)
    if not traces:
        sys.exit(f"{args.run} has no verified solves to compile")
    print(f"[compile] corpus {args.corpus}: {len(traces)} programs, lengths {corpus_lengths(record)}", flush=True)

    def chat(prompt: str) -> str:
        return tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)

    rows = corpus_rows(traces, max(t.cycle for t in traces), chat, tok.eos_token or "")
    if args.no_eval:
        distil_only(args, out, record, base, tok, traces, rows, t0, replay_seconds)
        return
    gen = final_world(record)
    tasks = gen.batch([d for d in (args.depths or cfg["sealed_depths"]) for _ in range(args.tasks)])
    fingerprint = task_fingerprint(tasks)
    seen = covered(tasks, record)     # tasks some verified program of the run already computes
    print(f"[compile] {len(tasks)} sealed tasks, {sum(seen)} computed by a program in the experience corpus", flush=True)

    t1 = time.time()
    before, reused = None, False
    if args.base_report and Path(args.base_report).exists():
        prev = json.loads(Path(args.base_report).read_text())
        if prev.get("tasks_fingerprint") == fingerprint and prev.get("settings", {}).get("k") == args.k:
            before, reused = prev["base"], True
            before["by_depth"] = {int(d): v for d, v in before["by_depth"].items()}
            print(f"[compile] base scores reused from {args.base_report} (same {len(tasks)} tasks)", flush=True)
        else:
            print(f"[compile] {args.base_report} was measured on other tasks: measuring the base again", flush=True)
    if before is None:
        before = pass_at_k(solver, tasks, args.k)
        print(f"[compile] base no-library pass@{args.k}: {before}", flush=True)
    base_seconds = round(time.time() - t1)
    t2 = time.time()
    distiller = ReachPreservingDistiller(base, lambda s: tok(s, add_special_tokens=False)["input_ids"],
                                         **distiller_kwargs(args, base))
    student, report = distiller.distil(rows)
    distil_seconds = round(time.time() - t2)
    print(f"[compile] distilled: CE {report.loss_first:.3f} -> {report.loss_last:.3f}, KL {report.kl_last:.4f}, "
          f"{report.skipped} non-finite steps skipped", flush=True)
    student_backend = HFBackend.from_model(student, tok)
    student_backend.prompts_per_call = args.prompts_per_call
    student_solver = Solver(student_backend, Executor(), args.k, args.max_tokens, 0.8,
                            primitives=cfg.get("llm_primitives", False))
    t3 = time.time()
    after = pass_at_k(student_solver, tasks, args.k)
    student_seconds = round(time.time() - t3)
    print(f"[compile] student no-library pass@{args.k}: {after}", flush=True)
    decision = promote(before, after, args.margin, args.depth_drop)
    if decision.promote:
        student.save_pretrained(str(out / "adapter"))
    # the adapter the next generation should run on: this student if promoted, else the one this generation
    # started from (--previous-adapter), else none (the base)
    nxt = str(out / "adapter") if decision.promote else (args.previous_adapter or "")
    (out / "next_adapter.txt").write_text(nxt)
    result = {"run": args.run, "model": args.model, "corpus_kind": args.corpus, "corpus": len(rows),
              "traces": len(traces), "corpus_lengths": corpus_lengths(record), "tasks": len(tasks),
              "tasks_fingerprint": fingerprint, "base_reused": reused, "covered": seen,
              "split": {"base": split_by(before, seen) if "solved" in before else None,
                        "student": split_by(after, seen)},
              "distill": {"steps": report.steps, "ce_first": report.loss_first, "ce_last": report.loss_last,
                          "kl_last": report.kl_last, "kl_on": args.kl_on, "skipped": report.skipped},
              "base": before, "student": after, "promoted": decision.promote, "reasons": decision.reasons,
              "adapter": str(out / "adapter") if decision.promote else None, "seconds": round(time.time() - t0),
              "timing": {"replay": replay_seconds, "base_eval": base_seconds, "distil": distil_seconds,
                         "student_eval": student_seconds},
              "settings": vars(args), "placement": placement_of(base)}
    (out / "report.json").write_text(json.dumps(result, indent=1, default=str))
    print(f"[compile] {'PROMOTED' if decision.promote else 'kept the base'}: {decision.reasons or 'all checks passed'}")


if __name__ == "__main__":
    main()
