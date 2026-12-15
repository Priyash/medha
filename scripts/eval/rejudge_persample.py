"""Re-judge saved adapters with a per-sample statistic, and compare arms with a paired permutation test over functions.

The registered judge records, for each task, whether any of 4 samples passed (pass@4): one bit per task, so two runs of
the same model differ on a task by chance alone, and the sign test on those bits needs several points of real gain to see
anything (research/UNBOUNDED.md; scripts/eval/judge_selfplay.py). Here every task gets k = 16 samples and the number that
pass is kept, so each task contributes a rate in [0, 1] and an unbiased pass@j, not a bit. The comparison is a paired
permutation test over TASKS (the unit that repeats across seeds), so seeds are averaged per function first and are never
counted as extra independent tasks.

    python scripts/eval/rejudge_persample.py judge --model Qwen/Qwen3-4B --seed 1 --external data/list_functions \\
        --adapters grpo-anchored=<adapter folder> grpo-world-v2=<adapter folder> --k 16 --out results/rejudge/s1.json
    python scripts/eval/rejudge_persample.py compare results/rejudge/s1.json results/rejudge/s2.json \\
        --contrasts grpo-anchored:grpo-world-v2 grpo-anchored:base --out results/rejudge/verdict

judge (GPU): base and every adapter on the frozen yardstick (selfplay.yardstick: fresh world tasks at depths 1-8 and
list_functions), same sampling as the registered judge (temperature 0.8, 384 tokens, no library, no search), k samples per
task, every sample verified in the sandbox (no stopping at the first pass). Writes the per-task pass counts.
compare (CPU): per arm the parse rate (samples with an extractable solve()) and the pass rate among the parsed ones; with
--split dev|test|all the list_functions subset (dev = odd-numbered functions, test = even-numbered). Then per contrast and
per part (external / heldout), for the per-sample pass rate and the unbiased pass@j (j = 4,
the registered metric, now with the variance of 16 samples): the mean paired difference with a bootstrap interval over
tasks, wins / losses / ties by task, the number of tasks on which the arms differ (the discordance and win share that
medha.stats.sign_test_power needs, so the realised power can be read off the run), and the sign-flip permutation p-value;
Holm across the contrasts of one part and metric.
The decision rule belongs to the registration; this script only computes and reports.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from math import comb
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.stats import bootstrap_ci, holm, sign_flip_p  # noqa: E402

DEFAULT_CONTRASTS = ("grpo-anchored:grpo-world-v2", "grpo-anchored:base")


# ------------------------------------------------------------------ statistics (CPU)
def pass_at(c: int, n: int, j: int) -> float:
    """Unbiased pass@j from c passes in n samples (Chen et al. 2021): the chance that j of the n samples, drawn without
    replacement, hold at least one pass."""
    if not 0 <= c <= n or j < 1 or j > n:
        raise ValueError(f"need 0 <= c <= n and 1 <= j <= n, got c={c} n={n} j={j}")
    return 1.0 if n - c < j else 1.0 - comb(n - c, j) / comb(n, j)


SPLITS = ("dev", "test", "all")


def in_split(uid: str, split: str) -> bool:
    """DEV = odd-numbered functions (c001, c003, ...), TEST = even-numbered (c002, c004, ...), registered in
    research/UNBOUNDED.md 21d. Only list_functions carry a number: a world task (any other id) is in every split."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    m = re.fullmatch(r"c(\d+)", uid)
    if split == "all" or m is None:
        return True
    return (int(m.group(1)) % 2 == 1) == (split == "dev")


def unit_rates(files: list[dict], run: str, part: str, pass_j: int,
               split: str = "all") -> dict[str, tuple[float, float]]:
    """task id -> (per-sample pass rate, unbiased pass@j), averaged over the files that scored that task with `run`.
    list_functions repeat in every seed's file, so they are averaged; a seed's world tasks are its own."""
    acc: dict[str, list[tuple[float, float]]] = {}
    for f in files:
        r = f.get("runs", {}).get(run, {}).get(part)
        if not r:
            continue
        n = int(f["k"])
        if len(set(r["names"])) != len(r["names"]):
            raise ValueError(f"duplicate task ids in {part} of a rejudge file")
        for uid, c in zip(r["names"], r["counts"]):
            if in_split(uid, split):
                acc.setdefault(uid, []).append((c / n, pass_at(int(c), n, min(pass_j, n))))
    return {u: (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v)) for u, v in acc.items()}


def paired(d: list[float]) -> dict:
    """Mean paired difference with a bootstrap interval, wins / losses / ties by task, and the sign-flip permutation p."""
    if len(d) < 2:
        return {"n": len(d), "mean": None, "ci": None, "wins": 0, "losses": 0, "ties": len(d), "discordant": 0,
                "discordance": 0.0, "win_share": None, "p": 1.0}
    lo, hi = bootstrap_ci(d)
    wins, losses = sum(x > 1e-12 for x in d), sum(x < -1e-12 for x in d)
    # discordance: the share of tasks on which the two arms differ in rate, and win_share: the share of those that favour
    # arm a. They are the two inputs of medha.stats.sign_test_power, so the power the first real run actually had can be read
    # off its own numbers.
    return {"n": len(d), "mean": sum(d) / len(d), "ci": [lo, hi], "wins": wins, "losses": losses,
            "ties": len(d) - wins - losses, "discordant": wins + losses, "discordance": (wins + losses) / len(d),
            "win_share": wins / (wins + losses) if wins + losses else None, "p": sign_flip_p(d)}


def arm_stats(files: list[dict], parts, split: str = "all") -> dict:
    """Per part and run: tasks, per-sample pass rate, PARSE RATE (share of samples with an extractable solve()) and the pass
    rate among the parsed ones. Sums over the files (seeds), so each seed weighs the same. A file written before the parse
    counts existed makes the parse figures None for that run rather than wrong."""
    out: dict = {}
    for part in parts:
        acc: dict = {}
        for f in files:
            n = int(f["k"])
            for run, by_part in f.get("runs", {}).items():
                r = by_part.get(part)
                if not r:
                    continue
                keep = [i for i, u in enumerate(r["names"]) if in_split(u, split)]
                a = acc.setdefault(run, {"tasks": 0, "samples": 0, "passed": 0, "parsed": 0, "has_parsed": True})
                a["tasks"] += len(keep)
                a["samples"] += n * len(keep)
                a["passed"] += sum(r["counts"][i] for i in keep)
                if "parsed" in r:
                    a["parsed"] += sum(r["parsed"][i] for i in keep)
                else:
                    a["has_parsed"] = False
        rows = {}
        for run, a in acc.items():
            if not a["samples"]:
                continue
            ok = a["has_parsed"]
            rows[run] = {"tasks": a["tasks"], "pass_rate": a["passed"] / a["samples"],
                         "parse_rate": a["parsed"] / a["samples"] if ok else None,
                         "pass_given_parsed": (a["passed"] / a["parsed"] if a["parsed"] else None) if ok else None}
        if rows:
            out[part] = rows
    return out


def compare(files: list[dict], contrasts: list[str], parts=("external", "heldout"), pass_j: int = 4,
            split: str = "all") -> dict:
    ks = {int(f["k"]) for f in files}
    if len(ks) != 1:
        raise ValueError(f"the files were judged with different k: {sorted(ks)}")
    out: dict = {"k": ks.pop(), "files": len(files), "pass_j": pass_j, "split": split, "parts": {},
                 "arms": arm_stats(files, parts, split)}
    for part in parts:
        res: dict = {}
        for ci, metric in ((0, "pass_rate"), (1, f"pass@{pass_j}")):
            tests = {}
            for con in contrasts:
                a, b = con.split(":")
                ra, rb = unit_rates(files, a, part, pass_j, split), unit_rates(files, b, part, pass_j, split)
                units = sorted(set(ra) & set(rb))
                if not units:
                    continue
                t = paired([ra[u][ci] - rb[u][ci] for u in units])
                t["mean_a"] = sum(ra[u][ci] for u in units) / len(units)
                t["mean_b"] = sum(rb[u][ci] for u in units) / len(units)
                tests[con] = t
            if tests:
                adj = holm({c: t["p"] for c, t in tests.items()})
                for c, t in tests.items():
                    t["p_holm"] = adj[c]
                res[metric] = tests
        if res:
            out["parts"][part] = res
    return out


def report_lines(v: dict) -> list[str]:
    lines = [f"# Per-sample re-judge: {v['files']} file(s), k = {v['k']} samples per task, split {v.get('split', 'all')}",
             "(the split applies to list_functions only: dev = odd-numbered, test = even-numbered; world tasks are in every "
             "split)", ""]
    for part, rows in v.get("arms", {}).items():
        lines += [f"## {part}: per arm", "", "| arm | tasks | per-sample pass rate | parse rate | pass rate among parsed |",
                  "| --- | --- | --- | --- | --- |"]
        for run, t in rows.items():
            pr = "n/a" if t["parse_rate"] is None else f"{t['parse_rate']:.3f}"
            pg = "n/a" if t["pass_given_parsed"] is None else f"{t['pass_given_parsed']:.3f}"
            lines.append(f"| {run} | {t['tasks']} | {t['pass_rate']:.3f} | {pr} | {pg} |")
        lines.append("")
    for part, metrics in v["parts"].items():
        for metric, tests in metrics.items():
            lines += [f"## {part}, {metric}", "", "| contrast (a:b) | tasks | mean a | mean b | mean difference [95% CI] | "
                      "wins / losses / ties | tasks that differ (discordance) | win share | p | p (Holm) |",
                      "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
            for con, t in tests.items():
                ci = t["ci"]
                ws = "-" if t["win_share"] is None else f"{t['win_share']:.2f}"
                lines.append(f"| {con} | {t['n']} | {t['mean_a']:.4f} | {t['mean_b']:.4f} | {t['mean']:+.4f} "
                             f"[{ci[0]:+.4f}, {ci[1]:+.4f}] | {t['wins']} / {t['losses']} / {t['ties']} | "
                             f"{t['discordant']} ({t['discordance']:.1%}) | {ws} | {t['p']:.4f} | {t['p_holm']:.4f} |"
                             if ci else f"| {con} | {t['n']} | - | - | - | - | - | - | - | - |")
            lines.append("")
    return lines


# ------------------------------------------------------------------ sampling (GPU)
def sample_stats(solver, tasks, k: int, workers: int = 4) -> tuple[list[int], list[int]]:
    """For each task: how many of k samples pass every example and hidden test, and how many had an extractable solve()
    (medha.compounding.library.solution_source). All k are verified: the solver's own attempt stops at the first pass, which
    would make every count 0 or 1. The parse rate separates "did not write a function" from "wrote a wrong one"."""
    from medha.compounding.library import Library, solution_source

    empty = Library()
    src, names = solver.library_source(empty)
    prompts = [solver.prompt(t, empty) for t in tasks]
    batches = solver.backend.generate_batch(prompts, k, solver.max_tokens, solver.temperature)
    jobs = [(i, c.text) for i, comps in enumerate(batches) for c in comps]
    cases = [list(t.examples) + list(t.tests) for t in tasks]

    def check(job) -> tuple[bool, bool]:
        i, text = job
        program = solution_source(text)
        return program is not None, program is not None and solver.executor.verify(program, cases[i], src, names).ok

    with ThreadPoolExecutor(max(1, workers)) as ex:       # the sandbox is a subprocess per check: threads overlap them
        results = list(ex.map(check, jobs))
    counts, parsed = [0] * len(tasks), [0] * len(tasks)
    for (i, _), (p, ok) in zip(jobs, results):
        parsed[i] += int(p)
        counts[i] += int(ok)
    return counts, parsed


def pass_counts(solver, tasks, k: int, workers: int = 4) -> list[int]:
    return sample_stats(solver, tasks, k, workers)[0]


def make_models(a):
    """(name, make_solver) pairs on the chosen engine, base first, and the engine's placement. Same engine settings as
    scripts/eval/judge_selfplay.py (4k context, multi-LoRA on vLLM) so the samples are drawn under the registered conditions."""
    from medha.compounding.sandbox import Executor
    from medha.compounding.solver import Solver

    pairs = [x.split("=", 1) for x in a.adapters]
    if a.engine == "vllm":
        from medha.compounding.backends import VLLMBackend
        eng = VLLMBackend(a.model, lora_slots=bool(pairs), max_model_len=4096)

        def served(path):
            def make():
                eng.use_adapter(path)
                return Solver(eng, Executor(), a.k, a.max_tokens, a.temperature)
            return make
        return [("base", served(None))] + [(n, served(p)) for n, p in pairs], eng.placement
    from medha.compounding.backends import HFBackend
    hf = HFBackend(a.model)
    state = {"model": hf.model}

    def solver():
        b = HFBackend.from_model(state["model"], hf.tok)
        b.prompts_per_call = 2
        return Solver(b, Executor(), a.k, a.max_tokens, a.temperature)

    def adapter(path):
        def make():
            from peft import PeftModel
            if hasattr(state["model"], "unload"):
                state["model"] = state["model"].unload()
            state["model"] = PeftModel.from_pretrained(state["model"], path).eval()
            return solver()
        return make
    return [("base", solver)] + [(n, adapter(p)) for n, p in pairs], hf.placement


def cmd_judge(a) -> None:
    import dataclasses
    import time

    from medha.compounding.expert import task_fingerprint
    from medha.compounding.selfplay import yardstick

    t0 = time.time()
    heldout, external = yardstick(a.seed, a.heldout, a.external, a.external_limit)
    parts = {"heldout": heldout, "external": external}
    models, placement = make_models(a)
    runs: dict = {}
    for name, make in models:
        solver = make()
        runs[name] = {}
        for part, tasks in parts.items():
            if tasks:
                counts, parsed = sample_stats(solver, tasks, a.k, a.workers)
                runs[name][part] = {"names": [t.uid for t in tasks], "counts": counts, "parsed": parsed}
        print(f"[rejudge] {name}: " + ", ".join(
            f"{p} per-sample pass rate {sum(r['counts']) / (a.k * len(r['counts'])):.3f}, parse rate "
            f"{sum(r['parsed']) / (a.k * len(r['parsed'])):.3f}" for p, r in runs[name].items()), flush=True)
    result = {"model": a.model, "seed": a.seed, "k": a.k, "temperature": a.temperature, "max_tokens": a.max_tokens,
              "engine": a.engine, "fingerprint": task_fingerprint(heldout + external), "runs": runs,
              "adapters": {n: p for n, p in (x.split("=", 1) for x in a.adapters)},
              "placement": dataclasses.asdict(placement) if placement else None, "seconds": round(time.time() - t0)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(result, indent=1, default=str))


def cmd_compare(a) -> None:
    files = [json.loads(Path(p).read_text()) for p in a.files]
    v = compare(files, a.contrasts, pass_j=a.pass_j, split=a.split)
    lines = report_lines(v)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "verdicts.json").write_text(json.dumps(v, indent=1, default=str))
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge", help="sample k answers per task for the base and each adapter (GPU)")
    j.add_argument("--model", required=True)
    j.add_argument("--seed", type=int, required=True)
    j.add_argument("--heldout", type=int, default=10, help="world tasks per depth, depths 1-8 (as the training run)")
    j.add_argument("--external", default=None)
    j.add_argument("--external-limit", type=int, default=0)
    j.add_argument("--adapters", nargs="*", default=[], help="name=path pairs")
    j.add_argument("--k", type=int, default=16)
    j.add_argument("--engine", default="vllm", choices=["vllm", "hf"])
    j.add_argument("--max-tokens", type=int, default=384)
    j.add_argument("--temperature", type=float, default=0.8)
    j.add_argument("--workers", type=int, default=4, help="sandbox checks in parallel")
    j.add_argument("--out", required=True)
    c = sub.add_parser("compare", help="paired permutation test over tasks (CPU)")
    c.add_argument("files", nargs="+")
    c.add_argument("--contrasts", nargs="+", default=list(DEFAULT_CONTRASTS), help="a:b pairs of run names")
    c.add_argument("--pass-j", type=int, default=4, help="the unbiased pass@j reported next to the per-sample rate")
    c.add_argument("--split", default="all", choices=list(SPLITS),
                   help="list_functions subset: dev = odd-numbered (c001, c003, ...), test = even-numbered (21d)")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    {"judge": cmd_judge, "compare": cmd_compare}[a.cmd](a)


if __name__ == "__main__":
    main()
