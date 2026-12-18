"""A controlled study of why a small LLM's 6.60p policy proposals fail (18 Dec pilot: 29% valid, none beat the seed).

Every sample has the same parent (the current seed policy, program 0 of the pilot's archive, with its recorded grade and
detail) and the same prompt context (the pilot's final archive: its inspirations on island 0, its run notes and lineage
notes, the graded objective, the parent's feedback), built by the loop's own node_prompt; only one factor changes per arm:

    A  baseline: full rewrite, thinking off, temperature 0.7, the pilot's proposal-quality options
    B  SEARCH/REPLACE diff edits (diff_prob 1) instead of a full rewrite
    C  temperature 1.0
    D  thinking on, max_tokens 4096
    E  minimal prompt: problem + API + parent + the answer instruction (no objective, feedback, notes, inspirations,
       IDEA request)

Answers are parsed by the loop's _extract and checked by its node_check (tolerant diff repair, check_program, exact
repeats of the archive, the 0.995 near-duplicate filter), one sample at a time against the pilot archive. Candidates that
pass are smoke-run (3 s) and then run in the engine at n = 12 from scratch for 30 s on fixed seeds, as is the seed
policy (more seeds), in at most 2 CPU processes, while the model writes the next answer (one request at a time).

    /tmp/medha-venv/bin/python scripts/eval/proposal_study.py --per-arm 12 --per-arm-d 8 --minutes 75
Outputs: results/proposal_study/{samples.json, seed_runs.json, summary.json}. Resumable (samples already saved are kept).
"""

from __future__ import annotations

import argparse
import ast
import dataclasses
import difflib
import json
import re
import statistics
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.core.runner import ProgramRunner  # noqa: E402
from medha.discovery import prompt as prompts  # noqa: E402
from medha.discovery.loop import Child, Loop, LoopConfig, _code_key  # noqa: E402
from medha.discovery.problems.no_five_sphere_policy import NoFiveSpherePolicy660  # noqa: E402
from medha.discovery.state import RunState  # noqa: E402
from medha.gateway.client import FAILED, client_for  # noqa: E402
from medha.gateway.registry import Endpoint  # noqa: E402

MODEL = "mlx-community/Qwen3-8B-4bit"
URL = "http://127.0.0.1:8080/v1"
PILOT = ROOT / "results/pilot2/L_s1/state.json"
OUT = ROOT / "results/proposal_study"
EVAL_SEEDS = (1, 2)
SEED_POLICY_SEEDS = (1, 2, 3, 4, 5, 6)
RUN_S = 30.0
SMOKE_S = 3.0

ARMS = {
    "A": dict(about="baseline: full rewrite, thinking off, T=0.7, quality prompt", diff=False, temperature=0.7,
              thinking=False, max_tokens=2048, minimal=False),
    "B": dict(about="diff edits (SEARCH/REPLACE)", diff=True, temperature=0.7, thinking=False, max_tokens=2048,
              minimal=False),
    "C": dict(about="temperature 1.0", diff=False, temperature=1.0, thinking=False, max_tokens=2048, minimal=False),
    "D": dict(about="thinking on, max_tokens 4096", diff=False, temperature=0.7, thinking=True, max_tokens=4096,
              minimal=False),
    "E": dict(about="minimal prompt (problem + API + parent)", diff=False, temperature=0.7, thinking=False,
              max_tokens=2048, minimal=True),
}


def free_memory_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()
    m = re.search(r"(\d+)%", out[-1] if out else "")
    return int(m.group(1)) if m else 100


def wait_for_memory(log):
    while (f := free_memory_pct()) < 15:
        log(f"memory free {f}% < 15%: waiting 30 s")
        time.sleep(30)


# ------------------------------------------------------------------------------------------------ program analysis
def _skeleton(code: str) -> str | None:
    """The policy's AST with every constant blanked (None if it does not parse): equal skeletons = constants-only."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant):
            node.value = 0
    return ast.dump(tree, annotate_fields=False)


def _defs(code: str) -> dict[str, str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            out[node.name] = ast.dump(node)
        elif isinstance(node, ast.Assign):
            for t in node.targets:
                if isinstance(t, ast.Name):
                    out[t.id] = ast.dump(node.value)
    return out


def change_summary(parent_view: str, child_view: str) -> dict:
    a, b = parent_view.strip().splitlines(), child_view.strip().splitlines()
    diff = list(difflib.unified_diff(a, b, "parent", "child", n=0, lineterm=""))
    added = [x[1:] for x in diff if x.startswith("+") and not x.startswith("+++")]
    removed = [x[1:] for x in diff if x.startswith("-") and not x.startswith("---")]
    code_added = [x for x in added if x.strip() and not x.strip().startswith("#")]
    code_removed = [x for x in removed if x.strip() and not x.strip().startswith("#")]
    pd, cd = _defs(parent_view), _defs(child_view)
    sk_p, sk_c = _skeleton(parent_view), _skeleton(child_view)
    same_ast = sk_p is not None and sk_c is not None and ast.dump(ast.parse(parent_view)) == ast.dump(ast.parse(child_view))
    return {
        "lines_added": len(code_added), "lines_removed": len(code_removed),
        "identical_ignoring_whitespace": " ".join(parent_view.split()) == " ".join(child_view.split()),
        "identical_ignoring_comments": same_ast,
        "constants_only": sk_p is not None and sk_c is not None and sk_p == sk_c and not same_ast,
        "changed": sorted(k for k in set(pd) | set(cd) if pd.get(k) != cd.get(k)),
        "new_names": sorted(set(cd) - set(pd)), "dropped_names": sorted(set(pd) - set(cd)),
        "similarity": round(difflib.SequenceMatcher(None, parent_view, child_view, autojunk=False).ratio(), 4),
        "diff": "\n".join(diff)[:4000],
    }


IDEA = re.compile(r"IDEA:\s*(.+)")


# ------------------------------------------------------------------------------------------------ evaluation
class Engine:
    """At most 2 sandboxed engine runs at once (ProgramRunner, 1 thread each)."""

    def __init__(self, problem):
        self.problem, self.runner = problem, ProgramRunner()

    def run(self, code: str, seed: int, budget: float) -> dict:
        r = self.runner.call(code, "search", [[], budget, seed], budget_s=budget)
        if not r.ok:
            return {"ok": False, "seed": seed, "budget_s": budget, "reason": str(r.reason)[:400],
                    "seconds": round(r.seconds, 2)}
        s = self.problem.evaluate(r.value)
        if not s.valid:
            return {"ok": False, "seed": seed, "budget_s": budget, "reason": "invalid set: " + str(s.reason)[:300],
                    "seconds": round(r.seconds, 2)}
        d = s.detail or {}
        return {"ok": True, "seed": seed, "budget_s": budget, "size": int(s.value), "best_at_s": d.get("best_at_s"),
                "moves": d.get("moves"), "moves_per_s": d.get("moves_per_s"), "resets": d.get("resets"),
                "bad_moves": d.get("bad_moves"), "seconds": round(r.seconds, 2)}

    def evaluate(self, code: str) -> dict:
        """smoke (3 s, seed 1), then RUN_S on each EVAL_SEED; crash = the smoke or a full run failing."""
        smoke = self.run(code, EVAL_SEEDS[0], SMOKE_S)
        if not smoke["ok"]:
            return {"status": "crash", "smoke": smoke, "runs": []}
        runs = [self.run(code, s, RUN_S) for s in EVAL_SEEDS]
        bad = [r for r in runs if not r["ok"]]
        return {"status": "crash" if bad else "valid", "smoke": smoke, "runs": runs}


# ------------------------------------------------------------------------------------------------ the study
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-arm", type=int, default=12)
    ap.add_argument("--per-arm-d", type=int, default=8)
    ap.add_argument("--arms", default="ABCDE")
    ap.add_argument("--minutes", type=float, default=75.0, help="no new model request after this (from the start)")
    ap.add_argument("--dry", action="store_true", help="build and print the prompts only")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logf = open(OUT / "study.log", "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    t_start = time.time()
    deadline = t_start + 60 * a.minutes
    problem = NoFiveSpherePolicy660(12)
    st = RunState.load(PILOT)
    parent = st.by_id(0)
    assert parent.patch == "seed" and problem.program_view(parent.code) == problem.program_view(problem.seed_program())
    parent_view = problem.program_view(parent.code)

    def loop_for(diff: bool) -> Loop:
        cfg = LoopConfig(islands=2, children_per_island=2, inspirations=2, budget_s=60.0, smoke_s=2.0, workers=1,
                         selection="puct", diff_prob=1.0 if diff else 0.0, feedback=True, tolerant_diff=True,
                         novelty=0.995, meta_every=2, max_prompt_tokens=3800, substantive=True, fitness="graded",
                         seed=1)
        return Loop(problem, proposer=None, cfg=cfg, evaluator=object())

    loops = {False: loop_for(False), True: loop_for(True)}
    prompts_by_arm = {}
    for arm, spec in ARMS.items():
        if spec["minimal"]:
            par = dataclasses.replace(parent, value=32.0, reason="")
            prompts_by_arm[arm] = prompts.build(problem, par, [], best_value=32.0, budget_s=60.0, diff=False)
        else:
            kid = loops[spec["diff"]].node_prompt(st, [Child(parent.island, parent.id)])[0]
            assert kid.diff == spec["diff"]
            prompts_by_arm[arm] = kid.prompt
    (OUT / "prompts.json").write_text(json.dumps(prompts_by_arm, indent=1))
    for arm, p in prompts_by_arm.items():
        log(f"arm {arm}: prompt {len(p)} chars, ~{prompts.estimate_tokens(p)} tokens")
    if a.dry:
        return

    samples_path, seeds_path = OUT / "samples.json", OUT / "seed_runs.json"
    samples = json.loads(samples_path.read_text()) if samples_path.exists() else []
    lock = threading.Lock()

    def save():
        with lock:
            samples_path.write_text(json.dumps(samples, indent=1, default=str))

    engine = Engine(problem)
    evals = ThreadPoolExecutor(2)                           # 2 CPU processes at most (each eval runs serially)
    seed_runs = json.loads(seeds_path.read_text()) if seeds_path.exists() else []
    seed_futs = []
    if not seed_runs:
        def seed_job(s):
            r = engine.run(parent.code, s, RUN_S)
            with lock:
                seed_runs.append(r)
                seeds_path.write_text(json.dumps(seed_runs, indent=1))
            log(f"seed policy seed {s}: {r.get('size')} at {r.get('best_at_s')} s ({r.get('reason', '')})")
        seed_futs = [evals.submit(seed_job, s) for s in SEED_POLICY_SEEDS]

    clients = {arm: client_for(Endpoint("fast", MODEL, URL, "fast", 1.0, (spec["temperature"],), spec["max_tokens"],
                                        spec["thinking"], 1), spec["temperature"])[0] for arm, spec in ARMS.items()}
    done = {}
    for s in samples:
        done[s["arm"]] = done.get(s["arm"], 0) + 1
    order = []
    for i in range(max(a.per_arm, a.per_arm_d)):
        for arm in a.arms:
            if i < (a.per_arm_d if arm == "D" else a.per_arm):
                order.append((arm, i))
    futs = []

    def eval_job(rec):
        res = engine.evaluate(rec["code"])
        with lock:
            rec["eval"] = res
            if res["status"] == "crash":
                bad = res["smoke"] if not res["smoke"]["ok"] else next(r for r in res["runs"] if not r["ok"])
                rec["category"], rec["crash"] = "crash", bad["reason"]
            else:
                rec["category"] = "valid"
        save()
        sizes = [r.get("size") for r in res["runs"]]
        log(f"  eval {rec['arm']}#{rec['i']}: {res['status']} {sizes} {rec.get('crash', '')[:120]}")

    for arm, i in order:
        if i < done.get(arm, 0):
            continue
        if time.time() > deadline:
            log("deadline: no more model requests")
            break
        wait_for_memory(log)
        spec = ARMS[arm]
        client = clients[arm]
        t0 = time.time()
        meta, text = {}, ""
        try:
            msg = client.model.invoke(prompts_by_arm[arm])
            text = msg.content if isinstance(msg.content, str) else str(msg.content)
            u = getattr(msg, "usage_metadata", None) or {}
            meta = {"input_tokens": u.get("input_tokens"), "output_tokens": u.get("output_tokens"),
                    "finish_reason": (msg.response_metadata or {}).get("finish_reason")}
        except Exception as e:                       # noqa: BLE001: a failed call is a recorded sample
            text = f"{FAILED}: {type(e).__name__}: {str(e)[:200]})"
        secs = time.time() - t0
        rec = {"arm": arm, "i": i, "seconds": round(secs, 1), **meta, "answer": text}
        if text.startswith(FAILED):
            rec.update(category="request failed", reason=text)
            samples.append(rec)
            save()
            log(f"{arm}#{i}: request failed after {secs:.0f} s: {text[:150]}")
            continue
        lp = loops[spec["diff"]]
        code, patch, why = lp._extract(text, parent.code)
        kid = Child(parent.island, parent.id, code=code, patch=patch, reason=why, answer=text, diff=spec["diff"])
        lp.node_check(st, [kid])                     # repair, check_program, exact repeats, near-duplicates
        rec.update(patch=kid.patch, loop_reason=kid.reason, edit_info=kid.info,
                   idea=(IDEA.search(text).group(1).strip()[:300] if IDEA.search(text) else ""),
                   thinking_chars=len(text.split("</think>")[0]) if "</think>" in text else 0)
        if kid.code is not None:
            view = problem.program_view(kid.code)
            rec["policy"] = view
            rec["change"] = change_summary(parent_view, view)
            same_arm = [s for s in samples if s["arm"] == arm and s.get("policy")
                        and " ".join(s["policy"].split()) == " ".join(view.split())]
            rec["dup_within_arm"] = bool(same_arm)
        r = kid.reason
        if kid.code is None:
            rec["category"] = "no program"
            rec["reason"] = r + (" (truncated: max_tokens)" if meta.get("finish_reason") == "length" else "")
        elif r == "repeat of an earlier program":
            rec["category"] = "copy of parent" if rec["change"]["identical_ignoring_whitespace"] else "repeat of archive"
        elif r.startswith("near-duplicate"):
            rec["category"] = "near-duplicate"
            rec["reason"] = r
        elif r:
            rec["category"] = "fails check"
            rec["reason"] = r
        else:
            rec["category"] = "pending eval"
            rec["code"] = kid.code
        samples.append(rec)
        save()
        ch = rec.get("change", {})
        log(f"{arm}#{i}: {secs:.0f} s, {meta.get('output_tokens')} out tok, {meta.get('finish_reason')}: "
            f"{rec['category']} {rec.get('reason', '')[:100]} | +{ch.get('lines_added')}/-{ch.get('lines_removed')} "
            f"const-only={ch.get('constants_only')} | IDEA: {rec['idea'][:100]}")
        if rec["category"] == "pending eval":
            futs.append(evals.submit(eval_job, rec))

    for f in seed_futs + futs:
        f.result()
    save()
    summarize(samples, seed_runs, log, time.time() - t_start)


def summarize(samples, seed_runs, log, elapsed):
    seed_by = {}
    for r in seed_runs:
        if r.get("ok"):
            seed_by.setdefault(r["seed"], []).append(r["size"])
    seed_sizes = [r["size"] for r in seed_runs if r.get("ok")]
    seed_fixed = [s for k in EVAL_SEEDS for s in seed_by.get(k, [])]
    ref = statistics.fmean(seed_fixed) if seed_fixed else float("nan")
    out = {"elapsed_min": round(elapsed / 60, 1), "seed_policy": {"runs": seed_runs, "mean_all": statistics.fmean(
        seed_sizes) if seed_sizes else None, "mean_on_eval_seeds": ref,
        "best_at_s_on_eval_seeds": [r.get("best_at_s") for r in seed_runs if r.get("ok") and r["seed"] in EVAL_SEEDS]},
        "arms": {}}
    for arm in ARMS:
        rows = [s for s in samples if s["arm"] == arm]
        if not rows:
            continue
        n = len(rows)
        cats = {}
        for s in rows:
            cats[s["category"]] = cats.get(s["category"], 0) + 1
        valid = [s for s in rows if s["category"] == "valid"]
        means = [statistics.fmean(r["size"] for r in s["eval"]["runs"]) for s in valid]
        out["arms"][arm] = {
            "about": ARMS[arm]["about"], "n": n, "categories": cats,
            "valid_pct": round(100 * len(valid) / n), "copy_pct": round(100 * cats.get("copy of parent", 0) / n),
            "near_dup_pct": round(100 * cats.get("near-duplicate", 0) / n),
            "crash_pct": round(100 * cats.get("crash", 0) / n),
            "constants_only": sum(1 for s in rows if s.get("change", {}).get("constants_only")),
            "dup_within_arm": sum(1 for s in rows if s.get("dup_within_arm")),
            "truncated": sum(1 for s in rows if s.get("finish_reason") == "length"),
            "mean_size": round(statistics.fmean(means), 2) if means else None,
            "max_size": max(means) if means else None,
            "share_ge_seed": round(sum(m >= ref for m in means) / len(means), 2) if means else None,
            "mean_seconds": round(statistics.fmean(s["seconds"] for s in rows), 1),
            "mean_output_tokens": round(statistics.fmean(s.get("output_tokens") or 0 for s in rows)),
        }
    out["per_sample"] = provenance(samples)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1, default=str))
    log(json.dumps({k: {kk: v[kk] for kk in ("n", "valid_pct", "copy_pct", "near_dup_pct", "crash_pct", "mean_size",
                                             "max_size", "share_ge_seed", "categories")} for k, v in out["arms"].items()},
                   indent=1))
    log(f"seed policy: mean {out['seed_policy']['mean_all']} (all seeds), {ref} on eval seeds {EVAL_SEEDS}")


def provenance(samples) -> list[dict]:
    """Per sample: which archive policy its code is closest to (comments and docstrings stripped: the parent = the seed,
    or an inspiration shown in the prompt, or another archive program) and the semantic diff against that source."""
    problem = NoFiveSpherePolicy660(12)
    st = RunState.load(PILOT)
    srcs = {}
    for p in st.programs:
        if p.code and p.patch != "promoted":
            v = prompts.compact(problem.program_view(p.code))
            srcs.setdefault(v, p.id)
    rows = []
    for s in samples:
        row = {k: s.get(k) for k in ("arm", "i", "category", "idea", "output_tokens", "finish_reason", "seconds")}
        row["reason"] = s.get("reason") or s.get("crash") or ""
        if s.get("eval"):
            row["sizes"] = [r.get("size") for r in s["eval"]["runs"]]
            row["best_at_s"] = [r.get("best_at_s") for r in s["eval"]["runs"]]
        if s.get("policy"):
            c = prompts.compact(s["policy"])
            best = max(srcs, key=lambda v: difflib.SequenceMatcher(None, v, c, autojunk=False).ratio())
            row["closest_archive_program"] = srcs[best]
            row["closest_similarity"] = round(difflib.SequenceMatcher(None, best, c, autojunk=False).ratio(), 4)
            d = [x for x in difflib.unified_diff(best.splitlines(), c.splitlines(), n=0, lineterm="")
                 if x[:1] in "+-" and x[:3] not in ("+++", "---")]
            row["semantic_lines_changed"] = len(d)
            row["semantic_diff"] = "\n".join(d)[:1500]
            row["constants_only_vs_parent"] = (s.get("change") or {}).get("constants_only")
        rows.append(row)
    return rows


if __name__ == "__main__":
    if "--summary" in sys.argv:
        s = json.loads((OUT / "samples.json").read_text())
        r = json.loads((OUT / "seed_runs.json").read_text())
        summarize(s, r, print, 0.0)
    else:
        main()
