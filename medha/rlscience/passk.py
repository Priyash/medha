"""pass@k for k = 1..n with exact verifiers, for any LLMBackend, and the base-vs-trained comparison (18 Dec).

Yue et al. 2025 ("Does RL really incentivize reasoning capacity beyond the base model?") compare base and RL-trained models
by pass@k up to k = 256: RL ahead at small k and behind at large k means RL sharpened what the base could already sample;
tasks RL solves that the base never solves at large k would be a new skill. This module measures exactly that on our task
world, where every answer is checked by running it (medha.tasks: hidden tests, no model judges).

    pass_at_k        the unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al. 2021), computed exactly
    PassKRun         n samples a task (batched), each verified exactly; samples and verdicts cached on disk as JSON lines,
                     so an interrupted cloud run resumes where it stopped and a finished run can be extended to a larger n
    curve            mean pass@k over tasks for a k grid (and every k up to n, for the crossover), by split and depth
    compare          base vs trained: curves, differences with paired bootstrap intervals, the crossover k, the tasks
                     solved (at k = n) only by trained / only by base / by both, the exact sign test on them, and the
                     pre-registered verdict (research/RL_SCIENCE_PLAN.md: "sharpening", "new skill", ...)
    markdown         a readable report of a run or a comparison

The verifier is medha.tasks.reward.graded_reward: an answer passes when its solve() is right on every shown example and
every hidden test (graded reward 1.0); verdicts are cached per (task, program) so repeated programs cost one sandbox run.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import time
from fractions import Fraction
from math import comb
from pathlib import Path

from ..core.sandbox import Executor
from ..core.stats import sign_test
from ..tasks.judge import task_fingerprint
from ..tasks.library import Library, solution_source
from ..tasks.reward import graded_reward
from ..tasks.solver import Solver


def pass_at_k(n: int, c: int, k: int) -> float:
    """Probability that at least one of k samples drawn without replacement from n (c of them correct) is correct:
    1 - C(n-c, k) / C(n, k), exactly (integer arithmetic), so it is unbiased for the model's pass@k."""
    if not 0 <= c <= n or k < 1:
        raise ValueError(f"need 0 <= c <= n and k >= 1 (n={n}, c={c}, k={k})")
    if k > n:
        raise ValueError(f"k={k} > n={n}: pass@k is not estimable from n samples")
    if n - c < k:
        return 1.0
    return float(1 - Fraction(comb(n - c, k), comb(n, k)))


def k_grid(n: int) -> list[int]:
    """1, 2, 4, ... up to n, and n itself."""
    ks, k = [], 1
    while k <= n:
        ks.append(k)
        k *= 2
    if ks[-1] != n:
        ks.append(n)
    return ks


def task_prompt(task, primitives: bool = False) -> str:
    """The solver's prompt with no library (the same text rl rollouts and the selfplay yardstick use)."""
    return Solver(None, None, primitives=primitives).prompt(task, Library())


class Verifier:
    """Exact pass/fail of an answer on a task (every example and hidden test), cached per (task, program)."""

    def __init__(self, executor: Executor | None = None, primitives: bool = False):
        self.executor = executor or Executor()
        self.src, self.names = Solver(None, None, primitives=primitives).library_source(Library())
        self.cache: dict[tuple[str, str], float] = {}
        self.runs = 0

    def reward(self, task, text: str) -> float:
        program = solution_source(text)
        if program is None:
            return 0.0
        key = (task.uid, hashlib.sha1(program.encode()).hexdigest())
        if key not in self.cache:
            self.runs += 1
            self.cache[key] = graded_reward(self.executor, task, text, self.src, self.names)
        return self.cache[key]

    def passed(self, task, text: str) -> bool:
        return self.reward(task, text) >= 1.0


# ------------------------------------------------------------------ sampling with a disk cache

class PassKRun:
    def __init__(self, backend, tasks, n: int, label: str, cache_dir=None, max_tokens: int = 384,
                 temperature: float = 0.8, per_call: int = 32, prompts_per_call: int = 8, primitives: bool = False,
                 verifier: Verifier | None = None, describe: dict | None = None, log=print):
        """per_call: samples a task per generate call (n is reached over several calls, each one appended to the cache);
        prompts_per_call: tasks per generate_batch call. describe: what the samples come from (model, adapter, backend),
        stored with the cache, which refuses to resume with different settings."""
        self.backend, self.tasks, self.n, self.label = backend, list(tasks), int(n), label
        self.max_tokens, self.temperature = max_tokens, temperature
        self.per_call, self.prompts_per_call = max(1, per_call), max(1, prompts_per_call)
        self.primitives, self.log = primitives, log
        self.verifier = verifier or Verifier(primitives=primitives)
        self.describe = describe or {}
        self.dir = Path(cache_dir) / label if cache_dir else None
        uids = [t.uid for t in self.tasks]
        if len(set(uids)) != len(uids):
            raise ValueError("task uids must be unique")
        self.texts: dict[str, list[str]] = {t.uid: [] for t in self.tasks}
        self.passes: dict[str, list[bool]] = {t.uid: [] for t in self.tasks}

    def _meta(self) -> dict:
        return {"label": self.label, "tasks": task_fingerprint(self.tasks), "n_tasks": len(self.tasks),
                "max_tokens": self.max_tokens, "temperature": self.temperature, "primitives": self.primitives,
                "describe": self.describe}

    def _load(self) -> int:
        """Samples already on disk (a resumed run). A torn last line (the process died mid-write) is ignored."""
        if self.dir is None:
            return 0
        self.dir.mkdir(parents=True, exist_ok=True)
        meta_path, rows_path = self.dir / "meta.json", self.dir / "samples.jsonl"
        meta = self._meta()
        if meta_path.exists():
            old = json.loads(meta_path.read_text())
            diff = {k: (old.get(k), v) for k, v in meta.items() if old.get(k) != v}
            if diff:
                raise ValueError(f"the cache at {self.dir} was made with other settings: {diff}; use another --cache-dir "
                                 "or label")
        else:
            meta_path.write_text(json.dumps(meta, indent=1))
        loaded = 0
        if rows_path.exists():
            if rows_path.stat().st_size and not rows_path.read_bytes().endswith(b"\n"):
                with open(rows_path, "a") as f:      # end the torn line, so the next row does not join it
                    f.write("\n")
            with open(rows_path) as f:
                for line in f:
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    uid = row.get("task")
                    if uid in self.texts and len(row.get("texts", [])) == len(row.get("passed", [])):
                        self.texts[uid] += row["texts"]
                        self.passes[uid] += [bool(x) for x in row["passed"]]
                        loaded += len(row["texts"])
        return loaded

    def _append(self, rows: list[dict]) -> None:
        if self.dir is None:
            return
        with open(self.dir / "samples.jsonl", "a") as f:
            for row in rows:
                f.write(json.dumps(row) + "\n")
            f.flush()
            os.fsync(f.fileno())

    def run(self) -> dict:
        t0 = time.time()
        loaded = self._load()
        if loaded:
            self.log(f"[passk:{self.label}] resumed with {loaded} cached samples")
        by_uid = {t.uid: t for t in self.tasks}
        prompts = {t.uid: task_prompt(t, self.primitives) for t in self.tasks}
        generated = 0
        while True:
            todo = [t for t in self.tasks if len(self.texts[t.uid]) < self.n]
            if not todo:
                break
            # up to prompts_per_call tasks a call, each given the same number of new samples (one generate_batch call)
            group = todo[: self.prompts_per_call]
            want = min(self.per_call, min(self.n - len(self.texts[t.uid]) for t in group))
            batches = self.backend.generate_batch([prompts[t.uid] for t in group], want, self.max_tokens,
                                                  self.temperature)
            rows = []
            for t, comps in zip(group, batches):
                texts = [c.text for c in comps][:want]
                passed = [self.verifier.passed(by_uid[t.uid], x) for x in texts]
                self.texts[t.uid] += texts
                self.passes[t.uid] += passed
                rows.append({"task": t.uid, "texts": texts, "passed": passed})
                generated += len(texts)
            self._append(rows)
            done = sum(min(self.n, len(v)) for v in self.texts.values())
            self.log(f"[passk:{self.label}] {done}/{self.n * len(self.tasks)} samples "
                     f"({time.time() - t0:.0f} s, {self.verifier.runs} sandbox runs)")
        return self.result(seconds=time.time() - t0, generated=generated, loaded=loaded)

    def result(self, **extra) -> dict:
        tasks = []
        for t in self.tasks:
            ps = self.passes[t.uid][: self.n]
            tasks.append({"uid": t.uid, "split": t.meta.get("split", "all"), "depth": t.depth, "n": len(ps),
                          "c": sum(ps), "program": t.meta.get("program", "")})
        ks = k_grid(self.n)
        return {"label": self.label, "n": self.n, "k_grid": ks, "tasks": tasks, **curves(tasks, ks),
                "meta": self._meta(), "run": extra,
                # every sample's verdict, in order: a comparison can cut a run to a smaller common n
                "passes": {t.uid: [int(x) for x in self.passes[t.uid][: self.n]] for t in self.tasks}}


# ------------------------------------------------------------------ curves and the comparison

def _curve(rows: list[dict], ks) -> dict:
    if not rows:
        return {}
    return {str(k): sum(pass_at_k(r["n"], r["c"], k) for r in rows) / len(rows) for k in ks}


def curves(tasks: list[dict], ks) -> dict:
    """Mean pass@k over all tasks, by split and by depth."""
    splits = sorted({r["split"] for r in tasks})
    depths = sorted({r["depth"] for r in tasks})
    return {"curve": _curve(tasks, ks),
            "by_split": {s: _curve([r for r in tasks if r["split"] == s], ks) for s in splits},
            "by_depth": {str(d): _curve([r for r in tasks if r["depth"] == d], ks) for d in depths}}


def _bootstrap(d: list[float], reps: int, seed: int) -> tuple[float, float]:
    """Percentile 95% interval of the mean of paired per-task differences (tasks resampled), deterministic in seed."""
    m = len(d)
    try:
        import numpy as np
        idx = np.random.default_rng(seed).integers(0, m, size=(reps, m))
        means = np.sort(np.asarray(d, dtype=float)[idx].mean(axis=1)).tolist()
    except ImportError:
        rng = random.Random(seed)
        means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(reps))
    return means[int(0.025 * reps)], means[max(0, int(0.975 * reps) - 1)]


def crossover(base: list[dict], trained: list[dict], n: int) -> int | None:
    """The smallest k (1..n) at which the base's mean pass@k catches up with the trained model's, when the trained
    model is ahead at k = 1; None when it never catches up (or is not ahead at k = 1)."""
    def mean(rows, k):
        return sum(pass_at_k(r["n"], r["c"], k) for r in rows) / len(rows)
    if not base or mean(trained, 1) <= mean(base, 1):
        return None
    for k in range(2, n + 1):
        if mean(base, k) >= mean(trained, k):
            return k
    return None


def compare(base: dict, trained: dict, reps: int = 2000, seed: int = 0, alpha: float = 0.05) -> dict:
    """Base vs trained on the same tasks, overall and per split (the pre-registered unit is the split)."""
    bt = {r["uid"]: r for r in base["tasks"]}
    tt = {r["uid"]: r for r in trained["tasks"]}
    if set(bt) != set(tt):
        raise ValueError("base and trained were not measured on the same tasks")
    n = min(min(r["n"] for r in base["tasks"]), min(r["n"] for r in trained["tasks"]))
    ks = k_grid(n)
    out = {"base": base["label"], "trained": trained["label"], "n": n, "k_grid": ks, "parts": {}}
    order = [r["uid"] for r in base["tasks"]]
    splits = ["all"] + sorted({bt[u]["split"] for u in order})
    for part in splits:
        uids = [u for u in order if part == "all" or bt[u]["split"] == part]
        # pass@k at a common n: a run measured with more samples is cut to the first n (the samples are i.i.d.)
        b = [{**bt[u], "n": n, "c": _c_at(base, u, n)} for u in uids]
        t = [{**tt[u], "n": n, "c": _c_at(trained, u, n)} for u in uids]
        rows = {}
        for k in ks:
            d = [pass_at_k(n, y["c"], k) - pass_at_k(n, x["c"], k) for x, y in zip(b, t)]
            lo, hi = _bootstrap(d, reps, seed)
            rows[str(k)] = {"base": sum(pass_at_k(n, x["c"], k) for x in b) / len(b),
                            "trained": sum(pass_at_k(n, y["c"], k) for y in t) / len(t),
                            "diff": sum(d) / len(d), "ci": [lo, hi]}
        sb, st = [int(x["c"] > 0) for x in b], [int(y["c"] > 0) for y in t]
        sets = {"only_trained": [u for u, x, y in zip(uids, sb, st) if y and not x],
                "only_base": [u for u, x, y in zip(uids, sb, st) if x and not y],
                "both": [u for u, x, y in zip(uids, sb, st) if x and y],
                "neither": [u for u, x, y in zip(uids, sb, st) if not x and not y]}
        sig = sign_test(st, sb)
        part_out = {"tasks": len(uids), "k": rows, "crossover_k": crossover(b, t, n),
                    "solved_at_n": {k: len(v) for k, v in sets.items()}, "sets": sets, "sign_test_at_n": sig}
        part_out["verdict"] = verdict(part_out, n, alpha)
        out["parts"][part] = part_out
    return out


def _c_at(result: dict, uid: str, n: int) -> int:
    """Correct samples among the first n of a task (from the per-sample record when the run kept it)."""
    row = next(r for r in result["tasks"] if r["uid"] == uid)
    if row["n"] == n:
        return row["c"]
    seq = (result.get("passes") or {}).get(uid)
    if seq is None:
        raise ValueError(f"{result['label']} has n={row['n']} for {uid} but no per-sample record to cut it to n={n}")
    return sum(seq[:n])


def verdict(part: dict, n: int, alpha: float = 0.05) -> dict:
    """The pre-registered reading of one split (research/RL_SCIENCE_PLAN.md, section "Criteria"):

    new skill     tasks solved at k = n only by the trained model outnumber those only by the base, exact two-sided sign
                  test p < alpha, AND the trained model's pass@n is higher with the paired 95% bootstrap interval > 0
    sharpening    pass@1 higher (interval > 0) and NOT new skill: the gain is in probability on what the base samples
    narrowing     sharpening, and the base's pass@n is higher (interval < 0): the trained model covers less (Yue et al.)
    regression    pass@1 lower (interval < 0) and not new skill
    no effect     none of the above
    """
    k1, kn = part["k"]["1"], part["k"][str(n)]
    st = part["sign_test_at_n"]
    new = st["wins"] > st["losses"] and st["p"] < alpha and kn["ci"][0] > 0
    sharp = k1["ci"][0] > 0
    if new:
        label = "new skill" + (" (with sharpening)" if sharp else "")
    elif sharp:
        label = "narrowing" if kn["ci"][1] < 0 else "sharpening"
    elif k1["ci"][1] < 0:
        label = "regression"
    else:
        label = "no effect"
    return {"label": label, "pass1_diff": k1["diff"], "pass1_ci": k1["ci"], "passn_diff": kn["diff"],
            "passn_ci": kn["ci"], "only_trained": st["wins"], "only_base": st["losses"], "sign_p": st["p"],
            "crossover_k": part["crossover_k"]}


# ------------------------------------------------------------------ reports

def _fmt(x: float) -> str:
    return f"{x:.3f}"


def markdown_result(res: dict) -> str:
    ks = res["k_grid"]
    lines = [f"# pass@k: {res['label']}", "", f"n = {res['n']} samples a task, {len(res['tasks'])} tasks, "
             f"temperature {res['meta']['temperature']}, max tokens {res['meta']['max_tokens']}.", "",
             "| part | " + " | ".join(f"k={k}" for k in ks) + " |", "|---|" + "---|" * len(ks)]
    lines.append("| all | " + " | ".join(_fmt(res["curve"][str(k)]) for k in ks) + " |")
    for s, cur in res["by_split"].items():
        lines.append(f"| {s} | " + " | ".join(_fmt(cur[str(k)]) for k in ks) + " |")
    for d, cur in res["by_depth"].items():
        lines.append(f"| depth {d} | " + " | ".join(_fmt(cur[str(k)]) for k in ks) + " |")
    solved = sum(1 for r in res["tasks"] if r["c"] > 0)
    lines += ["", f"Tasks solved by at least one sample: {solved} of {len(res['tasks'])}."]
    return "\n".join(lines) + "\n"


def markdown_comparison(cmp: dict) -> str:
    ks = cmp["k_grid"]
    lines = [f"# {cmp['trained']} vs {cmp['base']}: pass@k", "", f"Common n = {cmp['n']} samples a task. Differences "
             "are trained minus base, with paired 95% bootstrap intervals over tasks. Verdicts follow "
             "research/RL_SCIENCE_PLAN.md (Criteria).", ""]
    lines += ["| part | tasks | verdict | pass@1 diff | pass@n diff | crossover k | only trained | only base | both | "
              "neither | sign p |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, p in cmp["parts"].items():
        v, s = p["verdict"], p["solved_at_n"]
        lines.append(f"| {name} | {p['tasks']} | **{v['label']}** | {v['pass1_diff']:+.3f} "
                     f"[{v['pass1_ci'][0]:+.3f}, {v['pass1_ci'][1]:+.3f}] | {v['passn_diff']:+.3f} "
                     f"[{v['passn_ci'][0]:+.3f}, {v['passn_ci'][1]:+.3f}] | {p['crossover_k'] or '-'} | "
                     f"{s['only_trained']} | {s['only_base']} | {s['both']} | {s['neither']} | {v['sign_p']:.3g} |")
    for name, p in cmp["parts"].items():
        lines += ["", f"## {name}", "", "| k | base | trained | diff | 95% CI |", "|---|---|---|---|---|"]
        for k in ks:
            r = p["k"][str(k)]
            lines.append(f"| {k} | {_fmt(r['base'])} | {_fmt(r['trained'])} | {r['diff']:+.3f} | "
                         f"[{r['ci'][0]:+.3f}, {r['ci'][1]:+.3f}] |")
        if p["sets"]["only_trained"]:
            lines += ["", "Solved only by the trained model at k = n: " + ", ".join(p["sets"]["only_trained"][:40])]
    return "\n".join(lines) + "\n"


def write(obj: dict, out_dir, stem: str, md: str) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    j, m = out / f"{stem}.json", out / f"{stem}.md"
    j.write_text(json.dumps(obj, indent=1, default=str))
    m.write_text(md)
    return j, m


__all__ = ["PassKRun", "Verifier", "compare", "crossover", "curves", "k_grid", "markdown_comparison", "markdown_result",
           "pass_at_k", "task_prompt", "verdict", "write"]
