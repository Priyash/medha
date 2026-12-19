"""Why does an LLM not find better 6.60p12 policies? A decomposition into IDEATION, IMPLEMENTATION and SELECTION.

    step0      grade hand-written variants of the seed policy (results/failure_decomp/policies/*.py) on the official
               benchmark seeds (SEED_BASE 6600) and a fresh set (+5000 = 11600); known-better = beats the seed by more
               than the noise floor on both
    ideate     ask the 14B N times for 5 concrete ideas (problem, API, seed policy, graded objective: the loop's own
               prompt with the answer instruction replaced); answers saved for recall scoring
    implement  for each idea (prose), the loop's small-model prompt (hook mode, the idea as the child's direction) K
               times; parsed by Loop._extract_hook, checked by Loop.node_check; valid ones graded on both seed sets
    select     PUCT (select.puct_parents) on the 14B run's real archive with the hand-written better program inserted as a
               child of the seed: is it picked, and does its lineage keep getting picked over several simulated
               generations (children graded at the noise level around their parent)

    /tmp/medha-venv/bin/python scripts/eval/failure_decomp_660.py step0|ideate|implement|select [...]
Outputs: results/failure_decomp/{step0,ideation,implementation,selection}.json, written after every item.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from medha.discovery import grading, select  # noqa: E402
from medha.discovery import problems  # noqa: E402
from medha.discovery.loop import Child, Loop, LoopConfig  # noqa: E402
from medha.discovery.state import Program, RunState  # noqa: E402
from medha.gateway.client import client_for  # noqa: E402
from medha.gateway.registry import Endpoint  # noqa: E402

OUT = ROOT / "results/failure_decomp"
POL = OUT / "policies"
MODEL, URL = "mlx-community/Qwen3-14B-4bit", "http://127.0.0.1:8080/v1"
FRESH = 11600
WORKERS = 2


def free_memory_pct() -> int:
    out = subprocess.run(["memory_pressure"], capture_output=True, text=True).stdout.strip().splitlines()
    m = re.search(r"(\d+)%", out[-1] if out else "")
    return int(m.group(1)) if m else 100


def wait_for_memory():
    while (f := free_memory_pct()) < 15:
        print(f"memory free {f}% < 15%: waiting 30 s", flush=True)
        time.sleep(30)


def load(name, default):
    p = OUT / name
    return json.loads(p.read_text()) if p.exists() else default


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = OUT / (name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(OUT / name)


P = problems.get("6.60p12")
BENCH = grading.Benchmark(P)
_old = grading.PolicyBenchmark660.SEED_BASE
grading.PolicyBenchmark660.SEED_BASE = FRESH
BENCH_FRESH = grading.Benchmark(P)
grading.PolicyBenchmark660.SEED_BASE = _old
GRADERS = {"official": grading.Grader(P, BENCH), "fresh": grading.Grader(P, BENCH_FRESH)}


def grade(code: str) -> dict:
    """Both seed sets: grade, per-case sizes, failures."""
    out = {}
    for name, g in GRADERS.items():
        wait_for_memory()
        ev = g.grade_all([code], WORKERS)[0]
        out[name] = {"valid": ev.score.valid, "grade": ev.score.value if ev.score.valid else None,
                     "sizes": [r["value"] for r in ev.cases], "failed": [r["reason"] for r in ev.cases if not r["valid"]],
                     "capped": [r["detail"].get("time_capped") for r in ev.cases], "seconds": round(ev.seconds, 1)}
    return out


# ------------------------------------------------------------------------------------------------ step 0
def step0(a):
    res = load("step0.json", {})
    names = ["seed"] + sorted(p.stem for p in POL.glob("*.py"))
    for name in names:
        if name in res:
            continue
        # "seed": the tabu seed this study measured (STUCK = 800, the default seed until 19 Dec 2026)
        pol = P.seed_policy("tabu_stuck800") if name == "seed" else (POL / f"{name}.py").read_text()
        code = P.compose(pol)
        chk = P.check_program(code)
        t = time.time()
        res[name] = {"check": chk, **({} if chk else grade(code)), "wall_s": round(time.time() - t, 1)}
        save("step0.json", res)
        print(name, json.dumps({k: (v.get("grade") if isinstance(v, dict) else v) for k, v in res[name].items()}),
              flush=True)
    s = res["seed"]
    for name, r in res.items():
        if name == "seed" or r.get("check"):
            continue
        g = {k: (r[k]["grade"] or 0) - s[k]["grade"] for k in GRADERS}
        r["gain"] = g
        r["known_better"] = all(v > BENCH.noise for v in g.values())
    save("step0.json", res)
    for name, r in res.items():
        print(f"{name:14s} {r.get('official', {}).get('grade')} {r.get('fresh', {}).get('grade')} {r.get('gain')} "
              f"better={r.get('known_better')}")


# ------------------------------------------------------------------------------------------------ the loop context
CFG = LoopConfig(islands=1, children_per_island=5, inspirations=2, fitness="graded", selection="puct", workers=WORKERS,
                 inspiration_mode="summary", directions=True, hook_mode=True, helpers=True, guidance=True,
                 feedback=True, tolerant_diff=True, novelty=0.995, meta_every=2, max_prompt_tokens=3800,
                 substantive=True, seed_programs=(P.seed_program("tabu_stuck800"),))


class _NoProposer:
    def propose(self, prompts):
        raise RuntimeError("not used")


def loop_and_state(directions=None):
    """A Loop on 6.60p12 with the --small-model + --proposal-quality options and a seed-only archive; the seed's grade
    comes from step0.json (no regrading)."""
    prob = problems.get("6.60p12")
    if directions is not None:
        prob.search_directions = tuple(directions)
    loop = Loop(prob, _NoProposer(), CFG)
    s0 = load("step0.json", {})["seed"]["official"]["grade"]
    fake = grading.GradedEvaluation(grading.Score(True, s0, "", {"grade": s0, "cases": []}), None, "full", 0.0, [])
    loop.grader.grade_all = lambda codes, workers=1: [fake for _ in codes]
    st = loop.init()
    loop.grader = grading.Grader(prob, loop.bench)
    return loop, st


def ask(prompts_, temperature=0.7, max_tokens=2048):
    ep = Endpoint("q14", MODEL, URL, max_tokens=max_tokens, concurrency=1, temperatures=(temperature,))
    cl, _ = client_for(ep, temperature)
    return cl.propose(prompts_)


# ------------------------------------------------------------------------------------------------ ideation
IDEATE = ("\n\nINSTEAD of code, answer this: list exactly 5 concrete, different ideas that would most improve this policy's "
          "grade on the benchmark above. For each: one line naming the change, then one or two lines saying exactly "
          "what the code would do differently (which function, which state API, which constants) and why it should "
          "raise the grade. Number them 1-5. No code.")


def ideate(a):
    res = load("ideation.json", {"samples": []})
    loop, st = loop_and_state()
    kids = loop.node_prompt(st, [Child(0, 0, group=g) for g in range(a.n)])
    for i, k in enumerate(kids):
        if i < len(res["samples"]):
            continue
        cut = k.prompt.find("\nWhat the evaluator saw")          # no feedback, guidance, direction or answer format
        base = k.prompt[:cut] if cut > 0 else k.prompt
        prompt = base.rstrip() + IDEATE + f"\n(request id {k.info.get('nonce', i)})"
        wait_for_memory()
        ans = ask([prompt], temperature=0.8, max_tokens=1200)[0]
        res["samples"].append({"i": i, "direction": k.info.get("direction"), "text": ans.text, "tokens": ans.tokens,
                               "seconds": round(ans.seconds, 1)})
        res["prompt_example"] = prompt
        save("ideation.json", res)
        print(f"ideation {i}: {ans.seconds:.0f}s {ans.tokens} tok", flush=True)


# ------------------------------------------------------------------------------------------------ implementation
IDEAS = {
    "early_kick": ("make the ruin fire within the budget", "propose_move",
                   "the stall test uses STUCK = 800 steps, but every benchmark case runs only 800 policy steps, so the "
                   "ruin (dropping KICK..KICK+KICK_EXTRA random points, made tabu) never happens. Make it fire after "
                   "about 120 steps without a new best (or since the last ruin), keeping the rest of the policy"),
    "lns_cluster": ("large-neighbourhood destroy/repair from the best set", "propose_move",
                    "when about 100 steps have passed without a new best (or since the last destroy), go back to the "
                    "best valid set with the move ('reset',); on the next call remove a spatial cluster: a random point "
                    "of S and its nearest neighbours by squared distance of state.coords (6 to 10 points in total, as "
                    "one compound list of ('remove', p) moves), make the removed cells tabu for 40 steps, and let the "
                    "normal growth rebuild"),
    "wide_mb": ("a wider min-blocking sample in the constructor", "grow",
                "grow() scores only SAMPLE = 12 random free cells with state.block_gain before adding the one that "
                "blocks the fewest; score about 40 instead"),
    "tie_gain": ("tie-break least-delta swaps by block_gain", "propose_move",
                 "when several (point, cell) swaps share the least delta, instead of choosing one uniformly at random, "
                 "score up to 4 of the tied swaps by state.block_gain(cell) (plus a random number below 1) and take the "
                 "smallest"),
}


def implement(a):
    res = load("implementation.json", {})
    s0 = load("step0.json", {})
    ideas = a.ideas.split(",") if a.ideas else [k for k in IDEAS if s0.get(k, {}).get("known_better")]
    if not ideas:
        ideas = [max((k for k in IDEAS if k in s0), key=lambda k: sum(s0[k].get("gain", {}).values()))]
    print("ideas:", ideas, flush=True)
    for idea in ideas:
        name, hook, what = IDEAS[idea]
        loop, st = loop_and_state([(name, hook, what)])
        kids = loop.node_prompt(st, [Child(0, 0, group=g) for g in range(a.k)])
        rows = res.setdefault(idea, [])
        for i, k in enumerate(kids):
            if i < len(rows):
                continue
            wait_for_memory()
            ans = ask([k.prompt], temperature=0.7, max_tokens=2048)[0]
            k.code, k.patch, k.reason = loop._extract_hook(ans.text, st.by_id(k.parent).code, k)
            k.answer = ans.text
            loop.node_check(st, [k])
            row = {"i": i, "hook": k.info.get("hook"), "reason": k.reason, "tokens": ans.tokens,
                   "gen_s": round(ans.seconds, 1), "answer": ans.text,
                   "policy": P.program_view(k.code) if k.code else None}
            if not k.reason:
                row["grades"] = grade(k.code)
            rows.append(row)
            if i == 0:
                res.setdefault("_prompts", {})[idea] = k.prompt
            save("implementation.json", res)
            print(idea, i, k.reason or {n: v["grade"] for n, v in row["grades"].items()}, flush=True)


# ------------------------------------------------------------------------------------------------ selection
def selection(a):
    """PUCT on the 14B run's real archive (results/pair14/L14/state.json) with a known-better program inserted as a child
    of the seed (fitness = its official grade). Then G simulated generations: each picked parent gets a child whose grade
    is its parent's plus N(-mu, sd) (mu, sd from the archive's real child-vs-parent gaps); the inserted program's
    lineage share of picks is recorded. Also: its rank and score in the archive at insertion."""
    s0 = load("step0.json", {})
    better = a.program or max((k for k in s0 if k != "seed" and not s0[k].get("check")),
                              key=lambda k: s0[k]["official"]["grade"] or 0)
    gb = s0[better]["official"]["grade"]
    d = json.loads((ROOT / a.state).read_text())
    st = RunState.from_dict(d) if hasattr(RunState, "from_dict") else RunState.load(ROOT / a.state)
    gaps = [p.fitness - st.by_id(p.parent).fitness for p in st.programs
            if p.valid and p.parent is not None and st.by_id(p.parent).valid and p.patch in ("full", "diff")]
    mu = sum(gaps) / len(gaps)
    sd = (sum((g - mu) ** 2 for g in gaps) / len(gaps)) ** 0.5
    seed = next(p for p in st.programs if p.patch == "seed" and p.valid)
    out = {"program": better, "grade": gb, "seed_grade": seed.fitness, "archive_size": len(st.programs),
           "child_gap_mean": mu, "child_gap_sd": sd, "n_gaps": len(gaps), "trials": []}
    k = st.islands * a.children
    for trial in range(a.trials):
        rng = random.Random(trial)
        s = RunState.from_dict(json.loads(json.dumps(d))) if hasattr(RunState, "from_dict") else RunState.load(ROOT / a.state)
        nid = len(s.programs)
        ins = dataclasses.replace(seed, id=nid, parent=seed.id, patch="full", fitness=gb, value=gb,
                                  detail={"inserted": better})
        s.programs.append(ins)
        sc = select.puct_scores(s)
        rank = sorted(sc, key=lambda i: -sc[i]).index(nid)
        picks = []
        for gen in range(a.gens):
            par = select.puct_parents(s, k)
            lin = select.lineage(s, nid)
            picks.append(sum(p.id in lin and p.id != seed.id and not _is_ancestor(s, p.id, nid) for p in par))
            for p in par:
                f = p.fitness + rng.gauss(mu, sd)
                s.programs.append(dataclasses.replace(p, id=len(s.programs), parent=p.id, patch="full", fitness=f,
                                                      value=f, detail={}))
        top = max((p for p in s.programs if p.valid), key=lambda p: p.fitness)
        out["trials"].append({"rank_at_insert": rank, "picks_per_gen": picks, "k": k,
                              "best_in_lineage": top.id in select.lineage(s, nid)})
        save("selection.json", out)
    print(json.dumps({k_: v for k_, v in out.items() if k_ != "trials"}), flush=True)
    for t in out["trials"]:
        print(t, flush=True)


def _is_ancestor(s, a, b):
    x = s.by_id(b).parent
    while x is not None:
        if x == a:
            return True
        x = s.by_id(x).parent
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["step0", "ideate", "implement", "select"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--ideas", default="")
    ap.add_argument("--program", default="")
    ap.add_argument("--state", default="results/pair14/L14/state.json")
    ap.add_argument("--children", type=int, default=4)
    ap.add_argument("--gens", type=int, default=8)
    ap.add_argument("--trials", type=int, default=20)
    a = ap.parse_args()
    {"step0": step0, "ideate": ideate, "implement": implement, "select": selection}[a.stage](a)


if __name__ == "__main__":
    main()
