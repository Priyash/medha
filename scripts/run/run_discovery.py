"""Run the discovery loop on one problem with an open model served by a local vLLM server (or a scripted model on a CPU).

    python scripts/run/run_discovery.py --problem 6.2 --model Qwen/Qwen3-4B --generations 60 --hints --out results/discovery/x
    python scripts/run/run_discovery.py --problem 6.2 --scripted --generations 2 --out /tmp/d      # the pipeline, no GPU
    python scripts/run/run_discovery.py --problem 6.2 --model Qwen/Qwen3-8B --ttrl --group-size 8 ... # test-time RL (session 3)
    python scripts/run/run_discovery.py --problem 6.6 --seed-program problem --control --start-from \
        data/constructions/6.6_medha_lbfgs_m1600.json --promote-k 1 --promote-s 300 --out /tmp/c  # control, from the record
    python scripts/run/run_discovery.py --problem 6.6 --model qwen3:8b --server-url http://127.0.0.1:11434 ...  # Ollama

--server-url (repeatable, one per --model, in order): use an OpenAI-compatible server that is already running (MLX,
Ollama, a remote vLLM) instead of starting vLLM here; the calls still go through the gateway.

Controls (no model): --control reruns the seed program unchanged; --mutation-control runs the seed program with its
tunable constants randomly perturbed (parametric mutation). --promote-k K re-runs the K children of each generation with
the largest gain over their parent for --promote-s seconds (AlphaEvolve's evaluation cascade); --start-from PATH starts
from a construction file (e.g. the current record) instead of the problem's baseline. For a structured-family problem
(6.4bs, 6.4bh, 6.5s), --family-control random proposes families assembled at random from a fixed grammar of building
blocks (medha/discovery/family_control.py), and --family-control parent-mix recombines the families of archive
programs: "does the LLM matter, or would any structured search do?" (binpack, online bin packing heuristics, has its own
grammar of random priority heuristics: problems/bin_packing.py, HeuristicControlProposer). E.g.

    python scripts/run/run_discovery.py --problem 6.4bs --seed-program problem:rich --family-control random \
        --fitness graded --selection puct --islands 2 --children 2 --workers 2 --driver plain --seed 1 \
        --generations 100000 --minutes 90 --out results/ablate64/R

Problem 6.4bg (strategy-genome mode, research/PREREG_64bg.md; problems/signed_search_genome.py): every child is a genome
of the 6.4bp random-strategy grammar in a ```json block, compiled by one compiler. Its no-model arms are --genome-control
uniform (R: genomes drawn uniformly from the grammar) and --genome-control mutate (G: 1-2 genes of the selected parent's
genome resampled); without it the model is the LG arm (--small-model / --proposal-quality options that edit code, i.e.
hook mode, tolerant diffs, helpers and guidance, do not apply to a genome and are switched off). --max-graded K stops a run
at K graded children (PREREG_64bg's K_max = 100), or at --minutes, whichever comes first. E.g.

    python scripts/run/run_discovery.py --problem 6.4bg --seed-program problem --genome-control mutate --fitness graded \
        --selection puct --islands 2 --children 2 --workers 4 --driver plain --max-graded 100 --generations 100000 \
        --seed 31 --out results/search64bg/G-s31

Program grading: --fitness graded scores every program (seeds, children, control children alike) as a search method on
the problem's fixed benchmark (medha/discovery/grading.py: 6.6, 6.2, 6.60p) instead of by one run from the best
construction; --grade-budget-s overrides every case's budget. The best construction (the record track) still updates
from target-instance cases and promotions; report.json gets a "graded" block (seed grade, noise floor, per-generation
mean/max grade, share of children beating their parent's grade, gain over the seed).

Proposal quality (each off by default; --proposal-quality turns on all five with the values below):
--feedback (the parent's evaluator feedback in its prompt), --tolerant-diff [--fuzzy-threshold 0.85] (repair SEARCH/REPLACE
answers that do not apply exactly), --novelty 0.995 (reject near-duplicates before evaluation), --meta-every 2 (lineage
notes in prompts), --max-prompt-tokens 3800 (a prompt budget, about 3300 Qwen3 tokens; inspirations are cut first).
report.json's "proposal_quality" has the A/B metrics for every run, flags on or off.

Small-model options (each off by default; --small-model turns on all five; medha/discovery/loop.py's docstring):
--inspiration-mode summary (earlier programs as one-line idea summaries with scores, never code), --directions (each child
a different search direction, cycled, plus a request id), --hook-mode (the answer rewrites one named function of the
parent, spliced back by name; 6.60p only), --helpers (the engine's safe helpers in the API listing), --guidance (prose
descriptions of substantive edits). They change only prompts and answers: not for --control / --mutation-control. E.g.

    python scripts/run/run_discovery.py --problem 6.60p12 --seed-program problem --model mlx-community/Qwen3-14B-4bit \
        --server-url http://127.0.0.1:8080/v1 --small-model --proposal-quality --fitness graded --selection puct \
        --islands 2 --children 2 --workers 3 --max-tokens 1600 --generations 100000 --minutes 90 --out results/x

Problems 6.60p12 / 6.60p11 (problem 6.60 as a policy search, problems/no_five_sphere_policy.py): the model edits only a
short policy inside a fixed exact engine; with --seed-program problem the seed policy starts the run, and --control /
--mutation-control are the seed-policy-only and constant-jitter arms on the same engine. A certified set that beats the
record is written to data/constructions/6.60_medha_n<N>.json. Their --budget-s defaults to the problem's
default_budget_s (60 s: a policy needs depth; a 10 s run is mostly construction), e.g.

    python scripts/run/run_discovery.py --problem 6.60p12 --seed-program problem --control --workers 4 \
        --budget-s 60 --generations 100000 --minutes 480 --out results/discovery/s-6.60p12-s1      # arm S
    python scripts/run/run_discovery.py --problem 6.60p12 --seed-program problem --model MODEL --server-url URL \
        --proposal-quality --diff-prob 1 --max-tokens 800 --workers 4 \
        --budget-s 60 --generations 100000 --minutes 480 --out results/discovery/l-6.60p12-s1      # arm L

Each --model gets its own vLLM server on this machine (127.0.0.1, OpenAI API). Every LLM call goes through the model
gateway (medha/gateway): the router (--router fixed | rules | bandit) picks the model and temperature before the call,
with failover between servers. The clients are LangChain's ChatOpenAI, and the loop is the LangGraph graph
(medha/discovery/graph.py). Without those packages it falls back to the standard-library client and the plain driver,
which run the same nodes; the report records which ran.

--ttrl (DISCOVERY_PLAN session 3): one vLLM server with LoRA and a LoRA trainer in this process; after each generation one
GRPO step with TTT-Discover's entropic advantage on the groups (--group-size children share a parent and a prompt), and
the server serves the new adapter. --ttrl --no-train is the frozen arm: the same path with the update switched off.

Writes into --out:
  - state.json: every program, saved after each generation (a rerun with the same --out resumes from it);
  - best.json: the best construction;
  - report.json: the record check, the exact certificate, history and cost ledger;
  - vllm-server.log.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.discovery.loop import Loop, LoopConfig  # noqa: E402
from medha.discovery.novelty import near_duplicate_share  # noqa: E402
from medha.discovery.problem import Score  # noqa: E402
from medha.discovery.problems import PROBLEMS, get  # noqa: E402
from medha.discovery.state import RunState  # noqa: E402

SCRIPTED = '''
import numpy as np, time

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    def r(x):
        return 2 * len(x) * np.convolve(x, x).max() / x.sum() ** 2
    cur, t0 = r(a), time.time()
    while time.time() - t0 < budget_s:
        b = np.clip(a + STEP * rng.standard_normal(len(a)), 0, None)
        if b.sum() > 0 and r(b) < cur:
            a, cur = b, r(b)
    return a.tolist()
'''


def seed_programs(problem, spec: str) -> tuple[str, ...]:
    """--seed-program: "" (the identity), "problem" (the problem's default seed) or "problem:VARIANT" (a named variant,
    for problems whose seed_program takes one, e.g. 6.60p*'s "tabu_stuck800", the tabu seed before 19 Dec 2026)."""
    if not spec:
        return ()
    head, _, variant = spec.partition(":")
    if head != "problem":
        sys.exit(f'--seed-program takes "problem" or "problem:VARIANT", not {spec!r}')
    if not variant:
        return (problem.seed_program(),)
    variants = getattr(sys.modules[type(problem).__module__], "SEED_VARIANTS", {})
    if variant not in variants:
        sys.exit(f"problem {problem.key} has no seed variant {variant!r} (variants: {sorted(variants) or 'none'})")
    return (problem.seed_program(variant),)


def variant_problem(problem, spec: str):
    """The problem a --seed-program "problem:VARIANT" run uses: a variant with its own fixed part (6.4bs's "hybrid",
    whose fixed part embeds a base construction) comes with its own problem (for_seed_variant); otherwise the same."""
    variant = spec.partition(":")[2] if spec.startswith("problem:") else ""
    hook = getattr(problem, "for_seed_variant", None)
    return hook(variant) if variant and callable(hook) else problem


def parse_models(specs: list[str]) -> list[tuple[str, str]]:
    """--model "Qwen/Qwen3-4B" or "Qwen/Qwen3-14B@heavy": (hf id, tier). The first model's default tier is fast."""
    out = []
    for i, spec in enumerate(specs):
        model, _, tier = spec.partition("@")
        out.append((model, tier or ("fast" if i == 0 else "heavy")))
    return out


def start_servers(models: list[tuple[str, str]], out: Path, max_model_len: int):
    """One vLLM server per model, placed by the memory planner (16-bit, or NF4 if it must). With two models on a
    two-GPU machine each gets its own GPU, so a model must then fit one GPU. With more GPUs than models (a mixed pool
    on a 4- or 8-GPU flavor: a small fast model plus a large heavy one) the GPUs beyond one a model go to the models in
    order, as tensor-parallel splits (each server sees only its own GPUs)."""
    import torch

    from medha.compute.memory import serving_placement_for
    from medha.core.device import cuda_native_bf16
    from medha.core.rollout_server import RolloutServer

    gpus = torch.cuda.device_count()
    if len(models) > max(1, gpus):
        sys.exit(f"{len(models)} models need {len(models)} GPUs here; this machine has {gpus}")
    servers = []
    spare, first = gpus - len(models), 0          # GPUs beyond one a model; the next model's first GPU
    for i, (model, _) in enumerate(models):
        # discovery only serves the model: 16-bit (or the checkpoint's FP8 / MXFP4) whenever vLLM fits
        p = serving_placement_for(model) if len(models) == 1 or spare <= 0 else serving_placement_for(model, 1 + spare)
        tp = p.vllm_tp if p is not None else 1
        if len(models) > 1 and tp > 1 + max(0, spare):
            sys.exit(f"{model} needs {tp} GPUs, so it cannot share this machine with another model")
        devices = ",".join(str(d) for d in range(first, first + tp))
        spare, first = spare - (tp - 1), first + tp
        quant = "bitsandbytes" if p is not None and p.quantized else None
        native = p is not None and p.weights in ("fp8", "mxfp4")   # vLLM reads the format; no NF4 on top
        step_q = None if native else "bitsandbytes"
        # if vLLM cannot start (most often too little memory left for the KV cache), step down instead of failing the
        # job: NF4 weights at the same context first (prompts of ~4k tokens plus long answers need the context), then a
        # shorter context; each attempt is logged
        attempts = [(quant, max_model_len)] + ([("bitsandbytes", max_model_len)] if quant is None and not native else [])
        attempts.append((step_q, max(4096, max_model_len * 3 // 4)))
        awq = "awq" in model.lower()             # an AWQ checkpoint is already 4-bit: never retry it as bitsandbytes (19 Dec
        if awq:                                    # Kaggle: the 32B-AWQ run failed through that ladder); shorter context and
            attempts = [("awq", max_model_len, False), ("awq", max(4096, max_model_len * 3 // 4), True),   # eager mode instead
                        ("awq", 4096, True)]
        else:
            attempts = [(q, length, False) for q, length in attempts]
        for k, (q, length, eager) in enumerate(attempts):
            srv = RolloutServer(model, port=8011 + i, gpu=devices if len(models) > 1 else None, memory=0.88,
                                max_model_len=length, enable_lora=False, tensor_parallel=tp, quantization=q, enforce_eager=eager,
                                dtype="auto" if cuda_native_bf16() else "half", log=str(out / f"vllm-server-{i}.log"),
                                start_timeout=1500)
            print(f"[discovery] starting vLLM for {model} ({({'bitsandbytes': 'nf4'}.get(q, q)) if q else (p.weights if p else '16bit')}, tp={tp}, eager={eager}, "
                  f"context {length}, port {srv.port})", flush=True)
            try:
                servers.append(srv.start())
                break
            except (RuntimeError, TimeoutError) as e:
                srv.close()
                try:                               # put vLLM's own reason into the job log (it was invisible on Kaggle)
                    tail = Path(srv.log).read_text(errors="replace").splitlines()[-40:]
                    print("[discovery] vLLM log tail:\n  " + "\n  ".join(tail), flush=True)
                except OSError:
                    pass
                if k == len(attempts) - 1:
                    raise
                print(f"[discovery] vLLM did not start ({e}); stepping down", flush=True)
    return servers


def start_ttrl(a, out: Path):
    """The test-time RL proposer: a LoRA-enabled vLLM server (the second GPU when there are two, else 40% of the only one)
    beside a LoRA trainer on the training placement (16-bit, or NF4 QLoRA on T4s), the server started first so vLLM claims
    its share before the trainer loads."""
    import torch

    from medha.compute.memory import placement_for
    from medha.core.backends import HFBackend
    from medha.core.device import cuda_native_bf16
    from medha.core.rl import GRPOTrainer, lora_targets
    from medha.core.rollout_server import RolloutServer, ServerBackend
    from medha.discovery.ttrl import TestTimeRL

    model = a.model[0]
    p = placement_for(model)
    gpus = torch.cuda.device_count()
    if p is not None and p.train_gpus > 1:
        sys.exit("training needs both GPUs here, so the rollout server has no room: use one larger GPU (an A100)")
    gpu, share = ("1", 0.85) if gpus >= 2 else ("0", 0.40)
    srv = RolloutServer(model, gpu=gpu, memory=share, max_model_len=a.max_model_len, max_lora_rank=a.lora_rank,
                        quantization="bitsandbytes" if p is not None and p.quantized else None,
                        dtype="auto" if cuda_native_bf16() else "half", log=str(out / "vllm-server.log"), start_timeout=1500)
    print(f"[ttrl] starting the LoRA rollout server on GPU {gpu} ({share:.0%} of it)", flush=True)
    srv.start()
    hf = HFBackend(model)
    lora = {"r": a.lora_rank, "lora_alpha": 2 * a.lora_rank, "lora_dropout": 0.0, "target_modules": lora_targets(hf.model),
            "task_type": "CAUSAL_LM"}
    trainer = GRPOTrainer(hf.model, hf.tok, lr=a.lr, beta=a.kl, lora=lora, micro=1, max_len=a.max_model_len,
                          advantage="entropic", betas=(0.9, 0.95))
    prop = TestTimeRL(ServerBackend(srv, hf.tok), trainer, out / "live", a.max_tokens, a.temperature,
                      name=model + ("" if a.train else " (frozen)"), train=a.train)
    return srv, prop


def make_gateway(a, models: list[tuple[str, str]], urls: list[str], concurrency: int = 16):
    """The model gateway over the served models, with the chosen router policy."""
    from medha.compute.models import MODELS
    from medha.gateway.gateway import Gateway
    from medha.gateway.registry import Endpoint, Registry
    from medha.gateway.router import Arm, BanditPolicy, FixedPolicy, RulesPolicy

    temps = tuple(float(t) for t in a.temperatures.split(","))
    weight = {m.hf_id: m.compute_b for m in MODELS.values()}
    base = weight.get(models[0][0], 4.0)
    reg = Registry([Endpoint(tier, model, url, tier, round(weight.get(model, base) / base, 2), temps, a.max_tokens,
                             thinking=getattr(a, "thinking", False), concurrency=concurrency)
                    for (model, tier), url in zip(models, urls)])
    first = reg.endpoints[0]
    policy = {"fixed": lambda: FixedPolicy(Arm(first.alias, temps[0])), "rules": lambda: RulesPolicy(reg),
              "bandit": lambda: BanditPolicy(reg, seed=a.seed)}[a.router]()
    return Gateway(reg, policy), policy


def server_urls(urls: list[str], models: list[tuple[str, str]]) -> list[str]:
    """--server-url values, one per --model, as OpenAI base URLs (".../v1" is added when missing)."""
    if len(urls) != len(models):
        sys.exit(f"--server-url pairs with --model: {len(urls)} URLs for {len(models)} models")
    return [u.rstrip("/") if u.rstrip("/").endswith("/v1") else u.rstrip("/") + "/v1" for u in urls]


def run_loop(loop: Loop, state, save_to: Path, driver: str):
    if driver == "graph":
        try:
            from medha.discovery import graph

            return graph.run(loop, state, save_to=save_to), "langgraph"
        except ImportError:
            print("[discovery] langgraph is not installed: the plain driver runs the same nodes", flush=True)
    return loop.run(state, save_to=save_to), "plain"


SMALL_MODEL_PRESET = {"inspiration_mode": "summary", "directions": True, "hook_mode": True, "helpers": True,
                      "guidance": True}
QUALITY_PRESET = {"feedback": True, "tolerant_diff": True, "novelty": 0.995, "meta_every": 2, "max_prompt_tokens": 3800,
                  "substantive": True}


def proposal_quality(problem, st: RunState) -> dict:
    """The proposal-quality A/B metrics, the same for every run (flags on or off): per LLM proposal, how many gave a
    program, were valid, were near-duplicates (novelty.near_duplicate_share; rejected ones count), beat their parent;
    the diff-match paths; and the gain per proposal (best over the start, in fitness units, divided by LLM calls)."""
    kids = [p for p in st.programs if p.patch in ("full", "diff")]
    calls = max(1, st.ledger.llm_calls)
    from medha.discovery.grading import comparable_fitness

    beat = sum(p.valid and p.parent is not None and st.by_id(p.parent).valid
               and p.fitness > comparable_fitness(st.by_id(p.parent)) for p in kids)
    paths: dict = {}
    for p in kids:
        if "diff_match" in p.detail:
            paths[p.detail["diff_match"]] = paths.get(p.detail["diff_match"], 0) + 1
    gain = problem.fitness(Score(True, st.best_value)) - problem.fitness(Score(True, st.start_value)) \
        if st.best_value == st.best_value and st.start_value == st.start_value else float("nan")
    toks = [p.detail["prompt_tokens"] for p in kids if "prompt_tokens" in p.detail]
    return {"llm_calls": st.ledger.llm_calls, "proposals": len(kids),
            "with_program": sum(bool(p.code) for p in kids), "valid": sum(p.valid for p in kids),
            "valid_share": sum(p.valid for p in kids) / calls, "beat_parent": beat, "beat_parent_share": beat / calls,
            "diff_did_not_apply": sum(p.reason.startswith("diff did not apply") for p in kids),
            "diff_match": paths,
            "near_duplicates": near_duplicate_share(st.programs, view=getattr(problem, "program_view", None)),
            "best_gain_over_start": gain, "gain_per_proposal": gain / calls,
            "prompt_tokens": {"max": max(toks), "mean": round(sum(toks) / len(toks))} if toks else None}


def report(problem, st: RunState, a, used: dict, seconds: float) -> dict:
    kids = [p for p in st.programs if p.patch not in ("seed", "migrant", "promoted")]
    promoted = [p for p in st.programs if p.patch == "promoted"]
    rep = {"problem": problem.key, "title": problem.title, "direction": problem.direction, "models": a.model,
           "hints": a.hints, "seed": a.seed, "selection": a.selection, **used, "best_value": st.best_value, "prior_best": problem.prior_best,
           "best_known": problem.best_known, "beats_prior": problem.beats(st.best_value, problem.prior_best),
           "beats_record": problem.beats(st.best_value), "generations": st.generation, "programs": len(kids),
           "valid_share": sum(p.valid for p in kids) / max(1, len(kids)), "ledger": vars(st.ledger),
           "history": st.history, "seconds": round(seconds), "config": {k: v for k, v in vars(a).items()},
           "start_value": st.start_value, "beats_start": problem.beats(st.best_value, st.start_value),
           "promotions": {"runs": len(promoted), "valid": sum(p.valid for p in promoted),
                          "raised_best": sum(problem.better(h["best"], h["best_before_promote"]) for h in st.history
                                             if "best_before_promote" in h)},
           # where the best came from: each ancestor's model, patch kind and gain over its own parent
           "best_program": st.best_program, "best_lineage": st.ancestry(st.best_program),
           "proposal_quality": proposal_quality(problem, st)}
    refined = [p for p in promoted if p.detail.get("refined")]
    if refined or getattr(a, "refine_k", 0):            # hybrid-aware promotion (--refine-k)
        top = min(refined, key=lambda p: (-p.fitness, p.id), default=None)
        rep["refined"] = {"runs": len(refined), "n": getattr(a, "refine_n", None),
                          "iters": getattr(a, "refine_iters", None), "cycles": getattr(a, "refine_cycles", None),
                          "best_refined_value": top.detail["refined_value"] if top else None,
                          "best_refined_program": top.id if top else None,
                          "best_refined_child": top.parent if top else None,
                          "seconds": round(sum(p.eval_seconds for p in refined), 1),
                          "raised_best": sum(problem.better(h["best"], h["best_before_refine"]) for h in st.history
                                             if "best_before_refine" in h)}
    if getattr(a, "fitness", "value") == "graded":
        from medha.discovery import grading

        rep["graded"] = grading.report(st, grading.Benchmark(problem, a.grade_budget_s))
    certify = getattr(sys.modules[type(problem).__module__], "certify", None)
    if certify is not None and st.best_construction is not None:
        try:
            exact = certify(st.best_construction)
            rep["certified"] = {"exact": str(exact), "value": float(exact)}
        except ValueError as e:
            rep["certified"] = {"skipped": str(e)}
    return rep


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--problem", required=True, choices=sorted(PROBLEMS))
    ap.add_argument("--model", action="append", default=None,
                    help='a served model, "hf-id" or "hf-id@heavy"; repeat for a pool (default: Qwen/Qwen3-4B)')
    ap.add_argument("--router", default="fixed", choices=["fixed", "rules", "bandit"],
                    help="how the gateway picks the model before each call")
    ap.add_argument("--temperatures", default="0.8", help="comma-separated: the router's temperature arms")
    ap.add_argument("--scripted", action="store_true", help="a scripted model, no GPU: tests the pipeline only")
    ap.add_argument("--driver", default="graph", choices=["graph", "plain"])
    ap.add_argument("--selection", default="weighted", choices=["weighted", "puct"],
                    help="parent selection: ShinkaEvolve weighted per island, or TTT-Discover PUCT over the archive")
    ap.add_argument("--seed-program", default="", help='"problem": start from the problem\'s seed program (else the identity);'
                    ' "problem:VARIANT": a named seed variant (6.60p*: tabu, tabu_stuck800 (the tabu seed before 19 Dec '
                    '2026), plateau; 6.4bs: simple, rich, spikes, rich_ideas (rich, with prompt notes on the '
                    'structures that worked in earlier runs: data/ideas/6.4b_rich_ideas.json), hybrid (a fixed base '
                    'construction plus a model-designed correction: problem 6.4bh))')
    ap.add_argument("--diff-prob", type=float, default=0.0, help="share of children asked for SEARCH/REPLACE edits")
    ap.add_argument("--control", action="store_true",
                    help="the seed-only control: no model; every child reruns the seed program (needs --seed-program)")
    ap.add_argument("--mutation-control", action="store_true",
                    help="the mutation control: no model; every child is the seed program with perturbed constants")
    ap.add_argument("--family-control", default="", choices=["", "random", "parent-mix"],
                    help="the structured-search control (structured-family problems): no model; every child is a random "
                         "family from a fixed grammar (random) or a recombination of archive families (parent-mix)")
    ap.add_argument("--genome-control", default="", choices=["", "uniform", "mutate"],
                    help="problem 6.4bg's no-model arms: genomes drawn uniformly from the grammar (R) or 1-2 genes of the "
                         "selected parent's genome resampled (G)")
    ap.add_argument("--max-graded", type=int, default=0,
                    help="stop the run at this many graded children (PREREG_64bg's K_max; 0: no cap)")
    ap.add_argument("--mutation-sigma", type=float, default=0.5, help="log-normal scale of a constant's perturbation")
    ap.add_argument("--mutation-rate", type=float, default=0.3, help="chance that each tunable constant is perturbed")
    ap.add_argument("--server-concurrency", type=int, default=1,
                    help="requests in flight at once to a --server-url server (1: a Mac's MLX server crashed with 4)")
    ap.add_argument("--server-url", action="append", default=None,
                    help="an already-running OpenAI-compatible server for the matching --model (repeat, in order)")
    ap.add_argument("--start-from", default="", help="a construction JSON to start from instead of the baseline")
    ap.add_argument("--promote-k", type=int, default=0,
                    help="re-run this many of each generation's best children with the long budget (0: off)")
    ap.add_argument("--promote-s", type=float, default=300.0, help="the promotion budget per child, in seconds")
    ap.add_argument("--refine-k", type=int, default=0,
                    help="hybrid-aware promotion (structured problems with a classical refiner, e.g. 6.4bs): refine "
                         "this many of each generation's best children classically; the refined exact value feeds the "
                         "record track and the refined copies' fitness (0: off)")
    ap.add_argument("--refine-n", type=int, default=1200, help="with --refine-k: the refinement's resolution")
    ap.add_argument("--refine-iters", type=int, default=400, help="with --refine-k: L-BFGS steps at most per stage")
    ap.add_argument("--refine-cycles", type=int, default=60,
                    help="with --refine-k: kick-and-rerun cycles (the budget: ~1.3 s each at n = 1200 on the Mac)")
    ap.add_argument("--patience", type=int, default=0,
                    help="stop after this many generations without a relative gain of --patience-tol (0: off)")
    ap.add_argument("--patience-tol", type=float, default=1e-5)
    ap.add_argument("--generations", type=int, default=10)
    ap.add_argument("--islands", type=int, default=4)
    ap.add_argument("--children", type=int, default=4, help="children per island per generation")
    ap.add_argument("--inspirations", type=int, default=2)
    ap.add_argument("--budget-s", type=float, default=None,
                    help="each program's full search budget (default: the problem's default_budget_s, else 30)")
    ap.add_argument("--smoke-s", type=float, default=2.0)
    ap.add_argument("--workers", type=int, default=0, help="programs evaluated at once (0: the CPU count)")
    ap.add_argument("--hints", action="store_true", help="include the expert hints from the problem's source")
    ap.add_argument("--reset-every", type=int, default=20)
    ap.add_argument("--reflect-every", type=int, default=5)
    ap.add_argument("--max-llm-calls", type=int, default=0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--minutes", type=float, default=0,
                    help="stop starting generations after this many minutes (the bake-off's equal GPU time; 0: none)")
    ap.add_argument("--reserve-min", type=float, default=10, help="minutes kept before MEDHA_DEADLINE for the report")
    ap.add_argument("--ttrl", action="store_true", help="test-time RL: train the model on its own search (session 3)")
    ap.add_argument("--no-train", dest="train", action="store_false", help="with --ttrl: the frozen arm (no update)")
    ap.add_argument("--group-size", type=int, default=1, help="children sharing one parent and prompt (an RL group)")
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--kl", type=float, default=0.1, help="KL penalty to the base (TTT-Discover's lambda)")
    ap.add_argument("--temperature", type=float, default=1.0, help="--ttrl sampling temperature")
    ap.add_argument("--feedback", action="store_true", help="the parent's evaluator feedback in its prompt")
    ap.add_argument("--substantive", action="store_true",
                    help="ask for one named, substantive change (an IDEA: line), not constant tweaks")
    ap.add_argument("--thinking", action="store_true",
                    help="Qwen3 thinking mode on (better reasoning, ~1-3k more tokens an answer; raise --max-tokens)")
    ap.add_argument("--tolerant-diff", action="store_true", help="repair SEARCH/REPLACE answers that do not apply exactly")
    ap.add_argument("--fuzzy-threshold", type=float, default=0.85, help="with --tolerant-diff: least fuzzy similarity")
    ap.add_argument("--novelty", type=float, default=0.0,
                    help="reject a child at least this similar to an archived program, before evaluation (0: off)")
    ap.add_argument("--meta-every", type=int, default=0, help="lineage notes in prompts every N generations (0: off)")
    ap.add_argument("--max-prompt-tokens", type=int, default=0, help="estimated prompt-token budget (0: none)")
    ap.add_argument("--proposal-quality", action="store_true",
                    help="all five proposal-quality options: " + ", ".join(f"{k}={v}" for k, v in QUALITY_PRESET.items()))
    ap.add_argument("--inspiration-mode", default="code", choices=["code", "summary"],
                    help="earlier programs in prompts as code, or as one-line idea summaries with scores (no code)")
    ap.add_argument("--directions", action="store_true",
                    help="each child a different search direction from a fixed list (cycled), plus a request-id line")
    ap.add_argument("--hook-mode", action="store_true",
                    help="the model rewrites one named function of the parent (its direction's), spliced back by name")
    ap.add_argument("--helpers", action="store_true", help="list the engine's safe helper functions in the prompt")
    ap.add_argument("--guidance", action="store_true",
                    help="short prose descriptions of substantive edits that could help (no code) in the prompt")
    ap.add_argument("--small-model", action="store_true",
                    help="all five small-model options: " + ", ".join(f"{k}={v}" for k, v in SMALL_MODEL_PRESET.items()))
    ap.add_argument("--fitness", default="value", choices=["value", "graded"],
                    help="value: one run from the best construction; graded: the grade on the problem's fixed benchmark")
    ap.add_argument("--grade-budget-s", type=float, default=0.0,
                    help="with --fitness graded: every benchmark case's budget in seconds (0: the benchmark's own)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    problem = variant_problem(get(a.problem), a.seed_program)
    if a.budget_s is None:
        a.budget_s = float(getattr(problem, "default_budget_s", 30.0))
    deadline = float(os.environ.get("MEDHA_DEADLINE") or 0)
    deadline = deadline - a.reserve_min * 60 if deadline else 0.0
    if a.minutes:
        deadline = min(deadline or float("inf"), time.time() + a.minutes * 60)
    if a.proposal_quality:              # the preset fills in only what was not given explicitly
        a.feedback = a.tolerant_diff = a.substantive = True
        a.novelty = a.novelty or QUALITY_PRESET["novelty"]
        a.meta_every = a.meta_every or QUALITY_PRESET["meta_every"]
        a.max_prompt_tokens = a.max_prompt_tokens or QUALITY_PRESET["max_prompt_tokens"]
    if a.small_model:
        a.inspiration_mode, a.directions, a.hook_mode, a.helpers, a.guidance = "summary", True, True, True, True
    genome = getattr(problem, "answer_format", "") == "genome"
    if genome:                          # a genome answer: the code-editing options do not apply (switched off, said so)
        off = [n for n in ("hook_mode", "tolerant_diff", "helpers", "guidance") if getattr(a, n)]
        a.hook_mode = a.tolerant_diff = a.helpers = a.guidance = False
        if off:
            print(f"[discovery] {problem.key} answers are genomes: {', '.join(off)} do not apply and are off", flush=True)
        if a.control or a.mutation_control or a.family_control:
            sys.exit(f"{problem.key}'s no-model arms are --genome-control uniform (R) and --genome-control mutate (G)")
    if a.genome_control and not genome:
        sys.exit(f"--genome-control needs a strategy-genome problem (6.4bg), not {problem.key}")
    if a.family_control and not (getattr(problem, "seed_families", None) or hasattr(problem, "control_proposer")):
        sys.exit(f"--family-control needs a structured-family problem (6.4bs, 6.4bh, 6.5s) or binpack, not {problem.key}")
    if sum(map(bool, (a.control, a.mutation_control, a.family_control, a.genome_control))) > 1:
        sys.exit("two different controls given: --control, --mutation-control, --family-control and --genome-control "
                 "exclude each other")
    if (a.control or a.mutation_control or a.family_control) and a.hook_mode:
        sys.exit("--hook-mode / --small-model splice one function of a model's answer: leave them off for the controls")
    if a.refine_k and not getattr(problem, "can_refine", False):
        sys.exit(f"--refine-k needs a structured problem with a classical refiner (6.4bs, 6.4bh), not {problem.key}")
    if a.hook_mode and not hasattr(problem, "editable_hooks"):
        sys.exit(f"--hook-mode / --small-model need a problem with editable hooks (6.60p*), not {problem.key}")
    cfg = LoopConfig(islands=a.islands, children_per_island=a.children, inspirations=a.inspirations,
                     generations=a.generations, budget_s=a.budget_s, smoke_s=a.smoke_s,
                     workers=a.workers or os.cpu_count() or 2, hints=a.hints, reset_every=a.reset_every,
                     reflect_every=a.reflect_every, max_llm_calls=a.max_llm_calls, seed=a.seed,
                     deadline=deadline, selection=a.selection, diff_prob=a.diff_prob, patience=a.patience,
                     patience_tol=a.patience_tol, group_size=a.group_size, start_from=a.start_from,
                     promote_k=a.promote_k, promote_s=a.promote_s, refine_k=a.refine_k, refine_n=a.refine_n,
                     refine_iters=a.refine_iters, refine_cycles=a.refine_cycles, feedback=a.feedback,
                     tolerant_diff=a.tolerant_diff,
                     fuzzy_threshold=a.fuzzy_threshold, novelty=a.novelty, meta_every=a.meta_every,
                     max_prompt_tokens=a.max_prompt_tokens, substantive=a.substantive, fitness=a.fitness,
                     grade_budget_s=a.grade_budget_s, inspiration_mode=a.inspiration_mode, directions=a.directions,
                     hook_mode=a.hook_mode, helpers=a.helpers, guidance=a.guidance, max_graded=a.max_graded,
                     seed_programs=seed_programs(problem, a.seed_program))
    if a.seed_program and not cfg.seed_programs[0]:
        sys.exit(f"problem {problem.key} has no seed program")
    if (a.control or a.mutation_control) and not cfg.seed_programs:
        sys.exit("--control and --mutation-control run the seed program: give --seed-program problem")
    if (a.control or a.mutation_control) and a.novelty:
        sys.exit("--novelty rejects copies and constant-only changes, which is all the controls propose: leave it off")
    if a.fitness == "graded":
        from medha.discovery.grading import supports_grading

        if not supports_grading(problem):
            sys.exit(f"problem {problem.key} has no benchmark()/grade() hooks: --fitness graded is not available")
    a.model = a.model or ["Qwen/Qwen3-4B"]
    models = parse_models(a.model)
    servers, policy, t0 = [], None, time.time()
    try:
        if a.control:
            from medha.discovery.propose import ControlProposer

            proposer, used = ControlProposer(cfg.seed_programs[0]), "control"
        elif a.mutation_control:
            from medha.discovery.propose import MutationProposer

            proposer = MutationProposer(cfg.seed_programs[0], sigma=a.mutation_sigma, rate=a.mutation_rate, seed=a.seed)
            used = "mutation-control"
        elif a.genome_control:
            proposer, used = problem.genome_proposer(a.genome_control, seed=a.seed), f"genome-control-{a.genome_control}"
        elif a.family_control:
            from medha.discovery.family_control import FamilyControlProposer

            make = getattr(problem, "control_proposer", None)      # a problem's own random-structure control (binpack)
            proposer = make(a.family_control, seed=a.seed) if callable(make) else \
                FamilyControlProposer(problem, a.family_control, seed=a.seed)
            used = f"family-control-{a.family_control}"
        elif a.ttrl:
            srv, proposer = start_ttrl(a, out)
            servers, used = [srv], "ttrl" if a.train else "ttrl-frozen"
        elif a.scripted:
            from medha.discovery.propose import ScriptedProposer

            proposer, used = ScriptedProposer([SCRIPTED.replace("STEP", s) for s in ("0.2", "0.05", "0.01")]), "scripted"
        elif a.server_url:
            proposer, policy = make_gateway(a, models, server_urls(a.server_url, models), a.server_concurrency)
            used = "gateway"
        else:
            servers = start_servers(models, out, a.max_model_len)
            proposer, policy = make_gateway(a, models, [srv.base + "/v1" for srv in servers])
            used = "gateway"
        loop = Loop(problem, proposer, cfg)
        state_path = out / "state.json"
        st = RunState.load(state_path) if state_path.exists() else None
        if st is not None:
            print(f"[discovery] resuming at generation {st.generation} from {state_path}", flush=True)
        st, driver = run_loop(loop, st, state_path, a.driver)
        (out / "best.json").write_text(json.dumps(st.best_construction))
        extra = {"proposer": used, "driver": driver}
        if hasattr(proposer, "steps"):
            extra["ttrl_steps"] = proposer.steps
        if hasattr(proposer, "ledger"):
            extra.update(client=proposer.kind, gateway=proposer.ledger(), router=a.router,
                         arms=policy.table() if hasattr(policy, "table") else None)
        rep = report(problem, st, a, extra, time.time() - t0)
        saver = getattr(problem, "save_if_record", None)     # a certified record goes to data/constructions/
        if saver is not None and st.best_construction is not None:
            path = saver(st.best_construction, {"run": str(out), "seed": a.seed, "proposer": used,
                                                "best_program": st.best_program, "models": a.model})
            rep["record_file"] = str(path) if path else None
        (out / "report.json").write_text(json.dumps(rep, indent=1, allow_nan=True))
        print(f"[discovery] best {st.best_value:.6g} (prior {problem.prior_best}, record {problem.best_known}); "
              f"beats prior: {rep['beats_prior']}, beats record: {rep['beats_record']}", flush=True)
    finally:
        for srv in servers:
            srv.close()


if __name__ == "__main__":
    main()
