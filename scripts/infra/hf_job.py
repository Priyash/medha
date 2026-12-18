"""Run a rung on Hugging Face Jobs (paid GPUs), with the cost computed before any money is spent.

    python scripts/infra/hf_job.py estimate --rung discovery2-6.2-qwen3-8b-s1           # price a rung on every flavor that fits
    python scripts/infra/hf_job.py estimate --rung discovery2-6.2-qwen3-8b-s1 --flavor a100-large --max-usd 12
    python scripts/infra/hf_job.py compare --rung discovery2-6.2-qwen3-8b-s1            # HF Jobs vs RunPod, Vast, Thunder, Colab, Kaggle, Mac
    python scripts/infra/hf_job.py large                                                # large models: cheapest flavor, proposals/h, $ (docs/GPU_ON_HF_JOBS.md)
    python scripts/infra/hf_job.py check --rung discovery2-6.2-qwen3-8b-s1 --flavor a100-large                   # free: token, Jobs access, model ids
    python scripts/infra/hf_job.py launch --rung discovery2-6.2-qwen3-8b-s1 --flavor a100-large --max-usd 12      # needs HF_TOKEN (write)
    python scripts/infra/hf_job.py status --run-name NAME
    python scripts/infra/hf_job.py collect --run-name NAME --out results/gpu
    python scripts/infra/hf_job.py cancel --run-name NAME
    python scripts/infra/hf_job.py execute --rung discovery2-6.2-qwen3-8b-s1 --run-name NAME --results-repo USER/medha-results   # inside the Job

Results travel through a private HF dataset repo (default <your user>/medha-results), uploaded after every
step, so a timeout or crash keeps everything finished so far. The Job timeout is capped by --max-usd, so the
bill cannot exceed the budget even if a run hangs.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compute.estimate import money  # noqa: E402
from medha.compute import FLAVORS, OTHER, RUNGS, Estimator, flavor, model, rung  # noqa: E402
from medha.compute.hardware import UNVERIFIED  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
IMAGE = "pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel"


def estimator() -> Estimator:
    return Estimator()


# ------------------------------------------------------------------ cost
def cmd_estimate(args):
    r, est = rung(args.rung), estimator()
    if args.flavor in UNVERIFIED:
        print(f"WARNING: {args.flavor}'s price ({UNVERIFIED[args.flavor].note}) is not verified: run `check --flavor "
              f"{args.flavor}` for the live price before trusting this estimate.")
    flavors = [flavor(args.flavor)] if args.flavor else [f for f in FLAVORS.values() if f.gpus == 1]
    results, out = [], []
    for g in flavors:
        e = est.estimate(r, g)
        results.append(e)
        if args.flavor or e.fits:
            out.append(e.markdown())
    fitting = sorted((e for e in results if e.fits), key=lambda e: e.usd("expected"))
    table = [f"## {r.name}: {r.note}\n", "| Flavor | GPU | $/h | Hours (opt / exp / pess) | Cost (opt / exp / pess) |",
             "| --- | --- | --- | --- | --- |"]
    table += [f"| `{e.flavor.id}` | {e.flavor.gpu} | {e.flavor.usd_per_hour:.2f} | "
              f"{e.hours('optimistic'):.1f} / {e.hours('expected'):.1f} / {e.hours('pessimistic'):.1f} | "
              f"{money(e.usd('optimistic'))} / {money(e.usd('expected'))} / {money(e.usd('pessimistic'))} |" for e in fitting]
    text = "\n".join(table) + "\n\n" + ("\n".join(out) if args.flavor or args.detail else "")
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text)
    if args.flavor:
        e = results[0]
        summary = e.summary() | {"timeout_hours": e.timeout_hours(args.max_usd)}
        if args.json:
            Path(args.json).write_text(json.dumps(summary, indent=1))
        if not e.fits:
            sys.exit(f"{r.name} does not fit on {e.flavor.id}: {e.fit_note}")
        if args.max_usd is not None and e.usd("expected") > args.max_usd:
            sys.exit(f"expected cost ${e.usd('expected'):.0f} exceeds --max-usd {args.max_usd}: raise the budget or pick "
                     f"a cheaper flavor/rung")
        if args.max_usd is not None and e.usd("pessimistic") > args.max_usd:
            print(f"WARNING: the pessimistic cost ${e.usd('pessimistic'):.0f} exceeds the budget; the Job timeout "
                  f"({summary['timeout_hours']} h) will stop it at ${args.max_usd:.0f} with partial results uploaded.")


def cmd_compare(args):
    """The same counted work priced everywhere it could run, cheapest expected first."""
    r, est = rung(args.rung), estimator()
    rows = []
    for g in [f for f in FLAVORS.values() if f.gpus == 1] + list(OTHER.values()):
        e = est.estimate(r, g)
        if e.fits:
            rows.append(e)
    rows.sort(key=lambda e: (e.usd("expected"), e.hours("expected")))
    lines = [f"## {r.name}: where to run it\n", "| Where | GPU | $/h | Guaranteed | Hours (exp) | Cost (opt / exp / pess) | Notes |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for e in rows:
        g, h = e.flavor, e.hours("expected")
        extra = [g.note] if g.note else []
        if g.provider.startswith("Kaggle"):
            extra.append(f"~{h / 30:.1f} weeks of quota")
        if g.session_hours:
            extra.append(f"needs {max(1, round(h / g.session_hours + 0.49))} sessions of <= {g.session_hours:.0f} h")
        if e.fit_note:
            extra.append(e.fit_note)
        lines.append(f"| {g.provider} `{g.id}` | {g.gpu} | {g.usd_per_hour:.2f} | {'yes' if g.guaranteed else 'no'} | "
                     f"{h:.0f} | {money(e.usd('optimistic'))} / {money(e.usd('expected'))} / {money(e.usd('pessimistic'))} | "
                     f"{'; '.join(extra)} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text)


def cmd_large(args):
    """The large-model table: each model's cheapest HF flavor at its own precision (and the cheapest H200 one),
    proposals an hour for a short-answer and an edit arm, a 3-hour arm's bill; then where test-time RL fits."""
    from medha.compute.estimate import ARMS, large_model_table, ttrl_table
    from medha.compute.models import LARGE

    keys = args.models.split(",") if args.models else LARGE
    reasoning = {k: args.reasoning_tokens for k in keys} if args.reasoning_tokens else None
    text = ("Arms: " + "; ".join(f"{k}: {v[2]}" for k, v in ARMS.items()) + "\n\n" + large_model_table(keys, reasoning)
            + "\nTest-time RL (LoRA between generations; start_ttrl trains on one GPU beside a rollout server):\n\n"
            + ttrl_table(keys))
    print(text)
    if args.markdown:
        Path(args.markdown).write_text(text)


# ------------------------------------------------------------------ jobs
def _api():
    from huggingface_hub import HfApi

    token = os.environ.get("HF_TOKEN")
    if not token:
        sys.exit("HF_TOKEN is not set")
    return HfApi(token=token), token


def _repo(api, args) -> str:
    return args.results_repo or f"{api.whoami()['name']}/medha-results"


def cmd_launch(args):
    api, token = _api()
    r, g = rung(args.rung), flavor(args.flavor)
    e = estimator().estimate(r, g)
    if not e.fits:
        sys.exit(f"{r.name} does not fit on {g.id}: {e.fit_note}")
    if e.usd("expected") > args.max_usd:
        sys.exit(f"expected ${e.usd('expected'):.0f} > budget ${args.max_usd:.0f}")
    for key in r.models():   # pre-flight: a wrong or gated repo id must fail here, not after paid startup
        try:
            api.model_info(model(key).hf_id)
        except Exception as err:
            sys.exit(f"cannot access {model(key).hf_id} with this token ({type(err).__name__}): fix the id in "
                     f"medha/compute/models.py and medha/cortex/pretrained/registry.py, or accept its licence")
    repo = _repo(api, args)
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    name = args.run_name or f"{r.name}-{g.id}-{time.strftime('%Y%m%d-%H%M%S')}"
    src = args.source or f"https://codeload.github.com/{args.github_repo}/tar.gz/{args.ref}"
    # every live step kind needs the GPU extra (vLLM, peft, bitsandbytes); discovery also needs LangGraph and LangChain.
    # Until 17 Dec this listed retired kinds (gate, cac, selfteach), so a discovery job got no vLLM at all.
    kinds = {s.kind for s in r.steps}
    extras = "models,dev" + (",gpu" if kinds & {"selfplay", "discovery"} else "") + \
        (",discovery" if "discovery" in kinds else "")
    boot = boot_command(src, extras, r.name, name, repo)
    timeout_h = e.timeout_hours(args.max_usd)
    job = api.run_job(image=args.image, command=["bash", "-c", boot], flavor=g.id, timeout=f"{int(timeout_h * 60)}m",
                      secrets={"HF_TOKEN": token}, env={"PYTHONUNBUFFERED": "1", "MEDHA_FLAVOR": g.id},
                      name=f"medha-{name}"[:60], labels={"project": "medha", "rung": r.name})
    meta = {"run_name": name, "job_id": job.id, "url": getattr(job, "url", None), "rung": r.name, "flavor": g.id,
            "timeout_hours": timeout_h, "max_usd": args.max_usd, "source": src, "estimate": e.summary(),
            "launched": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    api.upload_file(path_or_fileobj=json.dumps(meta, indent=1).encode(), path_in_repo=f"runs/{name}/job.json",
                    repo_id=repo, repo_type="dataset", commit_message=f"launch {name}")
    print(json.dumps(meta, indent=1))
    if args.github_output:
        with open(args.github_output, "a") as f:
            f.write(f"run_name={name}\njob_id={job.id}\n")


def boot_command(src: str, extras: str, rung_name: str, run_name: str, repo: str) -> str:
    """Shell run inside the Job: fetch the exact commit, install, execute the rung (no git needed)."""
    fetch = shlex.quote(f"import urllib.request; urllib.request.urlretrieve({src!r}, 'src.tgz')")
    return (f"set -e; mkdir -p /work && cd /work && python -c {fetch} "
            f"&& mkdir src && tar xzf src.tgz -C src --strip-components 1 && cd src "
            f"&& pip install -q -e '.[{extras}]' peft accelerate "
            f"&& python scripts/infra/hf_job.py execute --rung {shlex.quote(rung_name)} --run-name {shlex.quote(run_name)} "
            f"--results-repo {shlex.quote(repo)}")


def cmd_check(args):
    """Free pre-flight: the token works, Jobs are reachable, every model of the rung is accessible."""
    api, _ = _api()
    me = api.whoami()
    print(f"token ok: user {me['name']} (token role: {me.get('auth', {}).get('accessToken', {}).get('role', '?')})")
    hw = {h.name: h for h in api.list_jobs_hardware()}
    print(f"jobs hardware reachable: {len(hw)} flavors" + (f"; {args.flavor} listed" if args.flavor in hw else ""))
    if args.flavor and args.flavor in hw:
        print(f"live price {args.flavor}: {getattr(hw[args.flavor], 'unit_cost_usd', '?')} per {getattr(hw[args.flavor], 'unit_label', '?')}")
    bad = []
    for key in rung(args.rung).models():
        try:
            api.model_info(model(key).hf_id)
            print(f"model ok: {model(key).hf_id}")
        except Exception as err:
            bad.append(f"{model(key).hf_id}: {type(err).__name__}")
    if bad:
        sys.exit("cannot access: " + "; ".join(bad))


def _meta(api, repo, name) -> dict:
    from huggingface_hub import hf_hub_download

    return json.loads(Path(hf_hub_download(repo, f"runs/{name}/job.json", repo_type="dataset",
                                           token=api.token)).read_text())


def cmd_status(args):
    api, _ = _api()
    meta = _meta(api, _repo(api, args), args.run_name)
    job = api.inspect_job(job_id=meta["job_id"])
    print(json.dumps({"run_name": args.run_name, "job_id": job.id, "stage": str(job.status.stage),
                      "message": job.status.message, "url": getattr(job, "url", None)}, indent=1, default=str))
    if args.logs:
        for line in list(api.fetch_job_logs(job_id=job.id))[-args.logs:]:
            print(line)


def cmd_cancel(args):
    api, _ = _api()
    meta = _meta(api, _repo(api, args), args.run_name)
    api.cancel_job(job_id=meta["job_id"])
    print(f"cancelled {meta['job_id']}")


def cmd_collect(args):
    from huggingface_hub import snapshot_download

    api, _ = _api()
    repo = _repo(api, args)
    path = snapshot_download(repo, repo_type="dataset", allow_patterns=[f"runs/{args.run_name}/**"], token=api.token,
                             local_dir=args.out)
    print(f"downloaded runs/{args.run_name} to {path}")


# ------------------------------------------------------------------ inside the Job
def cmd_execute(args):
    api, _ = _api()
    r, name, repo = rung(args.rung), args.run_name, args.results_repo
    log_dir = Path("results/logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    status = {"rung": r.name, "run_name": name, "flavor": os.environ.get("MEDHA_FLAVOR"), "steps": []}

    def upload(msg):
        Path("results/status.json").write_text(json.dumps(status, indent=1))
        for attempt in range(3):
            try:
                api.upload_folder(repo_id=repo, repo_type="dataset", folder_path="results",
                                  path_in_repo=f"runs/{name}/results", commit_message=msg)
                return
            except Exception as err:  # transient Hub errors must not kill a paid run
                print(f"upload failed ({err}); retry {attempt + 1}", flush=True)
                time.sleep(20)

    failed = False
    for i, step in enumerate(r.steps):
        argv, t0 = step.argv(), time.time()
        print(f"== step {i + 1}/{len(r.steps)}: {' '.join(argv)}", flush=True)
        with open(log_dir / f"step{i + 1:02d}.log", "w") as log:
            proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                print(line, end="", flush=True)
                log.write(line)
            code = proc.wait()
        status["steps"].append({"argv": argv, "exit": code, "seconds": round(time.time() - t0)})
        upload(f"{name}: step {i + 1} exit {code}")
        if code != 0:
            failed = True
            break
    status["finished"] = not failed
    upload(f"{name}: {'done' if not failed else 'failed'}")
    sys.exit(1 if failed else 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("estimate")
    p.add_argument("--rung", default="discovery2-6.2-qwen3-8b-s1", choices=sorted(RUNGS))
    p.add_argument("--flavor", choices=sorted(FLAVORS) + sorted(UNVERIFIED),
                   help="HF Jobs flavor (h200x4, h200x8, a100x8: price unverified)")
    p.add_argument("--max-usd", type=float)
    p.add_argument("--detail", action="store_true", help="per-step tables for every fitting flavor")
    p.add_argument("--markdown")
    p.add_argument("--json")
    p = sub.add_parser("large")
    p.add_argument("--models", default="", help="comma-separated model keys (default: compute.models.LARGE)")
    p.add_argument("--reasoning-tokens", type=int, default=0,
                   help="tokens each answer spends reasoning first (gpt-oss and R1 always reason)")
    p.add_argument("--markdown")
    p = sub.add_parser("compare")
    p.add_argument("--rung", default="discovery2-6.2-qwen3-8b-s1", choices=sorted(RUNGS))
    p.add_argument("--markdown")
    p = sub.add_parser("check")
    p.add_argument("--rung", default="discovery2-6.2-qwen3-8b-s1", choices=sorted(RUNGS))
    p.add_argument("--flavor", default=None)
    for nm in ("launch", "status", "cancel", "collect", "execute"):
        p = sub.add_parser(nm)
        p.add_argument("--results-repo", default=None)
        if nm in ("launch", "execute"):
            p.add_argument("--rung", required=True, choices=sorted(RUNGS))
        p.add_argument("--run-name", required=nm != "launch")
    lp = sub.choices["launch"]
    lp.add_argument("--flavor", required=True, choices=sorted(FLAVORS))
    lp.add_argument("--max-usd", type=float, required=True)
    lp.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", "Priyash/medha"))
    lp.add_argument("--ref", default=os.environ.get("GITHUB_SHA", "main"))
    lp.add_argument("--source", default=None, help="tarball URL of the code (default: the GitHub ref)")
    lp.add_argument("--image", default=IMAGE)
    lp.add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    sub.choices["status"].add_argument("--logs", type=int, default=0, help="also print the last N log lines")
    sub.choices["collect"].add_argument("--out", default="results/gpu")
    args = ap.parse_args()
    globals()[f"cmd_{args.cmd}"](args)


if __name__ == "__main__":
    main()
