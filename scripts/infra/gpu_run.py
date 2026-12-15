"""Run a rung on Kaggle's free GPUs, or on Colab with prepaid units if Kaggle cannot take it.

    python scripts/infra/gpu_run.py check  --rung calibrate                       # free: sign-ins, quota, balance, fit
    python scripts/infra/gpu_run.py launch --rung calibrate --max-units 3          # Kaggle first, then Colab
    python scripts/infra/gpu_run.py collect --rung calibrate --run-name NAME       # fetch a Kaggle run that kept running
    python scripts/infra/gpu_run.py collect ... --fallback-colab --max-units 3     # and redo it on Colab if it failed

Credentials come from the environment, as in .github/workflows/gpu-run.yml: KAGGLE_USERNAME with
KAGGLE_API_TOKEN (or KAGGLE_KEY) for Kaggle; GOOGLE_APPLICATION_CREDENTIALS pointing at the file from
COLAB_ADC_JSON for Colab. Results land in gpu-run/out/<run name>/ (results/, logs/, status.json).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tarfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from medha.compute import RUNGS, Calibration, Estimator, ProfileStore, rung  # noqa: E402
from medha.compute.runners import ColabCLI, ColabRunner, KaggleCLI, KaggleRunner, LaunchPlan, launch  # noqa: E402
from medha.compute.runners.colab import RATES  # noqa: E402
from medha.compute.runners.launch import COLAB_FLAVORS, _hours  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "infra/hf/workloads.json"
CALIBRATION = ROOT / "infra/hf/calibration.json"


def estimator() -> Estimator:
    return Estimator(ProfileStore(STORE), Calibration(CALIBRATION))


def kaggle_runner() -> KaggleRunner | None:
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    if not user or not (os.environ.get("KAGGLE_API_TOKEN") or os.environ.get("KAGGLE_KEY")):
        return None
    return KaggleRunner(KaggleCLI(), user)


def colab_runner(gpus: str, min_balance: float) -> ColabRunner | None:
    if not os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        return None
    return ColabRunner(ColabCLI(), gpus=tuple(g.strip().upper() for g in gpus.split(",") if g.strip()),
                       min_balance=min_balance)


def unpack(result: dict, dest: Path) -> None:
    """results.tar.gz into dest/ (status.json, logs/, results/) and the launch record beside it."""
    dest.mkdir(parents=True, exist_ok=True)
    tgz = result.get("results")
    if tgz and Path(tgz).exists():
        with tarfile.open(tgz) as t:
            try:
                t.extractall(dest, filter="data")
            except TypeError:
                t.extractall(dest)
    (dest / "launch.json").write_text(json.dumps({k: v for k, v in result.items() if k != "results"}, indent=1,
                                                 default=str))


def summary(result: dict, rung_name: str, run_name: str) -> str:
    lines = [f"## GPU run `{run_name}` ({rung_name}): **{result['state']}**", ""]
    if result.get("backend"):
        where = result["backend"] + (f" ({result['gpu']})" if result.get("gpu") else "")
        lines.append(f"- Ran on: {where}")
    if result.get("units_used") is not None:
        lines.append(f"- Colab units used: {result['units_used']}")
    st = result.get("status") or {}
    if st.get("gpu"):
        g = st["gpu"]
        lines.append(f"- GPU seen by the job: {g.get('name', 'none')} {g.get('mem_gb', '')} GB, x{g.get('count', 0)}")
    for s in st.get("steps", []):
        what = " ".join(s.get("argv", []))[:110]
        lines.append(f"- `{what}`: " + (s["skipped"] if "skipped" in s else f"exit {s['exit']} in {s['seconds'] // 60} min"))
    if result.get("note"):
        lines.append(f"- {result['note']}")
    for a in result.get("attempts", []):
        lines.append(f"- {a['backend']} not used: {a['result']}")
    return "\n".join(lines) + "\n"


def cmd_check(args):
    r, est = rung(args.rung), estimator()
    plan = LaunchPlan(r, "check", "")
    out = [f"## Can `{r.name}` run on Kaggle or Colab? (free check, nothing started)", ""]
    k = kaggle_runner()
    fits, need, note = _hours(est, plan, "kaggle-t4")
    if k is None:
        out.append("- Kaggle: not set up (secrets KAGGLE_API_TOKEN and KAGGLE_USERNAME)")
    elif not fits:
        out.append(f"- Kaggle: the rung does not fit a T4 ({note})")
    else:
        ok, why = k.ready(need)
        out.append(f"- Kaggle: {'ready' if ok else 'not usable'}: {why}; this rung needs up to ~{need:.1f} GPU h")
    c = colab_runner(args.gpus, args.min_balance)
    if c is None:
        out.append("- Colab: not set up (secret COLAB_ADC_JSON)")
    else:
        _balance, rate = c.cli.usage()
        ok, why = c.ready(args.max_units)
        out.append(f"- Colab: {'ready' if ok else 'not usable'}: {why}" +
                   (f"; account burn rate now {rate}/h" if rate is not None else ""))
        for g in c.gpus:
            fits, need, note = _hours(est, plan, COLAB_FLAVORS.get(g, "colab-a100"))
            out.append(f"  - {g}: " + (f"up to ~{need:.1f} h, ~{need * RATES.get(g, 6.0):.1f} units" if fits
                                       else f"does not fit ({note})"))
    text = "\n".join(out) + "\n"
    print(text)
    if args.summary:
        Path(args.summary).write_text(text)


def cmd_launch(args):
    r = rung(args.rung)
    name = args.run_name or f"{r.name}-{time.strftime('%Y%m%d-%H%M%S')}"
    src = args.source or f"https://codeload.github.com/{args.github_repo}/tar.gz/{args.ref}"
    deadline = float(os.environ.get("GPU_JOB_DEADLINE") or 0)
    plan = LaunchPlan(r, name, src, order=tuple(b.strip() for b in args.order.split(",") if b.strip()),
                      max_units=args.max_units, job_deadline=deadline, workdir=Path(args.workdir),
                      kaggle_start_minutes=args.kaggle_wait, withdraw_queued=args.withdraw_queued)
    result = launch(plan, estimator(), kaggle_runner(), colab_runner(args.gpus, args.min_balance))
    unpack(result, Path(args.workdir) / "out" / name)
    text = summary(result, r.name, name)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text)
    if args.github_output:
        with open(args.github_output, "a") as f:
            f.write(f"run_name={name}\nstate={result['state']}\n")
    sys.exit(0 if result["state"] in ("complete", "running", "queued") else 1)


def cmd_collect(args):
    r = rung(args.rung)
    k = kaggle_runner()
    if k is None:
        sys.exit("Kaggle is not set up (secrets KAGGLE_API_TOKEN and KAGGLE_USERNAME)")
    ref = k.ref(r.name)
    o = k.watch(ref, ("complete", "error", "cancelled"), args.wait_minutes * 60, seen=["running"])
    if o.state in ("running", "queued"):
        result = {"state": o.state, "backend": "kaggle", "ref": ref, "note": "still going; collect again later"}
    else:
        c = k.collect(ref, Path(args.workdir) / "kaggle-out", args.run_name)
        result = {"state": c.state, "backend": "kaggle", "ref": ref, "status": c.status,
                  "results": str(c.results) if c.results else None, "note": c.message}
        if c.state != "complete" and args.fallback_colab:
            src = args.source or f"https://codeload.github.com/{args.github_repo}/tar.gz/{args.ref}"
            plan = LaunchPlan(r, args.run_name, src, order=("colab",), max_units=args.max_units,
                              job_deadline=float(os.environ.get("GPU_JOB_DEADLINE") or 0), workdir=Path(args.workdir))
            result = launch(plan, estimator(), None, colab_runner(args.gpus, args.min_balance))
            result.setdefault("attempts", []).insert(0, {"backend": "kaggle", "result": f"ended {c.state}: {c.message}"})
    unpack(result, Path(args.workdir) / "out" / args.run_name)
    text = summary(result, r.name, args.run_name)
    print(text)
    if args.summary:
        Path(args.summary).write_text(text)
    sys.exit(0 if result["state"] in ("complete", "running", "queued") else 1)


def cmd_withdraw(args):
    """Delete the rung's Kaggle notebook if (and only if) it is Medha's and still queued or running."""
    k = kaggle_runner()
    if k is None:
        sys.exit("Kaggle is not set up (secrets KAGGLE_API_TOKEN and KAGGLE_USERNAME)")
    o = k.withdraw(k.ref(rung(args.rung).name))
    text = f"## Withdraw `{o.ref}`: **{o.state}**\n\n- {o.message}\n"
    print(text)
    if args.summary:
        Path(args.summary).write_text(text)
    sys.exit(0 if o.state in ("cancelled", "refused") else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("check", "launch", "collect", "withdraw"):
        p = sub.add_parser(name)
        p.add_argument("--rung", default="calibrate", choices=sorted(RUNGS))
        p.add_argument("--max-units", type=float, default=3.0, help="Colab cap for this run, in compute units")
        p.add_argument("--gpus", default="T4,L4,A100", help="Colab GPUs to ask for, cheapest first; each one must fit the rung "
                                                            "and cost no more than max_units to be used")
        p.add_argument("--min-balance", type=float, default=20.0,
                       help="Colab units always left for other work (Mochizuki shares the account)")
        p.add_argument("--summary", default=None, help="also write the markdown report here")
        if name not in ("check", "withdraw"):
            p.add_argument("--workdir", default="gpu-run")
            p.add_argument("--github-repo", default=os.environ.get("GITHUB_REPOSITORY", "Priyash/medha"))
            p.add_argument("--ref", default=os.environ.get("GITHUB_SHA", "main"))
            p.add_argument("--source", default=None, help="tarball URL of the code (default: the GitHub ref)")
    sub.choices["launch"].add_argument("--order", default="kaggle,colab")
    sub.choices["launch"].add_argument("--run-name", default=None)
    sub.choices["launch"].add_argument("--github-output", default=os.environ.get("GITHUB_OUTPUT"))
    sub.choices["launch"].add_argument("--kaggle-wait", type=float, default=30,
                                       help="minutes to wait for Kaggle to start a queued run")
    sub.choices["launch"].add_argument("--withdraw-queued", action="store_true",
                                       help="if Kaggle has not started it by then, delete it and go on to Colab")
    sub.choices["collect"].add_argument("--run-name", required=True)
    sub.choices["collect"].add_argument("--wait-minutes", type=float, default=5)
    sub.choices["collect"].add_argument("--fallback-colab", action="store_true")
    args = ap.parse_args()
    {"check": cmd_check, "launch": cmd_launch, "collect": cmd_collect, "withdraw": cmd_withdraw}[args.cmd](args)


if __name__ == "__main__":
    main()
