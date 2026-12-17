"""Kaggle first, Colab if Kaggle cannot take the run.

Order of events for one launch:
  Kaggle  - free. Skipped when the rung does not fit a T4 (16 GB), would outlast one 12-hour session, or the
            week's GPU hours are short. A refused push (the account's 2 GPU sessions are busy, or no quota) or a
            run that fails early (no GPU, install error, a step error) falls through to Colab. A run that is
            still queued when patience runs out is left alone (no fallback: it would start later and do the
            same work twice), unless `withdraw_queued`: then it is deleted first and Colab takes the run. A
            run that is healthy past the watch window is left running; `collect` fetches it later and, if it
            failed after all, can fall back to Colab then.
  Colab   - spends prepaid units, so it starts only if the run is expected to finish within `max_units`
            on the cheapest GPU that fits (otherwise it would stop partway and waste what it spent).
Every step is decided before anything bills; see kaggle.py and colab.py for the guards on each platform.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from ..estimate import Estimator
from ..hardware import FLAVORS, OTHER, flavor
from ..memory import needs_bitsandbytes
from ..plan import Rung
from .colab import RATES, REMOTE_OUT, ColabRunner
from .job import PACKAGES, render
from .kaggle import SESSION_LIMIT_H, TERMINAL, KaggleRunner

# every GPU flavor a runner can price: HF Jobs (FLAVORS) and Kaggle / Colab (OTHER). Until 15 Dec this was FLAVORS alone,
# so the Kaggle and Colab flavors were filtered out and an NF4 run never installed bitsandbytes
FLAVOR_IDS = set(FLAVORS) | set(OTHER)

KAGGLE_OUT = "/kaggle/working/medha-out"
COLAB_FLAVORS = {"T4": "colab-t4", "L4": "colab-l4", "A100": "colab-a100"}


@dataclass
class LaunchPlan:
    rung: Rung
    run_name: str
    src: str                                   # tarball of the exact commit
    order: tuple[str, ...] = ("kaggle", "colab")
    max_units: float = 3.0                     # Colab cap for this run
    job_deadline: float = 0.0                  # epoch seconds the watching GitHub job must be done by
    kaggle_start_minutes: float = 30           # patience for a queued Kaggle run to start
    kaggle_watch_minutes: float = 10           # how long a started Kaggle run is watched for an early failure
    withdraw_queued: bool = False              # never started within patience: delete it and go on to Colab
    workdir: Path = field(default_factory=lambda: Path("gpu-run"))


DEADLINE_AWARE = ("selfplay", "census", "discovery")   # step kinds whose work is split so an overrun loses only the last part
EXPECTED_MARGIN = 1.3


def _hours(est: Estimator, plan: LaunchPlan, flavor_id: str) -> tuple[bool, float, str]:
    """(fits, hours incl. setup, note) for the rung on one GPU type: the pessimistic hours, or for a rung of
    deadline-aware steps only (they stop at their deadline and still save what they have) the expected hours
    times EXPECTED_MARGIN (a 12 Dec run took 0.92 of its expected time and 0.45 of its pessimistic time; the
    15 Dec self-play arm 0.27 of its pessimistic time)."""
    e = est.estimate(plan.rung, flavor(flavor_id))
    if not e.fits:
        return False, 0.0, e.fit_note
    if plan.rung.steps and all(s.kind in DEADLINE_AWARE for s in plan.rung.steps):
        return True, e.hours("expected") * EXPECTED_MARGIN, e.fit_note
    return True, e.hours("pessimistic"), e.fit_note


def _no_colab_gpu(est: Estimator, plan: LaunchPlan, asked: tuple, why_not: dict, packages: list) -> str:
    """Why no Colab GPU could take the run, GPU by GPU, and which GPU not asked for would (and what to set to use it)."""
    over_cap = any("over the cap" in w for w in why_not.values())
    head = ("expected to need more units than the cap on every GPU that fits it: not started, so nothing is spent on "
            "a run that cannot finish" if over_cap else "the rung fits none of the Colab GPUs asked for")
    detail = "; ".join(f"{g}: {w}" for g, w in why_not.items())
    hints = []
    for g, fid in COLAB_FLAVORS.items():
        if g in asked:
            continue
        fits, need, _ = _hours(est, plan, fid)
        if not fits:
            continue
        cost = need * RATES.get(g, 6.0)
        if cost <= plan.max_units:
            hints.append(f"{g} would fit (~{need:.1f} h, ~{cost:.1f} units): launch with gpus={','.join([*asked, g])}")
        else:
            hints.append(f"{g} would fit but needs ~{cost:.1f} units, over the cap of {plan.max_units:g}: raise max_units "
                         f"and set gpus={','.join([*asked, g])}")
    return f"{head} ({detail})" + (". " + "; ".join(hints) if hints else "")


def launch(plan: LaunchPlan, est: Estimator, kaggle: KaggleRunner | None, colab: ColabRunner | None,
           log=print, clock=time.time) -> dict:
    plan.workdir.mkdir(parents=True, exist_ok=True)
    steps = [s.argv() for s in plan.rung.steps]
    # vLLM: the census's sampling, and self-play's batched judge and rollout server (14 Dec: self-play was missing here,
    # so the first canary's judge could not import vllm)
    packages = PACKAGES + (["vllm"] if any(s.kind in ("selfplay", "census", "discovery")
                                           for s in plan.rung.steps) else [])
    # the discovery loop: LangGraph and LangChain over the local vLLM server (from public PyPI on the GPU machine)
    if any(s.kind == "discovery" for s in plan.rung.steps):
        packages += ["numpy", "langgraph", "langchain-core", "langchain-openai"]
    # NF4 (QLoRA) placements need bitsandbytes for training, the judge and vLLM alike (compute.memory)
    if needs_bitsandbytes(plan.rung, [flavor(f) for f in ("kaggle-t4", *COLAB_FLAVORS.values())
                                      if f in FLAVOR_IDS]):
        packages = packages + ["bitsandbytes>=0.45"]
    attempts: list[dict] = []

    def tried(backend: str, why: str):
        attempts.append({"backend": backend, "result": why})
        log(f"{backend}: {why}")

    for backend in plan.order:
        if backend == "kaggle":
            if kaggle is None:
                tried("kaggle", "not set up (secrets KAGGLE_API_TOKEN and KAGGLE_USERNAME)")
                continue
            fits, need, note = _hours(est, plan, "kaggle-t4")
            if not fits:
                tried("kaggle", f"does not fit a Kaggle T4: {note}")
                continue
            ok, why = kaggle.ready(need)
            if not ok:
                tried("kaggle", why)
                continue
            timeout_s = int(min(SESSION_LIMIT_H - 0.25, max(1.0, need * 1.3)) * 3600)
            script = render(run_name=plan.run_name, rung=plan.rung.name, platform="kaggle", src=plan.src,
                            steps=steps, out=KAGGLE_OUT, deadline=clock() + timeout_s - 600, packages=packages,
                            budget_s=timeout_s - 600)    # counted from the start: the queue can take hours
            o = kaggle.submit(plan.rung.name, script, timeout_s, plan.workdir)
            if o.state == "refused":
                tried("kaggle", o.message)
                continue
            o = kaggle.watch(o.ref, ("running", *TERMINAL), plan.kaggle_start_minutes * 60)
            if o.state == "running":
                o = kaggle.watch(o.ref, TERMINAL, plan.kaggle_watch_minutes * 60, seen=o.seen)
                if o.state == "running":
                    return {"state": "running", "backend": "kaggle", "ref": o.ref, "attempts": attempts,
                            "note": f"healthy after {plan.kaggle_watch_minutes:.0f} min; collect it when it ends"}
            if o.state not in TERMINAL:
                if plan.withdraw_queued and o.state == "queued" and "colab" in plan.order:
                    w = kaggle.withdraw(o.ref)
                    if w.state == "cancelled":
                        tried("kaggle", f"no GPU within {plan.kaggle_start_minutes:.0f} min: withdrawn so the run "
                                        "is not done twice")
                        continue
                    tried("kaggle", f"could not withdraw the queued run ({w.message}); not starting Colab as well")
                return {"state": o.state, "backend": "kaggle", "ref": o.ref, "attempts": attempts,
                        "note": "not started yet; left queued rather than doing the same work twice on Colab"}
            c = kaggle.collect(o.ref, plan.workdir / "kaggle-out", plan.run_name)
            if c.state == "complete":
                return {"state": "complete", "backend": "kaggle", "ref": o.ref, "status": c.status,
                        "results": str(c.results) if c.results else None, "attempts": attempts}
            tried("kaggle", f"run ended {o.state}: {c.message or 'no output'}")
            continue
        if backend == "colab":
            if colab is None:
                tried("colab", "not set up (secret COLAB_ADC_JSON)")
                continue
            # every candidate GPU is checked on its own: whether the rung fits it, what it would cost against the cap, and
            # whether it outlasts the job watching it. The runner takes the first GPU Colab grants, so a GPU left in the
            # list must be one this run could finish on (14 Dec: with the cap checked only for the cheapest GPU, a run
            # that fell through to an A100 would have been cut off after max_units / 6 hours)
            usable, why_not = [], {}
            for g in colab.gpus:
                if "vllm" in packages and g == "T4" and len(colab.gpus) > 1:
                    why_not[g] = "skipped: vLLM in fp16 on a T4 is unproven, and a Kaggle T4 already failed this way"
                    continue
                fits, need, note = _hours(est, plan, COLAB_FLAVORS.get(g, "colab-a100"))
                if not fits:
                    why_not[g] = f"does not fit ({note.split(';')[0]})"
                    continue
                cost = need * RATES.get(g, 6.0)
                if cost > plan.max_units:
                    why_not[g] = (f"expected to need up to {cost:.1f} units (~{need:.1f} h), over the cap of "
                                  f"{plan.max_units:g}")
                    continue
                if plan.job_deadline and clock() + need * 3600 > plan.job_deadline:
                    why_not[g] = f"~{need:.1f} h would outlast the GitHub job watching it"
                    continue
                usable.append((g, need))
            if not usable:
                tried("colab", _no_colab_gpu(est, plan, colab.gpus, why_not, packages))
                continue
            ok, why = colab.ready(plan.max_units)
            if not ok:
                tried("colab", why)
                continue
            runner = ColabRunner(colab.cli, gpus=tuple(g for g, _ in usable), min_balance=colab.min_balance,
                                 request_timeout_s=colab.request_timeout_s, clock=colab.clock, log=colab.log,
                                 busy_waits=colab.busy_waits, sleep=colab.sleep)

            def make_script(deadline: float) -> str:
                return render(run_name=plan.run_name, rung=plan.rung.name, platform="colab", src=plan.src,
                              steps=steps, out=REMOTE_OUT, deadline=deadline, packages=packages)

            o = runner.run(f"medha-{plan.run_name}", make_script, plan.max_units,
                           plan.job_deadline or clock() + 5.5 * 3600, plan.workdir)
            result = {"backend": "colab", "gpu": o.gpu, "units_used": o.units_used, "status": o.status,
                      "results": str(o.results) if o.results else None, "attempts": attempts}
            if o.state == "complete":
                return {"state": "complete", **result}
            tried("colab", f"{o.state}: {o.message}")
            if o.results:
                return {"state": "partial", **result}
            continue
        tried(backend, "unknown backend")
    return {"state": "failed", "attempts": attempts}


__all__ = ["COLAB_FLAVORS", "KAGGLE_OUT", "LaunchPlan", "launch"]
