"""Self-play with a verifier: the model proposes tasks, solves them, and its weights change inside the loop (14 Dec).

research/FRONTIER_REVIEW.md items 3-5 in one loop. The symbolic library abstracts only what it has solved, and two routes
(miners, templates) stopped at structure beyond the frontier (research/UNBOUNDED.md 20b); a pretrained model already
carries structure from outside the frontier, so here the learning goes into its weights, every step, from:

  supply     the world's tasks at the frontier band (pass rate between lo and hi, as the CAC curriculum picks depths)
             + tasks the model proposes itself (proposer.TaskProposer), kept if new and learnable (proposer.py)
  signal     the sandbox's graded verdict on every answer (no model judges)
  learner    GRPO (rl.GRPOTrainer) or, as the matched control, rejection-sampling fine-tuning on the same rollouts
             (only answers that pass every case, advantage 1, no group baseline: expert iteration / ReST)
  proposer   optionally trained too (Absolute Zero): each proposal's reward is 1 - pass rate when 0 < rate < 1
  yardstick  a held-out set frozen before round 1 (fresh world tasks) and, if given, an external benchmark
             (benchmarks.list_function_tasks), scored with no library and no search at fixed rounds

Each round refills the task pool once, then takes `steps` on-policy updates, each on fresh rollouts of a batch drawn from
the pool and the world. A pool task leaves once the policy solves it too often (rate > hi). Everything a round does and
spends is in its record, so arms can be compared at matched compute.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, field

from ..tasks.dsl import Task, TaskGenerator, run_steps
from ..tasks.library import Library, solution_source
from .proposer import (PROBES, LibraryProposer, NoveltyFilter, TaskProposer, fingerprint, learnable, measure,
                       proposer_reward, task_from_program)


@dataclass
class SelfPlayConfig:
    rounds: int = 8
    steps: int = 4                 # on-policy updates per round
    batch_world: int = 4           # world tasks per update
    batch_proposed: int = 4        # proposed tasks per update (0 when the proposer is off)
    g: int = 8                     # answers per task (the GRPO group, and the pass-rate sample)
    proposals: int = 24            # proposals asked per round
    proposals_per_prompt: int = 4  # answers per proposer prompt (each prompt gets its own anchors / references)
    pool_max: int = 32
    lo: float = 0.1
    hi: float = 0.6
    proposer: str = "llm"          # "llm" (the model itself) | "library" (the control) | "none"
    train_proposer: bool = False   # Absolute Zero: a GRPO step on the proposer's own answers
    learner: str = "grpo"          # "grpo" | "sft" (rejection-sampling fine-tuning on the same rollouts)
    lr: float = 1e-5
    beta: float = 0.04
    eval_rounds: tuple = (0, -1)   # when the yardstick is scored: 0 before any update, n after n rounds, -1 after the last
    eval_k: int = 4
    world_grow: int = 2            # routines the growing world adds per round
    anchor: bool = False           # STP: proposals are stepping stones towards world tasks the policy still fails
    # collapse alarm (amended 14 Dec, before any study data): stop after `collapse_run` updates in a row whose entropy is
    # below `collapse_ratio` of the median of the first 5 updates. A fixed floor (0.02 nats) sat next to the canary's
    # starting entropy (0.05-0.10), so ordinary RL sharpening would have stopped healthy runs.
    collapse_ratio: float = 0.1
    collapse_run: int = 5
    min_entropy: float = 0.0       # an absolute floor as well (0: none)
    dead_run: int = 40             # stop after this many updates in a row with no informative group at all
    nonfinite_run: int = 5         # stop after this many updates in a row whose gradient was not finite (each is skipped)
    deadline: float = 0.0          # epoch seconds the process must be done by (the job sets MEDHA_DEADLINE; 0: none)
    reserve_s: float = 3300.0      # kept before the deadline for the judge: training stops at deadline - reserve
    seed: int = 0


def yardstick(seed: int, per_depth: int = 10, external_dir: str | None = None, external_limit: int = 0):
    """The frozen yardstick of a self-play replicate: fresh world tasks at depths 1-8 (a stream training never draws) and,
    if a folder is given, BIG-bench list_functions. The trainer (to keep proposals off it) and the judge build the same."""
    from ..tasks.benchmarks import list_function_tasks, load_list_functions

    heldout = TaskGenerator(1000 * seed + 5, grammar="growing", grammar_seed=seed).batch(
        [d for d in range(1, 9) for _ in range(per_depth)])
    external = []
    if external_dir:
        fns = load_list_functions(external_dir)
        if not fns:
            raise FileNotFoundError(f"no list_functions data under {external_dir} (scripts/infra/fetch_list_functions.py)")
        external = list_function_tasks(fns)
        external = external[:external_limit] if external_limit else external
    return heldout, external


# The arms of the self-play study (research/UNBOUNDED.md section 21): each differs from the next by one thing, and all
# take the same number of updates on the same number of rollouts per update.
ARMS: dict[str, dict] = {
    "sft-world": {"learner": "sft", "proposer": "none", "batch_proposed": 0, "batch_world": 8},   # expert iteration (ReST)
    "grpo-world": {"learner": "grpo", "proposer": "none", "batch_proposed": 0, "batch_world": 8},  # RL, our world only
    "grpo-library": {"learner": "grpo", "proposer": "library"},                                     # + recombined supply
    "grpo-selfplay": {"learner": "grpo", "proposer": "llm"},                                        # + the model's own tasks
    "grpo-selfplay-az": {"learner": "grpo", "proposer": "llm", "train_proposer": True},             # + proposer trained
    # the amended study (research/UNBOUNDED.md 21b): the literature's settings (KL 0.001 as DeepSeek-R1; learnability band
    # (0.1, 0.5] between STP's (0, 1/4] and Absolute Zero's (0, 1)), and anchored proposals for the self-play arm (STP)
    "grpo-world-v2": {"learner": "grpo", "proposer": "none", "batch_proposed": 0, "batch_world": 8, "beta": 0.001,
                      "hi": 0.5},
    "grpo-anchored": {"learner": "grpo", "proposer": "llm", "anchor": True, "beta": 0.001, "hi": 0.5},
}


def arm_config(arm: str, **overrides) -> SelfPlayConfig:
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}: one of {', '.join(ARMS)}")
    return SelfPlayConfig(**{**ARMS[arm], **overrides})


@dataclass
class RoundRecord:
    round: int
    stopped: str = ""
    depths: list = field(default_factory=list)
    proposals: dict = field(default_factory=dict)
    pool: int = 0
    steps: list = field(default_factory=list)
    samples: int = 0               # answers sampled this round (solver + proposer), the compute that matters
    visits: int = 0                # proposed-task slots trained on this round (how much a small pool is reused)
    eval: dict = field(default_factory=dict)


class SelfPlay:
    def __init__(self, model, tok, make_solver, world: TaskGenerator, heldout: list[Task], external: list[Task] = (),
                 cfg: SelfPlayConfig | None = None, log=print, lora: dict | None = None, on_update=None,
                 on_round=None, log_dir=None):
        """on_update(model): called after every update (scripts hand the new adapter to a vLLM rollout server here)."""
        from ..core.rl import GRPOTrainer

        self.cfg = cfg or SelfPlayConfig()
        self.tok, self.make_solver, self.world, self.log = tok, make_solver, world, log
        self.heldout, self.external = list(heldout), list(external)
        self.trainer = GRPOTrainer(model, tok, lr=self.cfg.lr, beta=self.cfg.beta, lora=lora)
        self.model = self.trainer.model
        self.rng = random.Random(77_000 + self.cfg.seed)
        self.rates: dict[int, list[float]] = {}
        self.novelty = NoveltyFilter()
        for t in self.heldout + self.external:          # a proposal equal to a yardstick task is not new: no leaks
            self.novelty.add_task(t)
        self.pool: list = []
        self.solved: list[Task] = []
        self.failed: list[Task] = []      # world tasks no rollout solved: the targets anchored proposals step towards
        self.on_update = on_update
        self.on_round = on_round          # on_round(model, rounds_done): scripts save learning-curve checkpoints here
        # log_dir: every rollout group and every proposal is appended there as JSON lines (rollouts.jsonl, proposals.jsonl,
        # a few MB a run). Several proposals of 15 Dec (failed-token tails, duplicate and band shares, flips, group spread)
        # become zero-GPU analyses of these files, and they cannot be recovered after the run.
        self.log_dir = log_dir
        self._round = 0
        self._updates = 0
        self._low_entropy = 0
        self._entropies: list[float] = []
        self._nonfinite = 0
        self._unused = 0
        self.stop_reason = ""
        # the world's own held-out tasks: training draws must not repeat their BEHAVIOUR (14 Dec pre-mortem: 25-45% of
        # draws did, depth 1 having only ~20 distinct behaviours), or the held-out world reading is a training reading
        self._held = {fingerprint([run_steps(t.steps, list(x)) for x in PROBES]) for t in self.heldout if t.steps}
        self.records: list[RoundRecord] = []

    # ------------------------------------------------------------------ supply
    def _depths(self) -> list[int]:
        """The frontier band: depths whose recent pass rate is in [lo, hi], plus the next one up; depth 1-2 to start."""
        band = [d for d, rs in self.rates.items() if rs and self.cfg.lo <= sum(rs[-8:]) / len(rs[-8:]) <= self.cfg.hi]
        top = max((d for d, rs in self.rates.items() if rs and sum(rs[-8:]) / len(rs[-8:]) > self.cfg.hi), default=0)
        return sorted(set(band + [top + 1, max(1, top)])) or [1, 2]

    def _append(self, name: str, rows: list) -> None:
        if not self.log_dir or not rows:
            return
        try:
            with open(f"{self.log_dir}/{name}", "a") as f:
                for row in rows:
                    f.write(json.dumps(row, default=str) + "\n")
        except OSError:                       # a full disk must not stop the training
            pass

    def request_stop(self, reason: str) -> None:
        """Ask the loop to stop at the next update boundary (a signal handler calls this)."""
        self.stop_reason = self.stop_reason or reason

    def _must_stop(self) -> str:
        if self.stop_reason:
            return f"stopped: {self.stop_reason}"
        d = self.cfg.deadline
        if d and time.time() > d - self.cfg.reserve_s:
            return (f"deadline: {max(0.0, (d - time.time()) / 60):.0f} min left, kept for the judge "
                    f"(reserve {self.cfg.reserve_s / 60:.0f} min)")
        return ""

    def _alarm(self) -> str:
        cfg = self.cfg
        if self._low_entropy >= cfg.collapse_run:
            return (f"entropy collapse: {cfg.collapse_run} updates in a row below {cfg.collapse_ratio:g} of the starting "
                    f"entropy" + (f" or {cfg.min_entropy} nats" if cfg.min_entropy else ""))
        if self._nonfinite >= cfg.nonfinite_run:
            return f"non-finite gradients in {cfg.nonfinite_run} updates in a row (fp16 overflow?): weights kept at the last finite step"
        if self._unused >= cfg.dead_run:
            return f"no informative group in {cfg.dead_run} updates in a row: the learning signal is gone"
        return ""

    def _world_batch(self, n: int) -> list[Task]:
        ds = self._depths()
        out = []
        for _ in range(n):
            for _try in range(30):
                t = self.world.task(self.rng.choice(ds))
                if not self._held or not t.steps or fingerprint([run_steps(t.steps, list(x)) for x in PROBES]) not in self._held:
                    break
            out.append(t)
        return out

    @staticmethod
    def _dead(p, g: int, lo: float) -> bool:
        """A proposed task the policy has had a fair chance at (3 groups of answers) and almost never solves."""
        n = getattr(p, "n", 0)
        return n >= 3 * g and getattr(p, "k", 0) / n < lo / 2

    def _refill(self, solver) -> tuple[dict, int, list]:
        """Ask for proposals, keep the new and learnable ones; returns (stats, answers sampled, proposer groups)."""
        cfg, stats, sampled = self.cfg, {"asked": 0, "valid": 0, "new": 0, "learnable": 0}, 0
        if cfg.proposer == "none" or cfg.batch_proposed == 0:
            return stats, 0, []
        anchored = cfg.anchor and bool(self.failed)
        if cfg.proposer == "llm":
            # many prompts, each with its own sample of anchors and the recent proposals to avoid (Absolute Zero shows
            # each proposal different references): one prompt for all 24 gave 3 behaviourally new proposals of 24 in the
            # 14 Dec canary, the model writing the same few functions again and again
            prop = TaskProposer(solver.backend, solver.executor, seed=self.rng.randrange(1 << 30))
            per = max(1, cfg.proposals_per_prompt)
            prompts = []
            for _ in range(max(1, -(-cfg.proposals // per))):      # whole prompts: ceil(proposals / per)
                pool = self.failed[-48:] if anchored else (self.solved[-32:] or self._world_batch(8))
                known = self.rng.sample(pool, min(4 if anchored else 6, len(pool)))
                avoid = [p.task for p in self.rng.sample(self.pool, min(3, len(self.pool)))]
                prompts.append(prop.prompt(known, anchored=anchored, avoid=avoid))
            batches = solver.backend.generate_batch(prompts, per, prop.max_tokens, prop.temperature)
            comps = [(pi, c) for pi, cs in enumerate(batches) for c in cs]
            sampled += len(comps)
            props = []
            for _, c in comps:
                code = solution_source(c.text)
                props.append(task_from_program(code, prop.executor, prop.rng) if code else None)
        else:
            known = self.solved[-8:] or self._world_batch(4)
            routines = [tuple(t.steps) for t in self.solved if t.steps][-16:]
            props = LibraryProposer(routines, solver.executor, seed=self.rng.randrange(1 << 30)).propose(known,
                                                                                                        cfg.proposals)
            comps, prompts = [], []
        stats["asked"] = len(comps) if comps else cfg.proposals
        rewards, rows = [], []
        for p in props:
            r = 0.0
            row = {"round": self._round, "valid": p is not None}
            rows.append(row)
            if p is not None:
                stats["valid"] += 1
                row.update(code=p.code, fp=hashlib.md5(repr(p.fingerprint).encode()).hexdigest()[:12], new=False)
                if self.novelty.keep(p):
                    row["new"] = True
                    stats["new"] += 1
                    p.rate, p.samples = measure(solver, p.task, cfg.g)
                    p.n, p.k = len(p.samples), sum(1 for _, x in p.samples if x >= 1.0)
                    sampled += cfg.g
                    r = proposer_reward(p.rate)
                    row["rate"] = p.rate
                    if learnable(p.rate, cfg.lo, cfg.hi) and len(self.pool) < cfg.pool_max:
                        stats["learnable"] += 1
                        row["learnable"] = True
                        self.pool.append(p)
            rewards.append(r)
        self._append("proposals.jsonl", rows)
        groups = []
        if cfg.train_proposer and comps:     # one GRPO group per prompt: its answers and their learnability rewards
            for pi, prompt in enumerate(prompts):
                idx = [i for i, (q, _) in enumerate(comps) if q == pi]
                groups.append((self._seen(solver, prompt), [comps[i][1].text for i in idx], [rewards[i] for i in idx]))
        return stats, sampled, groups

    @staticmethod
    def _seen(solver, prompt: str) -> str:
        seen = getattr(solver.backend, "_text", None)
        return seen(prompt) if seen else prompt

    # ------------------------------------------------------------------ learning
    def _update(self, groups) -> dict:
        rep = self._sft_step(groups) if self.cfg.learner == "sft" else self.trainer.step(groups)
        skipped = getattr(rep, "nonfinite", False)            # the step was skipped: the adapter did not change
        if self.on_update is not None and rep.groups and not skipped:
            self.on_update(self.model)
        self._nonfinite = self._nonfinite + 1 if skipped else 0
        self._unused = 0 if rep.groups else self._unused + 1
        if rep.groups and not skipped:
            if not math.isfinite(rep.entropy):
                self._low_entropy += 1                        # a NaN entropy means the policy is broken: count it
            else:
                self._entropies.append(rep.entropy)
                start = sorted(self._entropies[:5])[len(self._entropies[:5]) // 2]
                low = rep.entropy < self.cfg.min_entropy or (len(self._entropies) > 5 and
                                                             rep.entropy < self.cfg.collapse_ratio * start)
                self._low_entropy = self._low_entropy + 1 if low else 0
        return asdict(rep)

    def _sft_step(self, groups):
        """Rejection-sampling fine-tuning on the same rollouts: cross-entropy on the answers that pass every case (and
        nothing on the rest), with the same KL anchor as GRPO, so the two learners differ only in the learning rule."""
        from ..core.rl import StepReport
        rows = [(p, [a for a, r in zip(ans, rs) if r >= 1.0], None) for p, ans, rs in groups]
        rows = [r for r in rows if r[1]]
        if not rows:
            return StepReport(0.0, 0.0, 0.0, 0, len(groups), 0, 0.0)

        import torch
        tr = self.trainer
        tr.model.train()
        enc = [tr._encode(p, a) for p, ans, _ in rows for a in ans]
        total = sum(len(i) - s for i, s in enc) or 1
        tr.opt.zero_grad(set_to_none=True)
        loss_sum = kl_sum = 0.0
        for i in range(0, len(enc), tr.micro):
            ids, starts = [e[0] for e in enc[i:i + tr.micro]], [e[1] for e in enc[i:i + tr.micro]]
            logp, _ = tr._token_logps(tr.model, ids, starts)
            with torch.no_grad(), tr.model.disable_adapter():
                ref, _ = tr._token_logps(tr.model, ids, starts)
            d = ref - logp
            kl = (torch.exp(d) - d - 1).sum() / total
            loss = -logp.sum() / total + tr.beta * kl
            loss.backward()
            loss_sum += float(loss.detach())
            kl_sum += float(kl.detach())
        if tr.clip:
            torch.nn.utils.clip_grad_norm_(tr.params, tr.clip)
        tr.opt.step()
        tr.model.eval()
        tr.steps += 1
        mean = sum(r for _, _, rs in groups for r in rs) / max(1, sum(len(rs) for _, _, rs in groups))
        return StepReport(loss_sum, loss_sum - tr.beta * kl_sum, kl_sum, len(rows), len(groups) - len(rows), total, mean)

    # ------------------------------------------------------------------ the yardstick
    def evaluate(self) -> dict:
        solver = self.make_solver(self.model)
        out = {}
        for name, tasks in (("heldout", self.heldout), ("external", self.external)):
            if not tasks:
                continue
            ats = solver.attempt_many(tasks, Library(), samples=self.cfg.eval_k)
            solved = [int(a.solved) for a in ats]
            out[name] = {"pass": sum(solved) / len(solved), "solved": solved, "k": self.cfg.eval_k}
        return out

    # ------------------------------------------------------------------ the loop
    def run(self) -> list[RoundRecord]:
        from ..tasks.reward import rollout

        cfg = self.cfg
        after = {cfg.rounds + 1 + x if x < 0 else x for x in cfg.eval_rounds if x != 0}   # rounds done when scored
        if 0 in cfg.eval_rounds:
            rec0 = RoundRecord(-1, eval=self.evaluate())
            self.records.append(rec0)
            self.log(f"[selfplay] before training: {self._fmt(rec0.eval)}")
        for r in range(cfg.rounds):
            self._round = r
            rec = RoundRecord(r, depths=self._depths())
            solver = self.make_solver(self.model)
            rec.proposals, sampled, prop_groups = self._refill(solver)
            rec.samples += sampled
            fresh = [p for p in self.pool if p.samples]
            for s in range(cfg.steps):
                why = self._must_stop()
                if why:
                    rec.stopped = why
                    break
                solver = self.make_solver(self.model)
                n_pool = min(cfg.batch_proposed, len(self.pool)) if cfg.batch_proposed else 0
                # the proposed slots a short pool cannot fill go to world tasks, so every update has the same number of
                # tasks whatever the pool holds: arms then differ in WHAT is trained on, never in how much per update
                # (14 Dec pre-mortem: an empty pool gave the anchored arm 4 tasks an update against the world arm's 8)
                world = self._world_batch(cfg.batch_world + (cfg.batch_proposed - n_pool if cfg.batch_proposed else 0))
                groups = rollout(solver, world, cfg.g)
                meta = [("world", t.uid, t.depth) for t in world]
                rec.samples += cfg.g * len(world)
                for t, (_, _, rs) in zip(world, groups):
                    self.rates.setdefault(t.depth, []).append(sum(1 for x in rs if x >= 1.0) / len(rs))
                    (self.solved if any(x >= 1.0 for x in rs) else self.failed).append(t)
                if n_pool:
                    take = [p for p in fresh[:cfg.batch_proposed]]           # first use: the measuring samples
                    fresh = fresh[len(take):]
                    rest = [p for p in self.pool if p not in take]
                    redo = self.rng.sample(rest, min(len(rest), cfg.batch_proposed - len(take)))
                    rec.visits += len(take) + len(redo)
                    meta += [("proposed-first", p.task.uid, p.task.depth) for p in take]
                    meta += [("proposed", p.task.uid, p.task.depth) for p in redo]
                    for p in take:
                        groups.append((self._seen(solver, solver.prompt(p.task, Library())), [a for a, _ in p.samples],
                                       [x for _, x in p.samples]))
                        p.samples = []
                    if redo:
                        regroups = rollout(solver, [p.task for p in redo], cfg.g)
                        rec.samples += cfg.g * len(redo)
                        for p, (_, _, rs) in zip(redo, regroups):
                            p.n = getattr(p, "n", 0) + len(rs)
                            p.k = getattr(p, "k", 0) + sum(1 for x in rs if x >= 1.0)
                            p.rate = p.k / p.n                                # over every visit, not the last one
                        groups += regroups
                if s == 0 and prop_groups:
                    groups += prop_groups
                    meta += [("proposer", "", 0)] * len(prop_groups)
                rec.steps.append(self._update(groups))
                self._updates += 1
                self._append("rollouts.jsonl", [
                    {"u": self._updates, "round": r, "kind": k, "task": uid, "depth": d, "rewards": rs, "answers": ans}
                    for (k, uid, d), (_, ans, rs) in zip(meta, groups)] + [{"u": self._updates, "step": rec.steps[-1]}])
                why = self._alarm()
                if why:
                    rec.stopped = why
                    break
            # mastered tasks leave, and so do dead ones (fair chance, almost never solved): they only take a slot
            self.pool = [p for p in self.pool if (p.rate is None or p.rate <= cfg.hi) and not self._dead(p, cfg.g, cfg.lo)]
            rec.pool = len(self.pool)
            for _ in range(cfg.world_grow):
                if self.world.grammar == "growing":
                    self.world.grow()
            if r + 1 in after:
                rec.eval = self.evaluate()
            if rec.stopped and not rec.eval and after:
                rec.eval = self.evaluate()        # a run stopped by the alarm is still scored where it stopped
            self.records.append(rec)
            if self.on_round is not None and not rec.stopped:
                self.on_round(self.model, r + 1)
            if rec.stopped:
                self.log(f"[selfplay] round {r}: STOPPED ({rec.stopped})")
                break
            self.log(f"[selfplay] round {r}: depths {rec.depths}, proposals {rec.proposals}, pool {rec.pool}, "
                     f"reward {sum(x['reward_mean'] for x in rec.steps) / max(1, len(rec.steps)):.3f}, "
                     f"samples {rec.samples}" + (f", {self._fmt(rec.eval)}" if rec.eval else ""))
        return self.records

    @staticmethod
    def _fmt(ev: dict) -> str:
        return ", ".join(f"{k} pass@{v['k']} {v['pass']:.3f}" for k, v in ev.items())


__all__ = ["SelfPlay", "SelfPlayConfig", "RoundRecord", "ARMS", "arm_config", "yardstick"]
