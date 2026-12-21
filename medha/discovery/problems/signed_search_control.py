"""The no-LLM RANDOM-STRATEGY control for problem 6.4bp (problems/signed_search.py): every child is a search strategy
assembled AT RANDOM from a fixed grammar, in the same API (strategy(eng, rng)) and under the same limits as a model's
answer, run by the same engine with the same units budget and graded the same way. It answers "does the LLM matter, or
would any randomly configured search do?": an LLM arm has to beat this arm, the seed strategy (--control) and constant
jitter of the seed (--mutation-control).

    StrategyControlProposer(problem, mode="random", seed=0)      # run_discovery.py --family-control random

The grammar (each choice drawn per child; nothing is tuned per case):
    moves       1 or 2 of: an isotropic Gaussian kick; a kick on one random interval; smooth noise (a random
                piecewise-linear profile on K knots); a multiplicative perturbation; an interval reset to its mean; an
                interval reversed; (population >= 2) a splice of two members at a random cut; each with a random amplitude
                (log-uniform) relative to the RMS height and, for intervals, a random length share
    polish      the move's re-polish: beta_min in {30, 300, 3e3, 3e4}, stages in [3, 16], iters in {50, 100, 200, 400}
    acceptance  greedy; a threshold (accept when the value rises by less than T); or Metropolis at temperature T (T
                log-uniform in [1e-7, 1e-4])
    population  1, 2 or 4 members (the worst is replaced by an accepted child; the parent is the best or a random member)
    refresh     every R rounds (R in {none, 5, 10, 20}) a full polish of the best (beta_min 3e3, 9 stages, 400 iters)
    resolution  with probability 0.2, explore at n / 2 (each evaluation half the cost) until a share of the units is
                left, then resample the best to n and polish fully
Deterministic per seed (random.Random(seed)). No model is called; the answer's "model" is "strategy-control-random".
"""

from __future__ import annotations

import math
import random

from ...gateway.client import Proposal

MODES = ("random",)
MOVES = {"iso": 2.0, "interval": 2.0, "smooth": 2.0, "mult": 1.0, "reset": 1.0, "reverse": 0.5, "splice": 1.0}


def g3(x: float) -> str:
    return f"{x:.3g}"


def logu(r: random.Random, lo: float, hi: float) -> float:
    return math.exp(r.uniform(math.log(lo), math.log(hi)))


class StrategyControlProposer:
    def __init__(self, problem, mode: str = "random", seed: int = 0, name: str | None = None):
        if mode not in MODES:
            raise ValueError(f"6.4bp control mode must be one of {MODES}, not {mode!r}")
        self.problem, self.mode, self.seed = problem, mode, seed
        self.rng, self.calls = random.Random(seed), 0
        self.name = name or f"strategy-control-{mode}"

    def set_context(self, parents: list, archive: list) -> None:     # the loop's optional hook; this control ignores it
        pass

    def move_lines(self, kind: str, j: int) -> tuple[list[str], list[str], str]:
        """(constants, body lines applying the move to y, a description) for move j."""
        r = self.rng
        amp = logu(r, 0.003, 0.3)
        frac = r.uniform(0.02, 0.3)
        c = [f"AMP{j} = {g3(amp)}", f"FRAC{j} = {g3(frac)}"]
        scale = f"AMP{j} * math.sqrt(float(y @ y) / y.size)"
        seg = [f"    L = max(2, int(FRAC{j} * y.size))", "    i = int(rng.integers(0, y.size - L + 1))"]
        if kind == "iso":
            return c[:1], [f"    y = y + {scale} * rng.standard_normal(y.size)"], f"isotropic kick {g3(amp)}"
        if kind == "interval":
            return c, seg + [f"    y[i:i + L] += {scale} * rng.standard_normal(L)"], \
                f"kick {g3(amp)} on {g3(frac)} of the steps"
        if kind == "smooth":
            k = r.choice((4, 8, 16, 32, 64))
            return c[:1] + [f"KNOTS{j} = {k}"], [
                f"    prof = np.interp(np.linspace(0, 1, y.size), np.linspace(0, 1, KNOTS{j}), "
                f"rng.standard_normal(KNOTS{j}))",
                f"    y = y + {scale} * prof"], f"smooth noise on {k} knots, {g3(amp)}"
        if kind == "mult":
            return c[:1], [f"    y = y * (1 + AMP{j} * rng.standard_normal(y.size))"], f"multiplicative {g3(amp)}"
        if kind == "reset":
            return c[1:], seg + ["    y[i:i + L] = y[i:i + L].mean()"], f"reset {g3(frac)} of the steps to their mean"
        if kind == "reverse":
            return c[1:], seg + ["    y[i:i + L] = y[i:i + L][::-1].copy()"], f"reverse {g3(frac)} of the steps"
        return [], ["    if len(pop) > 1:",
                    "        q = pop[int(rng.integers(0, len(pop)))][0]",
                    "        if q.size == y.size:",
                    "            cut = int(rng.integers(1, y.size))",
                    "            y = np.concatenate([y[:cut], q[cut:]])"], "splice with a member at a random cut"

    def draw(self) -> tuple[str, str]:
        r = self.rng
        kinds = list(MOVES)
        weights = list(MOVES.values())
        count = r.choice((1, 1, 2))
        chosen = []
        while len(chosen) < count:
            k = r.choices(kinds, weights=weights)[0]
            if k not in chosen:
                chosen.append(k)
        pop_size = r.choice((1, 2, 4))
        if pop_size == 1 and "splice" in chosen:
            pop_size = 2
        bmin = r.choice((30.0, 300.0, 3e3, 3e4))
        stages = r.randint(3, 16)
        iters = r.choice((50, 100, 200, 400))
        accept = r.choice(("greedy", "threshold", "metropolis"))
        temp = logu(r, 1e-7, 1e-4)
        refresh = r.choice((0, 5, 10, 20))
        coarse = r.random() < 0.2
        coarse_left = r.uniform(0.15, 0.4)
        consts = [f"POP = {pop_size}", f"BETA_MIN = {g3(bmin)}", f"STAGES = {stages}", f"ITERS = {iters}",
                  f"TEMP = {g3(temp)}", f"REFRESH = {refresh}"]
        if coarse:
            consts.append(f"COARSE_LEFT = {g3(coarse_left)}")
        body, desc = [], []
        for j, k in enumerate(chosen):
            c, lines, d = self.move_lines(k, j)
            consts += c
            body += lines
            desc.append(d)
        if accept == "greedy":
            acc = "w < v_par"
        elif accept == "threshold":
            acc = "w < v_par + TEMP"
        else:
            acc = "w < v_par or rng.random() < math.exp(-(w - v_par) / TEMP)"
        lines = consts + ["", "", "def move(y, pop, rng):"] + body + ["    return y", "", "",
                                                                         "def strategy(eng, rng):",
                                                                         "    x, v = eng.best()"]
        if coarse:   # explore at n / 2 until COARSE_LEFT of the starting units are left, then polish at n once
            lines += ["    units_fine = COARSE_LEFT * eng.units_left()",
                      "    x = eng.resample(x, max(2, eng.n // 2))",
                      "    x, v = eng.polish(x, beta_min=BETA_MIN, stages=STAGES, iters=ITERS)",
                      "    fine = False"]
        lines += ["    pop = [(x, v)]",
                  "    rounds = 0",
                  "    while True:",
                  "        rounds += 1"]
        if coarse:
            lines += ["        if not fine and eng.units_left() < units_fine:",
                      "            b = min(pop, key=lambda t: t[1])[0]",
                      "            fx, fv = eng.polish(eng.resample(b, eng.n), beta_min=3000.0, stages=9, iters=400)",
                      "            pop = [(fx, fv)]",
                      "            fine = True"]
        lines += ["        par, v_par = (min(pop, key=lambda t: t[1]) if rng.random() < 0.5"
                  " else pop[int(rng.integers(0, len(pop)))])",
                  "        y = move(par.copy(), pop, rng)",
                  "        if not np.all(np.isfinite(y)) or abs(float(y.sum())) < 1e-9 * y.size:",
                  "            continue",
                  "        y, w = eng.polish(y, beta_min=BETA_MIN, stages=STAGES, iters=ITERS)",
                  f"        if {acc}:",
                  "            pop.append((y, w))",
                  "            pop.sort(key=lambda t: t[1])",
                  "            pop = pop[:POP]",
                  "        if REFRESH and rounds % REFRESH == 0:",
                  "            b, bv = pop[0]",
                  "            b, bv = eng.polish(b, beta_min=3000.0, stages=9, iters=400)",
                  "            pop[0] = (b, bv)"]
        what = (f"random strategy: {' then '.join(desc)}; polish beta_min {g3(bmin)}, {stages} stages, {iters} iters; "
                f"{accept} acceptance" + (f" (T {g3(temp)})" if accept != "greedy" else "")
                + f"; population {pop_size}" + (f"; full polish every {refresh} rounds" if refresh else "")
                + ("; explore at n/2 first" if coarse else ""))
        return "\n".join(lines) + "\n", what

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for _ in prompts:
            self.calls += 1
            for _ in range(12):
                block, what = self.draw()
                if self.problem.check_program(self.problem.compose(block)) is None:
                    break
            out.append(Proposal(f"IDEA: {what}\n```python\n{block}```", self.name, 0, 0.0))
        return out


__all__ = ["StrategyControlProposer", "MODES"]
