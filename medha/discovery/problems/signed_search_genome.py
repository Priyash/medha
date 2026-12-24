"""Problem 6.4bg (research/PREREG_64bg.md): problem 6.4bp's search strategies written as an explicit, typed, bounded
GENOME, one compiler for every arm.

The grammar is the 6.4bp random-strategy control's (problems/signed_search_control.py), written out as genes:

    {"moves": [{"kind": "iso", "amp": 0.01}],        1 or 2 moves of different kinds, applied in order each round
     "beta_min": 3000.0, "stages": 9, "iters": 400,  each move's re-polish
     "accept": "greedy", "temp": 1e-06,              acceptance (temp: T of threshold / Metropolis; unused by greedy)
     "pop": 1, "refresh": 0,                         population size; a full polish of the best every `refresh` rounds
     "coarse": false, "coarse_left": 0.25}           explore at n / 2 until coarse_left of the units are left

Every key is required; GENES documents each gene's meaning and bounds (it is also the LLM arm's grammar text, grammar()).
Floats are used, stored and compiled to 3 significant figures (the 6.4bp control's constants were written so).

    sample_uniform(rng)     the R arm: the 6.4bp random-strategy distribution, drawn in the 6.4bp control's order (so the
                            6.4bp control, which now draws through this function, gives the same strategies per seed)
    validate(genome)        the list of reasons a genome is outside the grammar ([] = valid)
    normalize(genome)       the canonical genome (key order, types, 3 significant figures); validate first
    mutate(genome, rng)     the G arm: 1 or 2 genes, chosen uniformly among the genome's genes, each resampled from its
                            prior conditioned on changing; a move's "kind" gene swaps the move (move 2's prior includes
                            "none", which removes it), and while move 2 is absent its slot is a gene whose resampling adds
                            it. A swapped or added move keeps the parameters its new kind shares with the old and draws the
                            rest from their priors; a splice with pop 1 forces pop 2 (the grammar's own rule)
    compile_genome(genome)  (strategy block, one-line description): the block in the 6.4bp frame (check_program passes)
    seed_genome()           the 6.4bp seed strategy (SEED_KICK) in the grammar, as closely as it can be (see its docstring)
    parse_answer(text)      (genome, reason): the last ```json block of an answer, parsed and validated

The problem (SignedSearchGenome64b, key "6.4bg") is 6.4bp with the same engine, graded cases, budget and grading; a
child's code is the compiled block in the 6.4bp frame and its canonical genome is stored in its detail["genome"]. Every arm
answers with a genome in a ```json block, parsed and compiled by the same code (answer_program): R and G by
GenomeProposer (run_discovery.py --genome-control uniform | mutate), LG by the model (build_prompt: the grammar, the
parent's genome, grade and per-case statistics, the top 5 archive genomes, the target). A genome that does not parse or is
out of bounds is rejected before grading (0 units, not graded, not a child).
"""

from __future__ import annotations

import copy
import json
import math
import random
import re

from ...gateway.client import Proposal
from .signed_search import SignedSearch64b

# ---------------------------------------------------------------------------------------------------- the grammar
MOVES = {"iso": 2.0, "interval": 2.0, "smooth": 2.0, "mult": 1.0, "reset": 1.0, "reverse": 0.5, "splice": 1.0}
MOVE_PARAMS = {"iso": ("amp",), "interval": ("amp", "frac"), "smooth": ("amp", "knots"), "mult": ("amp",),
               "reset": ("frac",), "reverse": ("frac",), "splice": ()}
MOVE_ABOUT = {
    "iso": "an isotropic Gaussian kick of amp x the RMS height on every step",
    "interval": "a Gaussian kick of amp x the RMS height on one random interval of frac of the steps",
    "smooth": "smooth noise: a random piecewise-linear profile on `knots` knots, scaled to amp x the RMS height",
    "mult": "a multiplicative perturbation: each height times (1 + amp x a standard normal)",
    "reset": "one random interval of frac of the steps set to its mean",
    "reverse": "one random interval of frac of the steps reversed",
    "splice": "the parent's left part joined to another member's right part at a random cut (needs pop >= 2)",
}
MOVE_COUNT = (1, 1, 2)                    # 1 move with probability 2/3, 2 with 1/3
AMP = (0.003, 0.3)                        # log-uniform
FRAC = (0.02, 0.3)                        # uniform
KNOTS = (4, 8, 16, 32, 64)
BETA_MIN = (30.0, 300.0, 3e3, 3e4)
STAGES = (3, 16)                          # integers, inclusive
ITERS = (50, 100, 200, 400)
ACCEPT = ("greedy", "threshold", "metropolis")
TEMP = (1e-7, 1e-4)                       # log-uniform
POP = (1, 2, 4)
REFRESH = (0, 5, 10, 20)
COARSE_P = 0.2
COARSE_LEFT = (0.15, 0.4)                 # uniform
TOP = ("beta_min", "stages", "iters", "accept", "temp", "pop", "refresh", "coarse", "coarse_left")
KEYS = ("moves",) + TOP

GENES = (   # (gene, bounds, meaning): the grammar's documentation, shown to the LLM arm verbatim (grammar())
    ("moves", "a list of 1 or 2 moves of different kinds",
     'applied in order to the parent each round; each move is an object {"kind": K, ...} with exactly the parameters its '
     "kind uses (below)"),
    ("moves[].kind", f"one of {', '.join(json.dumps(k) for k in MOVES)}", "what the move does (below)"),
    ("moves[].amp", f"a number in [{AMP[0]:g}, {AMP[1]:g}]", "the move's amplitude relative to the RMS height"),
    ("moves[].frac", f"a number in [{FRAC[0]:g}, {FRAC[1]:g}]", "the share of the steps in the move's random interval"),
    ("moves[].knots", f"one of {', '.join(map(str, KNOTS))}", "the smooth move's number of knots (more = rougher)"),
    ("beta_min", "one of 30, 300, 3000, 30000",
     "the re-polish's starting sharpness (lower = a softer maximum, a wider and more exploratory polish)"),
    ("stages", f"an integer in [{STAGES[0]}, {STAGES[1]}]", "sharpness stages of the re-polish, beta_min up to 1e8"),
    ("iters", f"one of {', '.join(map(str, ITERS))}", "L-BFGS steps at most per stage (longer = costlier, more converged)"),
    ("accept", 'one of "greedy", "threshold", "metropolis"',
     "greedy keeps a child only if it is better than its parent; threshold also keeps one worse by less than temp; "
     "metropolis keeps a worse one with probability exp(-(how much worse) / temp)"),
    ("temp", "a number in [1e-7, 1e-4]", "T of threshold and metropolis acceptance (unused by greedy)"),
    ("pop", "one of 1, 2, 4", "the population size (an accepted child joins it and the worst member is dropped)"),
    ("refresh", "one of 0, 5, 10, 20",
     "every this many rounds the best member gets a full polish (beta_min 3000, 9 stages, 400 iters); 0: never"),
    ("coarse", "true or false", "explore at n / 2 steps first (each evaluation costs half)"),
    ("coarse_left", f"a number in [{COARSE_LEFT[0]:g}, {COARSE_LEFT[1]:g}]",
     "with coarse: when this share of the units is left, the best is resampled to n steps and polished fully, and the "
     "search goes on at n (unused when coarse is false)"),
)


def g3(x: float) -> str:
    return f"{x:.3g}"


def r3(x: float) -> float:
    """x to 3 significant figures (what the strategy block is compiled with)."""
    return float(g3(x))


def logu(r: random.Random, lo: float, hi: float) -> float:
    return math.exp(r.uniform(math.log(lo), math.log(hi)))


def _draw_kind(r: random.Random, exclude=()) -> str:
    kinds = [k for k in MOVES if k not in exclude]
    return r.choices(kinds, weights=[MOVES[k] for k in kinds])[0]


def _draw_param(r: random.Random, name: str):
    if name == "amp":
        return r3(logu(r, *AMP))
    if name == "frac":
        return r3(r.uniform(*FRAC))
    return r.choice(KNOTS)


def _move(kind: str, params: dict) -> dict:
    return {"kind": kind, **{p: params[p] for p in MOVE_PARAMS[kind]}}


# ---------------------------------------------------------------------------------------------------- sample / seed
def sample_uniform(r: random.Random) -> dict:
    """The R arm: one genome from the 6.4bp random-strategy distribution. The draws are made in the 6.4bp control's
    order (count, kinds, pop, beta_min, stages, iters, accept, temp, refresh, coarse, coarse_left, then per move amp,
    frac and, for smooth, knots; amp and frac are drawn for every move, used or not), so a random.Random gives the same
    strategies as the 6.4bp control did before this refactor."""
    count = r.choice(MOVE_COUNT)
    kinds, weights = list(MOVES), list(MOVES.values())
    chosen: list[str] = []
    while len(chosen) < count:
        k = r.choices(kinds, weights=weights)[0]
        if k not in chosen:
            chosen.append(k)
    pop = r.choice(POP)
    if pop == 1 and "splice" in chosen:
        pop = 2
    bmin = r.choice(BETA_MIN)
    stages = r.randint(*STAGES)
    iters = r.choice(ITERS)
    accept = r.choice(ACCEPT)
    temp = logu(r, *TEMP)
    refresh = r.choice(REFRESH)
    coarse = r.random() < COARSE_P
    coarse_left = r.uniform(*COARSE_LEFT)
    moves = []
    for k in chosen:
        drawn = {"amp": r3(logu(r, *AMP)), "frac": r3(r.uniform(*FRAC))}
        if k == "smooth":
            drawn["knots"] = r.choice(KNOTS)
        moves.append(_move(k, drawn))
    return {"moves": moves, "beta_min": bmin, "stages": stages, "iters": iters, "accept": accept, "temp": r3(temp),
            "pop": pop, "refresh": refresh, "coarse": coarse, "coarse_left": r3(coarse_left)}


def seed_genome() -> dict:
    """The 6.4bp seed strategy (signed_search.SEED_KICK: an isotropic kick of 0.01 x the RMS height, re-polished with
    beta_min 3000, 9 stages, 400 iters, greedy acceptance, one solution) in the grammar. Its moves, polish, acceptance,
    population, refresh and resolution are expressed exactly; three differences cannot be, because the grammar's template
    fixes them:
      - SEED_KICK first polishes the start with the default settings (eng.polish(eng.start): beta_min 30, 16 stages, 400
        iters); the template starts from eng.best() (the start). Every graded case starts at a converged optimum, so
        that polish spends units for (almost) no gain;
      - the template draws its parent choice (best or a random member, 50/50) from the strategy RNG every round, also
        with one member, and skips a non-finite or zero-sum move; so its random stream, and its results, differ from
        SEED_KICK's for the same seed (same distribution of moves);
      - genes the configuration does not use still need a value: temp 1e-6 (greedy ignores it) and coarse_left 0.25
        (coarse is false)."""
    return {"moves": [{"kind": "iso", "amp": 0.01}], "beta_min": 3e3, "stages": 9, "iters": 400, "accept": "greedy",
            "temp": 1e-6, "pop": 1, "refresh": 0, "coarse": False, "coarse_left": 0.25}


# ---------------------------------------------------------------------------------------------------- validate
def _number(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _integral(x) -> bool:
    return _number(x) and float(x) == int(x)


def _in_range(errs: list, name: str, x, lo, hi) -> None:
    if not _number(x):
        errs.append(f"{name} must be a number, not {json.dumps(x)[:40]}")
    elif not lo <= x <= hi:
        errs.append(f"{name} {x:g} is outside [{lo:g}, {hi:g}]")


def _one_of(errs: list, name: str, x, choices) -> None:
    if not _number(x) or not any(float(x) == float(c) for c in choices):
        errs.append(f"{name} must be one of {', '.join(f'{c:g}' for c in choices)}, not {json.dumps(x)[:40]}")


def validate(genome) -> list[str]:
    """Why the genome is outside the grammar ([] when it is inside): keys, types, bounds and the grammar's rules (1 or 2
    moves of different kinds, exactly the parameters each kind uses, a splice needs pop >= 2)."""
    if not isinstance(genome, dict):
        return ["the genome must be a JSON object"]
    errs = [f"missing gene {k!r}" for k in KEYS if k not in genome]
    errs += [f"unknown gene {k!r}" for k in genome if k not in KEYS]
    moves = genome.get("moves")
    kinds = []
    if "moves" in genome:
        if not isinstance(moves, list) or not 1 <= len(moves) <= 2:
            errs.append("moves must be a list of 1 or 2 moves")
            moves = []
        for j, m in enumerate(moves):
            name = f"moves[{j}]"
            if not isinstance(m, dict) or m.get("kind") not in MOVES:
                errs.append(f'{name} must be an object with "kind" one of {", ".join(MOVES)}')
                continue
            kinds.append(m["kind"])
            want = ("kind",) + MOVE_PARAMS[m["kind"]]
            errs += [f"{name} ({m['kind']}) needs {p!r}" for p in want if p not in m]
            errs += [f"{name} ({m['kind']}) has no parameter {p!r}" for p in m if p not in want]
            if "amp" in m and "amp" in want:
                _in_range(errs, f"{name}.amp", m["amp"], *AMP)
            if "frac" in m and "frac" in want:
                _in_range(errs, f"{name}.frac", m["frac"], *FRAC)
            if "knots" in m and "knots" in want:
                _one_of(errs, f"{name}.knots", m["knots"], KNOTS)
        if len(set(kinds)) < len(kinds):
            errs.append("the two moves must be of different kinds")
    if "beta_min" in genome:
        _one_of(errs, "beta_min", genome["beta_min"], BETA_MIN)
    if "stages" in genome:
        s = genome["stages"]
        if not _integral(s) or not STAGES[0] <= s <= STAGES[1]:
            errs.append(f"stages must be an integer in [{STAGES[0]}, {STAGES[1]}], not {json.dumps(s)[:40]}")
    if "iters" in genome:
        _one_of(errs, "iters", genome["iters"], ITERS)
    if "accept" in genome and genome["accept"] not in ACCEPT:
        errs.append(f"accept must be one of {', '.join(ACCEPT)}, not {json.dumps(genome['accept'])[:40]}")
    if "temp" in genome:
        _in_range(errs, "temp", genome["temp"], *TEMP)
    if "pop" in genome:
        _one_of(errs, "pop", genome["pop"], POP)
    if "refresh" in genome:
        _one_of(errs, "refresh", genome["refresh"], REFRESH)
    if "coarse" in genome and not isinstance(genome["coarse"], bool):
        errs.append(f"coarse must be true or false, not {json.dumps(genome['coarse'])[:40]}")
    if "coarse_left" in genome:
        _in_range(errs, "coarse_left", genome["coarse_left"], *COARSE_LEFT)
    if "splice" in kinds and _number(genome.get("pop")) and genome["pop"] < 2:
        errs.append("a splice move needs pop >= 2")
    return errs


def normalize(genome: dict) -> dict:
    """The canonical form of a valid genome: key order, ints and floats as the grammar types them, floats to 3
    significant figures (what is compiled and stored)."""
    moves = []
    for m in genome["moves"]:
        p = {}
        if "amp" in MOVE_PARAMS[m["kind"]]:
            p["amp"] = r3(float(m["amp"]))
        if "frac" in MOVE_PARAMS[m["kind"]]:
            p["frac"] = r3(float(m["frac"]))
        if "knots" in MOVE_PARAMS[m["kind"]]:
            p["knots"] = int(m["knots"])
        moves.append(_move(m["kind"], p))
    return {"moves": moves, "beta_min": float(genome["beta_min"]), "stages": int(genome["stages"]),
            "iters": int(genome["iters"]), "accept": genome["accept"], "temp": r3(float(genome["temp"])),
            "pop": int(genome["pop"]), "refresh": int(genome["refresh"]), "coarse": bool(genome["coarse"]),
            "coarse_left": r3(float(genome["coarse_left"]))}


# ---------------------------------------------------------------------------------------------------- mutate
def gene_slots(genome: dict) -> list[str]:
    """The genes mutate() chooses from: each move's kind and parameters, move 2's empty slot while it is absent, and the
    top-level genes."""
    out = []
    for j, m in enumerate(genome["moves"]):
        out += [f"moves[{j}].kind"] + [f"moves[{j}].{p}" for p in MOVE_PARAMS[m["kind"]]]
    if len(genome["moves"]) == 1:
        out.append("moves[1]")
    return out + list(TOP)


def _redraw(r: random.Random, current, draw, tries: int = 200):
    for _ in range(tries):
        x = draw()
        if x != current:
            return x
    return current


def _top_prior(r: random.Random, gene: str, g: dict):
    if gene == "beta_min":
        return r.choice(BETA_MIN)
    if gene == "stages":
        return r.randint(*STAGES)
    if gene == "iters":
        return r.choice(ITERS)
    if gene == "accept":
        return r.choice(ACCEPT)
    if gene == "temp":
        return r3(logu(r, *TEMP))
    if gene == "pop":                         # the grammar's rule: a splice makes pop 1 into 2
        p = r.choice(POP)
        return 2 if p == 1 and any(m["kind"] == "splice" for m in g["moves"]) else p
    if gene == "refresh":
        return r.choice(REFRESH)
    if gene == "coarse":
        return r.random() < COARSE_P
    return r3(r.uniform(*COARSE_LEFT))


def _apply(g: dict, slot: str, r: random.Random) -> None:
    moves = g["moves"]
    if slot == "moves[1]":                    # move 2's empty slot: add a move
        if len(moves) == 1:
            k = _draw_kind(r, {moves[0]["kind"]})
            moves.append(_move(k, {p: _draw_param(r, p) for p in MOVE_PARAMS[k]}))
        return
    m = re.fullmatch(r"moves\[(\d)\]\.(\w+)", slot)
    if m is None:
        g[slot] = _redraw(r, g[slot], lambda: _top_prior(r, slot, g))
        return
    j, gene = int(m.group(1)), m.group(2)
    if j >= len(moves) or (gene != "kind" and gene not in MOVE_PARAMS[moves[j]["kind"]]):
        return                                # the other chosen gene removed or swapped this move
    cur = moves[j]
    if gene != "kind":
        cur[gene] = _redraw(r, cur[gene], lambda: _draw_param(r, gene))
        return
    other = {x["kind"] for i, x in enumerate(moves) if i != j}
    if j == 1:                                # move 2's prior: absent with probability 2/3
        new = _redraw(r, cur["kind"], lambda: "none" if r.choice(MOVE_COUNT) == 1 else _draw_kind(r, other))
    else:
        new = _draw_kind(r, other | {cur["kind"]})
    if new == "none":
        del moves[j]
    elif new != cur["kind"]:
        moves[j] = _move(new, {p: cur[p] if p in cur else _draw_param(r, p) for p in MOVE_PARAMS[new]})


def mutate(genome: dict, r: random.Random) -> dict:
    """The G arm: a copy of `genome` with 1 or 2 of its genes (gene_slots, chosen uniformly) resampled from their priors,
    each conditioned on changing (see the module docstring). A splice with pop 1 forces pop 2."""
    g = copy.deepcopy(normalize(genome))
    slots = gene_slots(g)
    for slot in r.sample(slots, r.choice((1, 2))):
        _apply(g, slot, r)
    if g["pop"] == 1 and any(m["kind"] == "splice" for m in g["moves"]):
        g["pop"] = 2
    return g


def describe_change(old: dict, new: dict) -> str:
    """What `new` changed against `old`, gene by gene, in a few words."""
    parts = []
    for j in range(max(len(old["moves"]), len(new["moves"]))):
        a = old["moves"][j] if j < len(old["moves"]) else None
        b = new["moves"][j] if j < len(new["moves"]) else None
        if a == b:
            continue
        if a is None:
            parts.append(f"added move {j + 1} {json.dumps(b)}")
        elif b is None:
            parts.append(f"removed move {j + 1} ({a['kind']})")
        elif a["kind"] != b["kind"]:
            parts.append(f"move {j + 1} {a['kind']} -> {json.dumps(b)}")
        else:
            parts += [f"move {j + 1} {p} {a[p]:g} -> {b[p]:g}" for p in MOVE_PARAMS[a["kind"]] if a[p] != b[p]]
    for k in TOP:
        if old[k] != new[k]:
            parts.append(f"{k} {json.dumps(old[k])} -> {json.dumps(new[k])}")
    return "; ".join(parts) or "no change"


# ---------------------------------------------------------------------------------------------------- compile
def _move_code(m: dict, j: int) -> tuple[list[str], list[str], str]:
    """(constants, body lines applying the move to y, a description) for move j: the 6.4bp control's text."""
    kind = m["kind"]
    amp, frac = m.get("amp"), m.get("frac")
    scale = f"AMP{j} * math.sqrt(float(y @ y) / y.size)"
    seg = [f"    L = max(2, int(FRAC{j} * y.size))", "    i = int(rng.integers(0, y.size - L + 1))"]
    a = [f"AMP{j} = {g3(amp)}"] if amp is not None else []
    f = [f"FRAC{j} = {g3(frac)}"] if frac is not None else []
    if kind == "iso":
        return a, [f"    y = y + {scale} * rng.standard_normal(y.size)"], f"isotropic kick {g3(amp)}"
    if kind == "interval":
        return a + f, seg + [f"    y[i:i + L] += {scale} * rng.standard_normal(L)"], \
            f"kick {g3(amp)} on {g3(frac)} of the steps"
    if kind == "smooth":
        k = m["knots"]
        return a + [f"KNOTS{j} = {k}"], [
            f"    prof = np.interp(np.linspace(0, 1, y.size), np.linspace(0, 1, KNOTS{j}), rng.standard_normal(KNOTS{j}))",
            f"    y = y + {scale} * prof"], f"smooth noise on {k} knots, {g3(amp)}"
    if kind == "mult":
        return a, [f"    y = y * (1 + AMP{j} * rng.standard_normal(y.size))"], f"multiplicative {g3(amp)}"
    if kind == "reset":
        return f, seg + ["    y[i:i + L] = y[i:i + L].mean()"], f"reset {g3(frac)} of the steps to their mean"
    if kind == "reverse":
        return f, seg + ["    y[i:i + L] = y[i:i + L][::-1].copy()"], f"reverse {g3(frac)} of the steps"
    return [], ["    if len(pop) > 1:",
                "        q = pop[int(rng.integers(0, len(pop)))][0]",
                "        if q.size == y.size:",
                "            cut = int(rng.integers(1, y.size))",
                "            y = np.concatenate([y[:cut], q[cut:]])"], "splice with a member at a random cut"


def compile_genome(genome: dict) -> tuple[str, str]:
    """(strategy block, description) of a valid genome: the 6.4bp control's strategy text, byte for byte."""
    g = normalize(genome)
    pop_size, bmin, stages, iters = g["pop"], g["beta_min"], g["stages"], g["iters"]
    accept, temp, refresh, coarse = g["accept"], g["temp"], g["refresh"], g["coarse"]
    consts = [f"POP = {pop_size}", f"BETA_MIN = {g3(bmin)}", f"STAGES = {stages}", f"ITERS = {iters}",
              f"TEMP = {g3(temp)}", f"REFRESH = {refresh}"]
    if coarse:
        consts.append(f"COARSE_LEFT = {g3(g['coarse_left'])}")
    body, desc = [], []
    for j, m in enumerate(g["moves"]):
        c, lines, d = _move_code(m, j)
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


def grammar() -> str:
    """The grammar's documentation for the LLM arm: every gene, its bounds and its meaning, and what each move does."""
    width = max(len(g) for g, _, _ in GENES)
    lines = [f"  {g:<{width}}  {b}: {m}" for g, b, m in GENES]
    lines.append("The moves:")
    lines += [f'  "{k}"{" " * (9 - len(k))} parameters {", ".join(MOVE_PARAMS[k]) or "none"}: {MOVE_ABOUT[k]}'
              for k in MOVES]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- answers
JSON_FENCE = re.compile(r"```[ \t]*(?:json|JSON)[ \t]*\n(.*?)```", re.S)
ANY_FENCE = re.compile(r"```[ \t]*\w*[ \t]*\n(.*?)```", re.S)
REJECT_PREFIX = "genome rejected"          # every parse / bounds rejection's reason starts so (target_64bg.py counts them)


def parse_answer(text: str) -> tuple[dict | None, str]:
    """(canonical genome, "") or (None, reason) for an answer: the last ```json block (else the last fenced block),
    parsed as JSON and validated."""
    blocks = JSON_FENCE.findall(text or "") or ANY_FENCE.findall(text or "")
    if not blocks:
        return None, f"{REJECT_PREFIX}: no ```json block in the answer"
    try:
        g = json.loads(blocks[-1])
    except (json.JSONDecodeError, ValueError, RecursionError) as e:
        return None, f"{REJECT_PREFIX}: not valid JSON ({e})"[:200]
    errs = validate(g)
    if errs:
        return None, f"{REJECT_PREFIX}: out of the grammar: {'; '.join(errs)}"[:300]
    return normalize(g), ""


def genome_answer(genome: dict, idea: str) -> str:
    return f"IDEA: {idea}\n```json\n{json.dumps(genome)}\n```"


# ---------------------------------------------------------------------------------------------------- R and G
GENOME_MODES = ("uniform", "mutate")


class GenomeProposer:
    """The no-model arms of 6.4bg: uniform (R: sample_uniform) or mutate (G: mutate() of the selected parent's genome).
    Deterministic per seed (random.Random(seed)); the answer is a genome in a ```json block, like the LLM arm's."""

    def __init__(self, problem, mode: str = "uniform", seed: int = 0, name: str | None = None):
        if mode not in GENOME_MODES:
            raise ValueError(f"6.4bg genome control mode must be one of {GENOME_MODES}, not {mode!r}")
        self.problem, self.mode, self.seed = problem, mode, seed
        self.rng, self.calls, self.parents = random.Random(seed), 0, []
        self.name = name or f"genome-control-{mode}"

    def set_context(self, parents: list, archive: list) -> None:
        self.parents = list(parents)

    def propose(self, prompts: list[str]) -> list[Proposal]:
        out = []
        for i, _ in enumerate(prompts):
            self.calls += 1
            parent = self.parents[i] if i < len(self.parents) else None
            for _ in range(12):
                if self.mode == "uniform":
                    g = sample_uniform(self.rng)
                    idea = compile_genome(g)[1]
                else:
                    pg = self.problem.genome_of(parent)
                    g = mutate(pg, self.rng)
                    idea = "mutation: " + describe_change(normalize(pg), g)
                if self.problem.check_program(self.problem.compose(compile_genome(g)[0])) is None:
                    break
            out.append(Proposal(genome_answer(g, idea), self.name, 0, 0.0))
        return out


# ---------------------------------------------------------------------------------------------------- the problem
TAU = 1e-4                    # escape: a case ending more than TAU below its converged start (as 6.4bp)
TARGET_N, TARGET_UNITS = 2400, 2_000_000
TARGET = ("The target: after this run, the best genomes are judged by a push at n = {n} heights (from converged n = {n} "
          "constructions) with a {units:,}-unit budget per start, about {ratio:.0f} times a graded case's {case:,} units "
          "at four times the cost per evaluation. A good strategy must use its whole budget: keep escaping to better "
          "basins long after a graded case would have ended, not only gain early.")
GENOME_DIRECTIONS = (
    ("moves", "", "which moves perturb the heights (their kinds, amplitudes, interval shares, knots), one or two"),
    ("polish", "", "beta_min, stages and iters: how wide, how sharp and how long each move's re-polish is"),
    ("acceptance", "", "greedy, threshold or Metropolis acceptance, and its temperature temp"),
    ("population and refresh", "", "the population size (and splicing members) and the periodic full polish of the best"),
    ("resolution schedule", "", "whether to explore at n / 2 first, and the share of the units kept for the fine phase"),
)
GENOME_SUBSTANTIVE = ("Start your answer with a line `IDEA: <one sentence>` naming the change and why it should help, then "
                      "give the genome.")
INSTRUCTION = ("Edit the genome to make a better search strategy: change one or more genes (a move, the polish, the "
               "acceptance, the population, the resolution schedule), staying inside the bounds. Reply with the complete "
               "edited genome as JSON in one ```json block: every gene, valid JSON, no comments. An unchanged copy is "
               "rejected; a genome that is not valid JSON or is outside the bounds is rejected without being run.")


def _rb(p) -> float:
    """A program's grade as the mean final R_b over the graded cases (lower is better)."""
    return -p.fitness


class SignedSearchGenome64b(SignedSearch64b):
    """6.4(b), strategy-genome mode (research/PREREG_64bg.md): proposals are genomes (see the module docstring)."""

    key = "6.4bg"
    title = ("signed autocorrelation inequality (b), upper bound on C'_6.4, by a search-strategy GENOME driving a fixed "
             "budgeted optimiser")
    answer_format = "genome"
    record_name = "6.4b_medha_genome"
    search_directions = GENOME_DIRECTIONS
    worked_guidance = ()
    archive_shown = 5
    tried_from_parent, tried_from_run = 5, 3

    # ------------------------------------------------------------------ the frame
    def seed_family(self, variant: str = "genome") -> str:
        return compile_genome(seed_genome())[0]

    def seed_program(self, variant: str = "genome") -> str:
        return self.compose(self.seed_family(variant))

    def seed_info(self, code: str) -> dict:
        """The loop's seed hook: a seed program's detail gets its genome."""
        return {"genome": seed_genome()} if code == self.seed_program() else {}

    def genome_of(self, program) -> dict:
        """A program's genome: the one stored with it, else the seed's (a run's seed, or no program)."""
        g = (getattr(program, "detail", None) or {}).get("genome")
        return normalize(g) if isinstance(g, dict) and not validate(g) else seed_genome()

    def answer_program(self, text: str, parent=None) -> tuple[str | None, str, str, dict]:
        """The loop's answer hook: (program, patch, reason, info). The genome is parsed and validated (a bad one is
        rejected here, before grading), compiled into the 6.4bp frame and stored in info["genome"]."""
        g, why = parse_answer(text)
        if g is None:
            return None, "full", why, {}
        info = {"genome": g}
        if parent is not None:
            info["genome_change"] = describe_change(self.genome_of(parent), g)
        return self.compose(compile_genome(g)[0]), "full", "", info

    def control_proposer(self, mode: str = "random", seed: int = 0):
        raise ValueError("6.4bg's no-model arms are --genome-control uniform (R) and --genome-control mutate (G)")

    def genome_proposer(self, mode: str = "uniform", seed: int = 0):
        return GenomeProposer(self, mode, seed)

    # ------------------------------------------------------------------ the LLM arm's prompt
    def case_lines(self, program) -> list[str]:
        out = []
        for c in (program.detail or {}).get("cases") or []:
            d = c.get("detail") or {}
            if not c.get("valid"):
                out.append(f"  {c.get('case')}: invalid ({str(c.get('reason'))[:80]})")
                continue
            out.append(f"  {c.get('case')}: start {d.get('start_value', math.nan):.7f}, final {c['value']:.7f} "
                       f"(gain {d.get('gain', 0.0):.2e}{', an escape' if d.get('gain', 0.0) > TAU else ''}), "
                       f"{d.get('units', math.nan):.0f} of {d.get('units_budget', math.nan):.0f} units, "
                       f"{d.get('polishes')} polishes" + (", time-capped" if d.get("time_capped") else "")
                       + (f", strategy error {d['strategy_error']}" if d.get("strategy_error") else ""))
        return out

    def archive_lines(self, st, parent) -> list[str]:
        from ..loop import _code_key

        seen, out = set(), []
        for p in sorted((p for p in st.programs if p.valid and p.patch != "promoted"), key=lambda p: (-p.fitness, p.id)):
            key = _code_key(p.code)
            if key in seen:
                continue
            seen.add(key)
            mark = " (the genome to edit)" if key == _code_key(parent.code) else (" (the seed)" if p.patch == "seed"
                                                                                  else "")
            out.append(f"- {_rb(p):.7f}{mark}: {json.dumps(self.genome_of(p))}")
            if len(out) == self.archive_shown:
                break
        return out

    @staticmethod
    def outcome(st, p, noise: float) -> str:
        """How a child fared, in a few words, in R_b terms (lower is better)."""
        from ..grading import identical_to_parent
        from ..loop import UNCHANGED

        if p.valid:
            par = st.by_id(p.parent) if p.parent is not None else None
            if par is None or not par.valid:
                return f"graded, mean final R_b {_rb(p):.7f}"
            if identical_to_parent(p):
                return f"graded exactly as its parent ({_rb(p):.7f}): the change had no effect"
            verdict = "beat its parent" if p.fitness > par.fitness + noise else "did not beat its parent"
            return f"{verdict} ({_rb(p):.7f} vs {_rb(par):.7f})"
        if p.reason == UNCHANGED:
            return "rejected: an unchanged copy of its parent"
        if p.reason.startswith("repeat of"):
            return "rejected: a repeat of an earlier genome"
        return f"rejected: {' '.join(p.reason.split())[:120]}"

    def tried_lines(self, st, parent, noise: float) -> list[str]:
        kids = [p for p in st.programs if p.patch in ("full", "diff") and p.parent is not None]
        mine = [p for p in kids if p.parent == parent.id][-self.tried_from_parent:]
        others = [p for p in kids if p.parent != parent.id][-self.tried_from_run:]
        out = []
        for p, whose in [(p, "this genome") for p in mine] + [(p, "another genome") for p in others]:
            change = p.detail.get("genome_change") or "(an answer that gave no valid genome)"
            out.append(f"from {whose}: {change} -> {self.outcome(st, p, noise)}")
        return out

    def build_prompt(self, st, parent, *, noise: float = 0.0, max_prompt_tokens: int = 0, substantive: bool = False,
                     tried=None, meta=(), direction: str = "", nonce: str = "", **_ignored) -> str:
        """The LLM arm's prompt (PREREG_64bg.md): the problem, the grammar (every gene, its bounds and meaning), how
        genomes are graded, the target, the top archive genomes with grades, the parent's genome with its grade and
        per-case statistics, and the instruction. The proposal-quality / small-model options that apply to a genome
        edit are honoured: tried (what this parent's latest children and the run's latest others changed, and how each
        fared), meta (lineage notes), substantive (an IDEA: line first), direction and nonce, max_prompt_tokens (the
        tried lines, then the archive, are cut first). The code-editing ones (hook mode, tolerant diffs, helpers,
        guidance, inspiration code or summaries) do not apply and are ignored."""
        from .. import prompt as prompts

        intro = self.prompt_block().split("\n\nYou do not write the optimiser.")[0]
        seed = next((p for p in st.programs if p.patch == "seed" and p.valid), None)
        best = max((p for p in st.programs if p.valid), key=lambda p: p.fitness, default=None)
        about = [
            intro,
            "You do not write code. A fixed search strategy template, driving a fixed budgeted optimiser, is configured "
            "by a GENOME: a JSON object of typed, bounded genes. A fixed compiler turns the genome into the strategy. "
            "The strategy keeps a population of up to `pop` solutions, starting from the case's start. Each round it "
            "picks a parent (the best member or a random one, 50/50), applies the move(s) in order, re-polishes the "
            "result (L-BFGS on a log-sum-exp soft maximum of R_b whose sharpness rises from beta_min to 1e8 over "
            "`stages` stages, at most `iters` steps a stage) and keeps it or not by the acceptance rule. It runs until "
            "the units are spent; the result is the best solution any step met.",
            "The genes (every one is required; numbers are used to 3 significant figures):\n" + grammar(),
            f"How a genome is graded: its strategy runs on {self.CASES} cases, each starting at a CONVERGED local "
            f"optimum of R_b at n = 600 (polishing alone gains nothing) with {self.units:,} units (one evaluation of m "
            "heights costs m / 600 units); its grade is the mean final R_b over the cases (lower is better). A case "
            f"escapes when it ends more than {TAU:g} below its start. Equally good genomes differ by about "
            f"{noise or self.grade_noise:.1g}.",
            TARGET.format(n=TARGET_N, units=TARGET_UNITS, ratio=TARGET_UNITS / self.units, case=self.units),
        ]
        g = self.genome_of(parent)
        head = (f"The genome to edit (mean final R_b {_rb(parent):.7f}" if parent.valid else
                f"The genome to edit (not graded: {parent.reason[:80]}")
        head += (f"; the seed's {_rb(seed):.7f}" if seed is not None and seed.id != parent.id else "")
        head += (f"; the best so far {_rb(best):.7f}" if best is not None else "") + "):"
        cases = self.case_lines(parent)
        par_block = f"{head}\n```json\n{json.dumps(g, indent=1)}\n```" + ("\nPer case:\n" + "\n".join(cases)
                                                                          if cases else "")
        tried_l = self.tried_lines(st, parent, noise) if tried is not None else []
        arch = self.archive_lines(st, parent)
        meta_l = list(meta or ())

        def make():
            parts = list(about)
            if arch:
                parts.append("The best genomes of this run so far (mean final R_b, lower is better):\n" + "\n".join(arch))
            parts.append(par_block)
            if meta_l:
                parts.append("What has worked in this run so far (from the lineage of every genome):\n"
                             + "\n".join(f"- {n}" for n in meta_l))
            if tried_l:
                parts.append("Already tried (the genome changes and what came of them); do not repeat these:\n"
                             + "\n".join(f"- {t}" for t in tried_l))
            if substantive:
                parts.append(GENOME_SUBSTANTIVE)
            if direction:
                parts.append(direction.strip())
            parts.append(INSTRUCTION)
            return prompts._tail(parts, nonce)

        text = make()
        while max_prompt_tokens and prompts.estimate_tokens(text) > max_prompt_tokens and (
                meta_l or len(tried_l) > 2 or len(arch) > 2):
            if meta_l:
                meta_l.pop()
            elif len(tried_l) > 2:
                tried_l.pop(0)
            else:
                arch.pop()
            text = make()
        return text


__all__ = ["SignedSearchGenome64b", "GenomeProposer", "GENOME_MODES", "GENES", "MOVES", "MOVE_PARAMS", "sample_uniform",
           "validate", "normalize", "mutate", "compile_genome", "seed_genome", "parse_answer", "describe_change",
           "gene_slots", "grammar", "REJECT_PREFIX", "TARGET_N", "TARGET_UNITS"]
