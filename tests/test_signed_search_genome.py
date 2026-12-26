"""Strategy-genome mode for 6.4(b) (problems/signed_search_genome.py, problem 6.4bg; research/PREREG_64bg.md): the genome's
sampler, validator, mutation and compiler, the 6.4bp random-strategy control unchanged by the refactor, answer parsing,
the LLM arm's prompt, the loop hooks and the graded-children cap, and the plan rungs. No model, no long runs."""

from __future__ import annotations

import hashlib
import json
import random
from dataclasses import replace

import pytest

from medha.compute import RUNGS, rung, studies
from medha.core.runner import RunResult
from medha.discovery.evaluate import Evaluator
from medha.discovery.loop import OVER_CAP, Loop, LoopConfig, graded_children
from medha.discovery.problems import get
from medha.discovery.problems import signed_search_genome as sg
from medha.discovery.propose import ScriptedProposer

P = get("6.4bg")
SMALL = sg.SignedSearchGenome64b(units=60)        # same cases and grading, a tiny budget: fast


class InlineRunner:
    """ProgramRunner's interface, in this process (as tests/test_graded_fitness.py)."""

    def call(self, src, entry, args, budget_s):
        ns = {}
        try:
            exec(compile(src, "<program>", "exec"), ns)
            return RunResult(True, ns[entry](*args), "", 0.01)
        except Exception as e:                       # noqa: BLE001
            return RunResult(False, None, f"{type(e).__name__}: {e}", 0.01)


def loop(proposer, **cfg) -> Loop:
    c = LoopConfig(**{"islands": 1, "children_per_island": 2, "generations": 50, "fitness": "graded",
                      "selection": "puct", "workers": 2, "seed_programs": (SMALL.seed_program(),), **cfg})
    return Loop(SMALL, proposer, c, evaluator=Evaluator(SMALL, runner=InlineRunner(), budget_s=60, smoke_s=0.5))


def changed_genes(a: dict, b: dict) -> int:
    """Genes that differ: top-level genes, plus per move position 1 for an added / removed / swapped move, else its
    changed parameters."""
    n = sum(a[k] != b[k] for k in sg.TOP)
    for j in range(max(len(a["moves"]), len(b["moves"]))):
        x = a["moves"][j] if j < len(a["moves"]) else None
        y = b["moves"][j] if j < len(b["moves"]) else None
        if x is None or y is None or x["kind"] != y["kind"]:
            n += x != y
        else:
            n += sum(x[p] != y[p] for p in sg.MOVE_PARAMS[x["kind"]])
    return n


# ---------------------------------------------------------------------------------------------------- the grammar
def test_registered_with_the_same_engine_cases_and_grading_as_6_4bp():
    bp = get("6.4bp")
    assert P.key == "6.4bg" and P.answer_format == "genome" and P.prefix == bp.prefix
    assert [c.name for c in P.benchmark()] == [c.name for c in bp.benchmark()] and P.units == bp.units
    assert P.grade_noise == bp.grade_noise and P.default_budget_s == bp.default_budget_s
    assert P.check_program(P.seed_program()) is None and bp.check_program(P.seed_program()) is None


def test_uniform_samples_are_valid_canonical_compile_and_pass_the_frame_checks():
    r = random.Random(3)
    for i in range(400):
        g = sg.sample_uniform(r)
        assert sg.validate(g) == [] and sg.normalize(g) == g
        block, what = sg.compile_genome(g)
        assert what.startswith("random strategy:")
        if i < 150:
            assert P.check_program(P.compose(block)) is None
        assert sg.compile_genome(json.loads(json.dumps(g))) == (block, what)        # survives a JSON round trip


def test_uniform_sampling_covers_every_gene_and_value():
    r = random.Random(0)
    gs = [sg.sample_uniform(r) for _ in range(4000)]
    seen = {k: {json.dumps(g[k]) for g in gs} for k in ("beta_min", "iters", "accept", "pop", "refresh", "coarse")}
    assert seen["beta_min"] == {json.dumps(x) for x in sg.BETA_MIN} and seen["iters"] == {json.dumps(x) for x in sg.ITERS}
    assert seen["accept"] == {json.dumps(x) for x in sg.ACCEPT} and seen["pop"] == {"1", "2", "4"}
    assert seen["refresh"] == {"0", "5", "10", "20"} and seen["coarse"] == {"true", "false"}
    assert {g["stages"] for g in gs} == set(range(3, 17))
    assert {len(g["moves"]) for g in gs} == {1, 2}
    for j in (0, 1):
        assert {g["moves"][j]["kind"] for g in gs if len(g["moves"]) > j} == set(sg.MOVES)
    moves = [m for g in gs for m in g["moves"]]
    assert {m["knots"] for m in moves if "knots" in m} == set(sg.KNOTS)
    for name, (lo, hi) in (("amp", sg.AMP), ("frac", sg.FRAC)):
        xs = [m[name] for m in moves if name in m]
        assert lo <= min(xs) < lo * 1.3 and hi / 1.3 < max(xs) <= hi
    for name, (lo, hi) in (("temp", sg.TEMP), ("coarse_left", sg.COARSE_LEFT)):
        xs = [g[name] for g in gs]
        assert lo <= min(xs) < lo * 1.3 and hi / 1.3 < max(xs) <= hi
    share = sum(g["coarse"] for g in gs) / len(gs)
    assert 0.17 < share < 0.23                                      # the 6.4bp control's 0.2
    assert all(g["pop"] >= 2 for g in gs if any(m["kind"] == "splice" for m in g["moves"]))


def test_the_6_4bp_random_control_gives_the_same_strategies_as_before_the_refactor():
    """The hash of the 6.4bp control's answers (seeds 0-9, 20 each) as computed BEFORE the grammar moved to
    signed_search_genome (24 Dec 2026): the refactor must not change a 6.4bp R run."""
    bp = get("6.4bp")
    h = hashlib.sha256()
    for s in range(10):
        for pr in bp.control_proposer("random", seed=s).propose(["p"] * 20):
            h.update(pr.text.encode())
    assert h.hexdigest() == "5b3fff77e2487f5fa40369db6760841b08858d90d33b55c67e2616d572b229c8"


def test_seed_genome_is_the_6_4bp_seed_configuration():
    g = sg.seed_genome()
    assert sg.validate(g) == [] and sg.normalize(g) == g
    assert g["moves"] == [{"kind": "iso", "amp": 0.01}] and (g["beta_min"], g["stages"], g["iters"]) == (3e3, 9, 400)
    assert (g["accept"], g["pop"], g["refresh"], g["coarse"]) == ("greedy", 1, 0, False)
    block = sg.compile_genome(g)[0]
    assert "AMP0 = 0.01" in block and "BETA_MIN = 3e+03" in block and "w < v_par" in block
    assert P.seed_program() == P.compose(block) and P.seed_info(P.seed_program()) == {"genome": g}
    assert P.seed_info("anything else") == {}


def test_mutate_changes_one_or_two_genes_and_can_add_remove_and_swap_moves():
    r = random.Random(5)
    adds = removes = swaps = 0
    counts = set()
    for i in range(3000):
        g = sg.sample_uniform(r) if i % 2 else sg.seed_genome()
        m = sg.mutate(g, r)
        assert sg.validate(m) == [] and m != g and sg.normalize(m) == m
        n = changed_genes(g, m)
        forced = g["pop"] == 1 and m["pop"] == 2 and any(x["kind"] == "splice" for x in m["moves"])
        assert 1 <= n <= 2 + forced, (g, m)
        counts.add(n - forced)
        adds += len(m["moves"]) > len(g["moves"])
        removes += len(m["moves"]) < len(g["moves"])
        swaps += len(m["moves"]) == len(g["moves"]) and [x["kind"] for x in m["moves"]] != [x["kind"] for x in g["moves"]]
    assert counts == {1, 2} and adds and removes and swaps
    a, b = sg.mutate(sg.seed_genome(), random.Random(9)), sg.mutate(sg.seed_genome(), random.Random(9))
    assert a == b                                                   # deterministic per seed


def test_describe_change_names_the_genes():
    g = sg.seed_genome()
    m = dict(g, stages=12, moves=g["moves"] + [{"kind": "reset", "frac": 0.1}])
    text = sg.describe_change(g, m)
    assert "stages 9 -> 12" in text and "added move 2" in text and sg.describe_change(g, g) == "no change"


# ---------------------------------------------------------------------------------------------------- answers
def answer(g, prefix="IDEA: try it\n") -> str:
    return f"{prefix}```json\n{json.dumps(g)}\n```"


def test_parse_answer_takes_the_last_json_block_and_canonicalises_it():
    g = dict(sg.seed_genome(), stages=12, temp=1.23456e-6)
    got, why = sg.parse_answer("the parent:\n" + answer(sg.seed_genome(), "") + "\nmine:\n" + answer(g, ""))
    assert why == "" and got["stages"] == 12 and got["temp"] == 1.23e-6
    got, why = sg.parse_answer(answer(dict(g, stages=12.0)))                 # an integral float is an integer
    assert why == "" and got["stages"] == 12 and isinstance(got["stages"], int)


BAD = [
    (lambda g: dict(g, stages=2), "stages"),
    (lambda g: dict(g, stages=9.5), "stages"),
    (lambda g: dict(g, pop=3), "pop"),
    (lambda g: dict(g, pop=True), "pop"),
    (lambda g: dict(g, beta_min="3000"), "beta_min"),
    (lambda g: dict(g, temp=1e-3), "temp"),
    (lambda g: dict(g, coarse="no"), "coarse"),
    (lambda g: dict(g, coarse_left=0.5), "coarse_left"),
    (lambda g: dict(g, accept="annealing"), "accept"),
    (lambda g: dict(g, moves=[{"kind": "iso", "amp": 0.5}]), "amp"),
    (lambda g: dict(g, moves=[{"kind": "iso", "amp": 0.01, "frac": 0.1}]), "no parameter"),
    (lambda g: dict(g, moves=[{"kind": "interval", "amp": 0.01}]), "needs 'frac'"),
    (lambda g: dict(g, moves=[{"kind": "smooth", "amp": 0.01, "knots": 5}]), "knots"),
    (lambda g: dict(g, moves=[{"kind": "jump"}]), "kind"),
    (lambda g: dict(g, moves=[]), "1 or 2"),
    (lambda g: dict(g, moves=[{"kind": "iso", "amp": 0.01}] * 3), "1 or 2"),
    (lambda g: dict(g, moves=[{"kind": "iso", "amp": 0.01}, {"kind": "iso", "amp": 0.02}]), "different kinds"),
    (lambda g: dict(g, moves=[{"kind": "splice"}]), "pop >= 2"),
    (lambda g: {k: v for k, v in g.items() if k != "iters"}, "missing gene 'iters'"),
    (lambda g: dict(g, speed=3), "unknown gene"),
]


@pytest.mark.parametrize("edit, why", BAD)
def test_out_of_bounds_genomes_are_rejected(edit, why):
    g, reason = sg.parse_answer(answer(edit(sg.seed_genome())))
    assert g is None and reason.startswith(sg.REJECT_PREFIX) and why in reason


@pytest.mark.parametrize("text", ["no block at all", "```json\n{\"moves\": [}\n```", "```json\n[1, 2]\n```",
                                  "```python\ndef strategy(eng, rng):\n    pass\n```"])
def test_malformed_answers_are_rejected(text):
    g, reason = sg.parse_answer(text)
    assert g is None and reason.startswith(sg.REJECT_PREFIX)


def test_answer_program_compiles_into_the_frame_and_keeps_the_genome():
    g = dict(sg.seed_genome(), iters=100)
    code, patch, why, info = P.answer_program(answer(g))
    assert why == "" and patch == "full" and P.check_program(code) is None and info["genome"] == sg.normalize(g)
    code, patch, why, info = P.answer_program("```json\n{}\n```")
    assert code is None and why.startswith(sg.REJECT_PREFIX) and info == {}


def test_genome_proposers_answer_in_json_and_are_deterministic():
    from medha.discovery.state import Program

    seed = Program(0, P.seed_program(), 0, None, 0, detail={"genome": sg.seed_genome()})
    for mode in sg.GENOME_MODES:
        prop = P.genome_proposer(mode, seed=4)
        prop.set_context([seed, seed], [seed])
        texts = [pr.text for pr in prop.propose(["p", "p"])]
        again = P.genome_proposer(mode, seed=4)
        again.set_context([seed, seed], [seed])
        assert texts == [pr.text for pr in again.propose(["p", "p"])]
        for t in texts:
            g, why = sg.parse_answer(t)
            assert why == "" and t.startswith("IDEA: ")
            if mode == "mutate":
                assert 1 <= changed_genes(sg.seed_genome(), g) <= 3
    with pytest.raises(ValueError):
        P.genome_proposer("random")
    with pytest.raises(ValueError):
        P.control_proposer("random")


# ---------------------------------------------------------------------------------------------------- the loop
def test_a_mutation_run_grades_children_stores_genomes_and_stops_at_max_graded():
    lp = loop(P.genome_proposer("mutate", seed=2), max_graded=5)
    st = lp.run(log=lambda *_: None)
    kids = graded_children(st)
    assert len(kids) == 5 and lp.done(st)
    for p in kids:
        g = p.detail["genome"]
        assert sg.validate(g) == [] and p.code == SMALL.compose(sg.compile_genome(g)[0]) and p.detail["genome_change"]
        assert len(p.detail["cases"]) == 3 and p.model == "genome-control-mutate"
    seeds = [p for p in st.programs if p.patch == "seed"]
    assert seeds and seeds[0].detail["genome"] == sg.seed_genome()
    over = [p for p in st.programs if p.reason == OVER_CAP]
    assert all(not p.detail.get("cases") for p in over)


def test_invalid_llm_genomes_are_rejected_before_grading():
    good = answer(dict(sg.seed_genome(), stages=5))
    bad = answer(dict(sg.seed_genome(), stages=99))
    lp = loop(ScriptedProposer([good, bad]), generations=1)
    st = lp.run(log=lambda *_: None)
    kids = [p for p in st.programs if p.patch == "full"]
    ok = [p for p in kids if not p.reason]
    rej = [p for p in kids if p.reason.startswith(sg.REJECT_PREFIX)]
    assert len(ok) == 1 and len(rej) == 1 and ok[0].detail["cases"] and not rej[0].detail.get("cases")
    assert rej[0].code == "" and graded_children(st) == ok


def test_the_llm_prompt_has_the_grammar_parent_cases_archive_and_target():
    lp = loop(P.genome_proposer("uniform", seed=1), max_graded=6)
    st = lp.run(log=lambda *_: None)
    par = max((p for p in st.programs if p.valid), key=lambda p: p.fitness)
    text = SMALL.build_prompt(st, par, noise=2e-6, max_prompt_tokens=3800, substantive=True, tried=["x"],
                              direction="Direction for this answer: change the polish.", nonce="g1.c0.abc")
    for gene in sg.KEYS:
        assert gene in text
    for kind in sg.MOVES:
        assert f'"{kind}"' in text
    assert json.dumps(SMALL.genome_of(par), indent=1) in text and "Per case:" in text and "polishes" in text
    assert "2,000,000-unit" in text and "n = 2400" in text and "```json" in text and "IDEA:" in text
    assert text.count("\n- ") >= 5 and "Already tried" in text and text.rstrip().endswith("on its own.)")
    assert "EVOLVE-BLOCK" not in text and "def strategy" not in text
    from medha.discovery import prompt as prompts
    assert prompts.estimate_tokens(text) <= 3800
    lp2 = Loop(SMALL, ScriptedProposer(["x"]), replace(lp.cfg, directions=True, feedback=True, substantive=True,
                                                         max_prompt_tokens=3800, inspiration_mode="summary"),
               evaluator=lp.evaluator)
    kids = lp2.node_prompt(st, lp2.node_select(st))
    assert all("The genes" in k.prompt and "Direction for this answer" in k.prompt for k in kids)


# ---------------------------------------------------------------------------------------------------- the plan
def test_the_6_4bg_rungs_resolve_and_cover_seeds_31_to_35_once():
    canary = rung("search-canary-6.4bg-qwen3-32b-awq")
    assert canary.steps[0].cycles == 2 and canary.steps[0].problem == "6.4bg"
    seeds = []
    for name in ("search-6.4bg-qwen3-32b-awq", "search-6.4bg-qwen3-32b-awq-b", "search-6.4bg-qwen3-32b-awq-c"):
        r = rung(name)
        assert name in studies.names() and name in RUNGS
        for s in r.steps:
            argv = s.argv()
            seeds += list(s.seeds)
            assert s.problem == "6.4bg" and s.minutes == 210 and (s.islands, s.children, s.selection) == (2, 2, "puct")
            for flag in (["--max-tokens", "1200"], ["--max-graded", "100"], ["--fitness", "graded"],
                         ["--seed-program", "problem"]):
                i = argv.index(flag[0])
                assert argv[i:i + 2] == flag
            assert "--small-model" in argv and "--proposal-quality" in argv
    assert sorted(seeds) == [31, 32, 33, 34, 35]


def test_run_stops_when_every_recent_program_fails_with_an_import_error():
    from types import SimpleNamespace

    from medha.discovery.loop import ENV_FAIL_RUN, environment_broken
    bad = [SimpleNamespace(reason="ModuleNotFoundError: No module named 'numpy'")] * ENV_FAIL_RUN
    assert "numpy" in environment_broken(SimpleNamespace(programs=bad))
    rep = SimpleNamespace(reason="repeat of an earlier program")
    assert "numpy" in environment_broken(SimpleNamespace(programs=[x for b_ in bad for x in (b_, rep)]))
    ok = bad[:-1] + [SimpleNamespace(reason="")]
    assert environment_broken(SimpleNamespace(programs=ok)) == ""
    assert environment_broken(SimpleNamespace(programs=bad[:3])) == ""
