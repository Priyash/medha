"""The discovery track's foundations: the problem interface, problem 6.2's exact scorer, and the program runner."""

import math

import numpy as np
import pytest

from medha.core.runner import ProgramRunner
from medha.discovery.problem import SEARCH_ENTRY, Score
from medha.discovery.problems import PROBLEMS, get
from medha.discovery.problems.autocorrelation import autoconvolution, certify, ratio

P62 = get("6.2")


# ---------------------------------------------------------------- problem 6.2
def test_a_constant_function_scores_two_whatever_its_size_or_scale():
    for n in (1, 7, 600, 5000):
        assert P62.evaluate([3.5] * n).value == pytest.approx(2.0, abs=1e-12)
    assert P62.evaluate(P62.baseline()).value == pytest.approx(2.0)


def test_the_inverse_square_root_function_approaches_pi_over_two():
    """f(x) = (2x + 1/2)^(-1/2) on (-1/4, 1/4) gives exactly pi/2 (the paper, L752-755). Sampled at cell midpoints the
    step functions converge to it from above (slowly: f is singular at -1/4). Cell AVERAGES do not: the first cell's
    mass makes the first knot of f*f equal 2 for every n, so a search must not start from that discretisation."""
    def at(n):
        x = -0.25 + (np.arange(n) + 0.5) / (2 * n)
        return P62.evaluate(((2 * x + 0.5) ** -0.5).tolist()).value
    scores = [at(n) for n in (100, 1000, 10_000, 100_000)]
    assert all(a > b > math.pi / 2 for a, b in zip(scores, scores[1:]))
    assert scores[-1] == pytest.approx(math.pi / 2, abs=2e-3)


def test_the_fft_path_equals_the_direct_convolution_and_the_exact_certificate():
    rng = np.random.default_rng(0)
    a = rng.random(5000)
    assert np.allclose(autoconvolution(a), np.convolve(a, a), rtol=1e-11, atol=1e-9)
    b = rng.random(300)
    assert float(certify(b.tolist())) == pytest.approx(ratio(b), rel=1e-12)
    assert certify([1.0, 1.0]) == 2


def test_the_published_matolcsi_vinuesa_construction_scores_what_their_paper_says():
    """Their n = 208 coefficients (paper's appendix, data/constructions/): ||f*f||_inf = 1.50972..., exactly."""
    import json
    from pathlib import Path

    a = json.loads((Path(__file__).resolve().parents[1] / "data/constructions/6.2_matolcsi_vinuesa_n208.json").read_text())
    assert len(a) == 208 and sum(a) == pytest.approx(416 ** 0.5, abs=1e-6)
    assert P62.evaluate(a).value == pytest.approx(1.5097202, abs=1e-7)
    assert float(certify(a)) == pytest.approx(1.5097201507, abs=1e-9) and P62.prior_best == 1.50972


def test_our_certified_record_construction_beats_ttt_discover_exactly():
    """16 Dec 2026: L-BFGS with zero-refill, refining AlphaEvolve V2's published n = 1319 construction up to n = 21104.
    Integer heights, so the score is an exact rational: 1.5028014867 < 1.50286 (TTT-Discover, the previous record)."""
    import json
    from fractions import Fraction
    from pathlib import Path

    q = np.array(json.loads((Path(__file__).resolve().parents[1] / "data/constructions/6.2_record_n21104_int.json").read_text()),
                 dtype=np.int64)
    assert len(q) == 21104 and q.min() >= 0
    c = np.convolve(q, q)                                   # exact: products < 2^40, sums < 2^55
    exact = Fraction(2 * len(q) * int(c.max()), int(q.sum()) ** 2)
    assert exact == Fraction(112626325439866496, 74944246753021827)
    assert exact < Fraction(150286, 100000) and P62.evaluate(q.tolist()).value == pytest.approx(float(exact), abs=1e-12)


def test_the_n42208_construction_improves_the_record_exactly():
    """16 Dec 2026, later: continuation to n = 42208 and L-BFGS with beta raised to 1e8 (an agent's run); integer heights at
    scale 2^26. Exact: 1.5027841282 < 1.5028014867."""
    import json
    from fractions import Fraction
    from pathlib import Path

    q = json.loads((Path(__file__).resolve().parents[1] / "data/constructions/6.2_record_n42208_int.json").read_text())
    assert len(q) == 42208 and min(q) >= 0 and max(q) * sum(q) < 2**63          # int64 convolution is exact
    a = np.array(q, dtype=np.int64)
    exact = Fraction(2 * len(q) * int(np.convolve(a, a).max()), int(a.sum()) ** 2)
    assert exact == Fraction(5292610860892323536000, 3521870348350306081921)
    assert exact < Fraction(112626325439866496, 74944246753021827)


def test_the_n84416_construction_improves_the_record_exactly():
    """18 Dec 2026: the n = 42208 record doubled to n = 84416 and re-optimised from a blunt smoothing with a gentle 0.2%
    refill (scripts/eval/lbfgs_6_2.py), integer heights at 24 bits. Exact: 1.5027682281 < 1.5027841282; the referee's
    checker (research/verification/p62.py) gives the same fraction."""
    import json
    from fractions import Fraction
    from pathlib import Path

    q = json.loads((Path(__file__).resolve().parents[1] / "data/constructions/6.2_record_n84416_int.json").read_text())
    assert len(q) == 84416 and min(q) >= 0 and max(q) * sum(q) < 2**63
    a = np.array(q, dtype=np.int64)
    exact = Fraction(2 * len(q) * int(np.convolve(a, a).max()), int(a.sum()) ** 2)
    assert exact == Fraction(42021609166412792656, 27962801171302385025)
    assert exact < Fraction(5292610860892323536000, 3521870348350306081921)


def test_the_n168832_construction_improves_the_record_exactly():
    """18 Dec 2026, later: the n = 84416 record doubled to n = 168832 with the same gentle refill; 24-bit heights.
    Exact: 1.5027571268 < 1.5027682281; the referee's checker gives the same fraction."""
    import json
    from fractions import Fraction
    from pathlib import Path

    q = json.loads((Path(__file__).resolve().parents[1] / "data/constructions/6.2_record_n168832_int.json").read_text())
    assert len(q) == 168832 and min(q) >= 0 and max(q) * sum(q) < 2**63
    a = np.array(q, dtype=np.int64)
    exact = Fraction(2 * len(q) * int(np.convolve(a, a).max()), int(a.sum()) ** 2)
    assert exact == Fraction(177937471606225894528, 118407338379326150449)
    assert exact < Fraction(42021609166412792656, 27962801171302385025)


def test_a_record_is_judged_in_the_problems_direction():
    rng = np.random.default_rng(1)
    s = P62.evaluate((1 + 0.1 * rng.random(50)).tolist())
    assert s.valid and 1.0 < s.value < 2.1 and s.detail["steps"] == 50
    assert P62.beats(1.50) and not P62.beats(1.5032) and not P62.beats(1.50286) and not P62.beats(1.6)
    assert P62.fitness(Score(True, 1.6)) > P62.fitness(Score(True, 1.7)) > P62.fitness(Score.invalid("x"))


@pytest.mark.parametrize("bad", [[], [-1.0, 2.0], [0.0, 0.0], [1.0, float("nan")], ["a", "b"], "1,2", [[1.0], [2.0]],
                                 [1.0] * (__import__("medha.discovery.problems.autocorrelation", fromlist=["MAX_STEPS"]).MAX_STEPS + 1)])
def test_invalid_constructions_are_refused_with_a_reason(bad):
    s = P62.evaluate(bad)
    assert not s.valid and s.reason and math.isnan(s.value)


def test_the_prompt_states_the_problem_and_shows_hints_only_when_asked():
    plain, hinted = P62.prompt_block(), P62.prompt_block(hints=True)
    assert "1.50972" in plain and "1.50286" in plain and SEARCH_ENTRY in plain and "Hint:" not in plain
    assert hinted.count("Hint:") == len(P62.hints) == 6
    assert {"6.2", "6.6", "6.59", "6.42", "6.60", "6.61"} <= set(PROBLEMS)
    with pytest.raises(ValueError):
        get("9.99")


# ---------------------------------------------------------------- the program runner
RUN = ProgramRunner()

LOCAL_SEARCH = '''
import numpy as np, time

def search(best, budget_s, seed):
    rng = np.random.default_rng(seed)
    a = np.array(best, dtype=float)
    def r(x):
        c = np.convolve(x, x)
        return 2 * len(x) * c.max() / x.sum() ** 2
    cur, t0 = r(a), time.time()
    while time.time() - t0 < budget_s:
        b = np.clip(a + 0.05 * rng.standard_normal(len(a)), 0, None)
        if b.sum() > 0 and r(b) < cur:
            a, cur = b, r(b)
    return a.tolist()
'''


def test_a_numpy_search_program_runs_and_its_result_is_scored_by_the_problem():
    out = RUN.call(LOCAL_SEARCH, SEARCH_ENTRY, [[1.0] * 40, 1.0, 0], budget_s=1.0)
    assert out.ok, out.reason
    s = P62.evaluate(out.value)
    assert s.valid and s.value < 1.95 and out.seconds < 1.0 + 5.0      # local search beats the constant start


@pytest.mark.parametrize("src, why", [
    ("import os\ndef search(b, t, s):\n    return os.listdir('/')", "not allowed"),
    ("def search(b, t, s):\n    return open('/etc/hosts').read()", "TypeError"),        # open is gone
    ("def search(b, t, s):\n    return [float('nan')]", "not JSON"),
    ("def search(b, t, s):\n    raise RuntimeError('boom')", "boom"),
    ("def other(b, t, s):\n    return b", "no function search"),
    ("def search(b, t, s)\n    return b", "SyntaxError"),
])
def test_bad_programs_fail_with_a_reason_and_never_crash_the_runner(src, why):
    out = RUN.call(src, SEARCH_ENTRY, [[1.0], 1.0, 0], budget_s=2.0)
    assert not out.ok and why in out.reason, out.reason


def test_a_program_that_overruns_its_budget_is_killed():
    out = RUN.call("def search(b, t, s):\n    while True:\n        pass", SEARCH_ENTRY, [[1.0], 0.5, 0], budget_s=0.5)
    assert not out.ok and ("timed out" in out.reason or "killed" in out.reason) and out.seconds < 8


def test_a_program_cannot_write_files(tmp_path):
    target = tmp_path / "leak.txt"
    src = f"import numpy as np\ndef search(b, t, s):\n    np.save({str(target)!r}, np.zeros(3))\n    return b"
    out = RUN.call(src, SEARCH_ENTRY, [[1.0], 1.0, 0], budget_s=2.0)
    assert not out.ok and not target.exists() and not (tmp_path / "leak.txt.npy").exists()
