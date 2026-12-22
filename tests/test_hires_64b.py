"""The high-resolution tools for 6.4(b): scripts/eval/certify_64b_fast.py (exact certificate by NTT + CRT) against
signed_autocorrelation.exact_ratios, and scripts/eval/hires_64b.py's objective/gradient against lbfgs_6_4.py's."""

from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import importlib.util

import pytest

import certify_64b_fast as cf
import hires_64b as hr
import lbfgs_6_4 as lb
from medha.discovery.problems.signed_autocorrelation import exact_ratios, ratios

ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT / "data" / "constructions").glob("6.4b_*.json"))
BEST = ROOT / "data" / "constructions" / "6.4b_medha_search_R_s21_n1200.json"


def heights(path):
    return cf.load(path)


# ---------------------------------------------------------------------------------------------- the certifier --

@pytest.mark.parametrize("path", FILES, ids=lambda p: p.name)
def test_certifier_matches_exact_ratios_on_every_construction(path):
    h = heights(path)
    r = cf.certify(h)
    assert (r["R_a"], r["R_b"]) == exact_ratios(h)
    assert r["all_lags_checked"]


def _random_cases():
    rng = np.random.default_rng(7)
    yield "positive", rng.uniform(0.0, 1.0, 1000).tolist()
    yield "signed", (rng.standard_normal(1501) + 0.2).tolist()
    yield "tiny_and_huge", np.concatenate([rng.standard_normal(200) * 1e-250, rng.uniform(1e-30, 1e-20, 50),
                                           rng.standard_normal(30) * 1e150, [1.0, -3.0, 5e-324]]).tolist()
    sparse = np.zeros(700)
    sparse[rng.integers(0, 700, 40)] = rng.standard_normal(40)
    sparse[0] = 2.0
    yield "sparse_with_zeros", sparse.tolist()
    yield "ints", rng.integers(-10**6, 10**6, 600).tolist()
    yield "big_ints", [int(x) * 10**40 + 1 for x in rng.integers(-1000, 1000, 300)] + [7]
    yield "single", [0.3]
    yield "two", [1.0, -0.25]


@pytest.mark.parametrize("name,h", list(_random_cases()), ids=[c[0] for c in _random_cases()])
def test_certifier_matches_exact_ratios_on_random_heights(name, h):
    r = cf.certify(h)
    assert (r["R_a"], r["R_b"]) == exact_ratios(h)
    if len(h) > 1:                                     # a disjoint prime set gives the same certificate
        r2 = cf.certify(h, prime_offset=len(r["primes"]), all_max=0)
        assert not set(r2["primes"]) & set(r["primes"])
        assert (r2["R_a"], r2["R_b"]) == (r["R_a"], r["R_b"])


def test_ntt_autoconvolution_is_exact_modulo_p():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 64, 257):
        q = rng.integers(0, 1 << 30, n)
        N = 1 << max(1, (2 * n - 2).bit_length())
        for p, g in itertools.islice(cf.ntt_primes(N.bit_length() - 1), 2):
            got = cf.autoconv_mod(np.asarray(q % p, dtype=np.uint64), p, g, N, 2 * n - 1)
            want = [x % p for x in np.convolve(q.astype(object), q.astype(object))]
            assert got.tolist() == want


def test_decimal_up_rounds_up():
    assert cf.decimal_up(Fraction(14521899859, 10**10), 10) == "1.4521899859"
    assert cf.decimal_up(Fraction(14521899859, 10**10) + Fraction(1, 10**30), 10) == "1.4521899860"


def test_certifier_cli(tmp_path, capsys):
    out = tmp_path / "c.json"
    cf.main([str(BEST), "--quiet", "--json", str(out)])
    text = capsys.readouterr().out
    assert "(b) C'_6.4 <= 1.4521899860" in text and "IDENTICAL" in text
    assert json.loads(out.read_text())[0]["R_b_up10"] == "1.4521899860"


# ---------------------------------------------------------------------------------------------- the optimiser --

@pytest.mark.parametrize("absolute", [False, True])
@pytest.mark.parametrize("fft", ["numpy", pytest.param("scipy", marks=pytest.mark.skipif(
    importlib.util.find_spec("scipy") is None, reason="the --fft scipy backend needs scipy"))])
def test_objective_and_gradient_match_lbfgs_6_4(absolute, fft):
    rng = np.random.default_rng(3)
    best = np.asarray(heights(BEST))
    for a in (rng.standard_normal(300) + 0.5, best / best.sum() * len(best)):
        n = len(a)
        O, C = hr.Objective(n, absolute, fft=fft), lb.Conv(n)
        for beta in (30.0, 300.0, 1e3):
            f1, g1, m1 = O.fg(a, beta)
            f2, g2, m2 = lb.fg(a, beta, C, absolute)
            assert abs(f1 / f2 - 1) < 1e-12 and abs(m1 / m2 - 1) < 1e-12
            assert np.abs(g1 - g2).max() <= 1e-12 * np.abs(g2).max()


def test_gradient_finite_differences():
    rng = np.random.default_rng(4)
    n, beta = 400, 1e3
    a = rng.standard_normal(n) + 0.6
    for absolute in (False, True):
        O = hr.Objective(n, absolute)
        _, g, _ = O.fg(a, beta)
        for _ in range(3):
            d = rng.standard_normal(n)
            eps = 1e-6
            fd = (O.fg(a + eps * d, beta)[0] - O.fg(a - eps * d, beta)[0]) / (2 * eps)
            assert abs(fd - g @ d) <= 1e-6 * np.abs(g).sum() * np.abs(d).max()


def test_fast_len():
    for m in (1, 2, 7, 1199, 2399, 19999, 1999999):
        L = hr.fast_len_235(m)
        assert L >= m and L <= 1 << max(0, (m - 1).bit_length())
        k = L
        for p in (2, 3, 5):
            while k % p == 0:
                k //= p
        assert k == 1


def test_mult_preserves_R_exactly():
    h = heights(BEST)
    ra, rb = exact_ratios(h)
    for K in (2, 3):
        rep = np.repeat(np.asarray(h), K).tolist()
        assert exact_ratios(rep) == (ra, rb)
        assert cf.exact_ratios_fast(rep) == (ra, rb)


def test_cli_mult_and_short_run_improves(tmp_path):
    out = tmp_path / "r.json"
    base = ratios(heights(BEST))[1]
    d = hr.main(["--init", str(BEST), "--mult", "2", "--seconds", "0", "--out", str(out)])
    assert d["n"] == 2400 and abs(d["R_b_float"] / base - 1) < 1e-12          # the start, unchanged
    d = hr.main(["--init", str(BEST), "--mult", "2", "--bmin", "3e5", "--bmax", "1e8", "--nb", "4", "--iters", "60",
                 "--polish-iters", "100", "--seconds", "8", "--out", str(out)])
    saved = json.loads(out.read_text())
    assert saved["n"] == 2400 and saved["R_b_float"] == d["R_b_float"] <= base
    assert len(saved["heights"]) == 2400 and max(abs(x) for x in saved["heights"]) == 1.0


def test_resample_keeps_the_function_on_a_multiple():
    h = np.asarray(heights(BEST))
    from medha.discovery.problems.signed_refine import resample
    assert np.array_equal(resample(h, 2 * len(h)), np.repeat(h, 2))
