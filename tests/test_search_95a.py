"""95a (Tao's constants repository, ring loading) vs our 6.61, and the 95a search helpers in scripts/eval/search_95a.py."""

from __future__ import annotations

import itertools
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "eval"))

from medha.discovery.problems.ring_loading import alpha_brute, alpha_exact  # noqa: E402
pytest.importorskip("scipy", reason="search_95a uses scipy.optimize.linprog (the discovery extra)")
from search_95a import rationalise, scan, scan_int  # noqa: E402


def alpha_every_k(u, v):
    """95a's reading: |sum_{i<=k} z_i - sum_{i>k} z_i| <= alpha for every k = 0..m (k = 0 and k = m both give |S|)."""
    u = [Fraction(x) for x in u]
    v = [Fraction(x) for x in v]
    best = None
    for z in itertools.product(*[(vi, -ui) for ui, vi in zip(u, v)]):
        S = sum(z)
        P = [Fraction(0)] + list(itertools.accumulate(z))
        val = max(abs(2 * P[k] - S) for k in range(len(z) + 1))
        best = val if best is None or val < best else best
    return best


def _random_instance(rng, m, D):
    U = rng.integers(0, D + 1, m)
    V = np.array([rng.integers(0, D - x + 1) for x in U])
    return U, V


def test_95a_reading_equals_6_61_with_a_zero_pair_appended_and_never_exceeds_it():
    """The constant is the same: an instance's 95a value at m is our 6.61 value at m + 1 with (0, 0) appended, and our
    value at m is a lower bound for its 95a value (so 6.61 certificates are valid 95a lower bounds)."""
    rng = np.random.default_rng(0)
    for m in range(2, 8):
        for _ in range(4):
            U, V = _random_instance(rng, m, 16)
            u = [Fraction(int(a), 16) for a in U]
            v = [Fraction(int(b), 16) for b in V]
            ours = alpha_brute(u, v)
            theirs = alpha_every_k(u, v)
            assert ours <= theirs
            assert alpha_brute(u + [Fraction(0)], v + [Fraction(0)]) == theirs


def test_float_and_integer_scans_match_the_exact_scorer():
    rng = np.random.default_rng(1)
    for m in (5, 9, 12):
        U, V = _random_instance(rng, m, 32)
        exact, _ = alpha_exact(U, V, 32)
        a, zs = scan(U / 32.0, V / 32.0, float(exact) + 1e-9, 10)
        assert abs(a - float(exact)) < 1e-12 and zs
        a_int, count = scan_int(U, V)
        assert Fraction(a_int, 32) == exact and count >= 1
        z = zs[0]                                       # a reported minimiser attains alpha
        c = [V[i] if (z >> i) & 1 else -U[i] for i in range(m)]
        P = np.cumsum(c)
        assert Fraction(int(np.abs(2 * P[:-1] - P[-1]).max()), 32) == exact


def test_rationalise_recovers_a_small_denominator_instance():
    rng = np.random.default_rng(2)
    U, V = _random_instance(rng, 10, 16)
    exact, _ = alpha_exact(U, V, 16)
    got, cons = rationalise(U / 16.0, V / 16.0, float(exact))
    assert got == exact
    assert all(a + b <= cons["den"] for a, b in zip(cons["u"], cons["v"]))
