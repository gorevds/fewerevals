"""Finite permutation laws, correction levels and examples from the paper."""

from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from math import comb

import pytest

from fewerevals import calibration
from fewerevals.calibration import (
    boundary,
    effective_level,
    grid_level,
    grid_risks,
    lookup,
    marginal_level,
    mass,
)
from fewerevals.core import evidence

RULES = ("hochberg", "cal-hochberg", "pooled", "cal-pooled")
BETA = Q(1, 100)


def _enumerate_law(n, h, total_failures):
    law = Counter()
    for failures in combinations(range(1, n + 1), total_failures):
        p, x = Q(1), 0
        for t in range(1, failures[h - 1]):
            x += t in failures
            p = min(p, evidence(n, h, t, x))
        law[p] += 1
    return law


def test_distribution_against_all_orders():
    for n in range(1, 9):
        for h in range(1, n + 1):
            law = _enumerate_law(n, h, h)
            design = n, h
            raw, cdf = boundary(design)
            assert raw == (0, *sorted(law))
            assert cdf[0] == 0 and cdf[-1] == 1
            total = 0
            for i, score in enumerate(raw[1:], 1):
                total += law[score]
                assert cdf[i] == Q(total, comb(n, h))
                assert cdf[i] <= score
                for calibrated, scale in ((False, raw), (True, cdf)):
                    assert mass(design, scale[i], calibrated) == cdf[i]
                    middle = (scale[i] + scale[i - 1]) / 2
                    assert mass(design, middle, calibrated) == cdf[i - 1]


def test_boundary_dominates_every_heavier_row():
    for n in range(2, 9):
        for h in range(1, n):
            raw, cdf = boundary((n, h))
            for failures in range(h + 1, n + 1):
                law = _enumerate_law(n, h, failures)
                assert set(law) <= set(raw[1:])
                count = 0
                for score, bound in zip(raw, cdf):
                    count += law[score]
                    assert Q(count, comb(n, failures)) <= bound


def test_distinct_scales_on_heterogeneous_rows():
    z = Q(5, 44)
    assert mass((9, 1), z) == Q(1, 9)
    assert mass((5, 2), z) == Q(1, 10)
    grid = boundary((5, 2))
    assert lookup(grid, Q(1, 10)) == 0
    assert lookup(grid, Q(1, 10), True) == Q(1, 10)
    assert lookup(grid, 0) == 0 and lookup(grid, 1) == 1


def test_grid_example_from_paper():
    d = (18, 5)
    low, high = Q(5, 534), Q(50, 5131)
    raw, cdf = boundary(d)
    assert raw[2:6] == (Q(5, 4781), Q(4, 1115), low, high)
    assert tuple(p * 8568 for p in cdf[2:6]) == (6, 21, 56, 66)
    safe = (Q(1, 153), Q(11, 1224), Q(151, 17136))
    unsafe = (Q(11, 1428), Q(29, 2856), Q(19, 1904))
    assert grid_risks(d, 3, low, "hochberg") == safe
    for level in high, BETA:
        assert grid_risks(d, 3, level, "hochberg") == unsafe
    assert max(safe) <= BETA < max(unsafe)
    for rule in RULES:
        chosen = effective_level([d] * 3, BETA, rule, "marginal-grid")
        assert chosen == (low if rule == "hochberg" else Q(1, 153))
        assert max(grid_risks(d, 3, chosen, rule)) <= BETA


def _direct_risks(design, m, level, calibrated):
    values = [mass(design, level / k, calibrated) for k in range(1, m + 1)]
    for t in range(1, m + 1):
        previous = total = Q(0)
        for j, p in enumerate(reversed(values[:t]), 1):
            total += t * (p - previous) / j
            previous = p
        yield min(Q(1), total)


def test_grid_search_against_every_attainable_change():
    for design in ((4, 1), (6, 2), (7, 5), (8, 8), (9, 4)):
        for rule in RULES:
            calibrated = rule != "hochberg"
            support = boundary(design)[calibrated]
            for m in (1, 3, 5):
                for beta in (BETA, Q(1, 3), Q(4, 5)):
                    changes = {
                        k * p
                        for p in support
                        for k in range(1, m + 1)
                        if 0 < k * p <= beta
                    }
                    safe = []
                    for level in sorted(changes | {beta}):
                        expected = tuple(_direct_risks(design, m, level, calibrated))
                        assert grid_risks(design, m, level, rule) == expected
                        if max(expected) <= beta:
                            safe.append(level)
                    chosen = grid_level(design, m, beta, rule)
                    assert chosen == (max(safe) if safe else min(changes) / 2)
    assert grid_risks((4, 1), 2, Q(3, 4), "hochberg") == (Q(3, 4), Q(1))


@pytest.mark.parametrize("rule", RULES)
def test_dependent_uniform_ranks(rule):
    target = Q(1, 20)
    designs = [(40, 1)] * 2
    assert effective_level(designs, target, rule, "independent") == target
    assert grid_risks(designs[0], 2, target, rule) == (target, Q(3, 40))
    adjusted = effective_level(designs, target, rule, "marginal")
    assert adjusted == Q(1, 30)
    assert max(grid_risks(designs[0], 2, adjusted, rule)) <= target


def test_marginal_factors_and_caps():
    for rule in RULES:
        assert effective_level([], BETA, rule, "marginal") == BETA
        assert effective_level([], BETA, rule, "marginal-grid") == BETA
        assert marginal_level(1, BETA, rule) == BETA
        if rule.endswith("hochberg"):
            assert marginal_level(3, BETA, rule) == Q(1, 175)
            assert marginal_level(607, BETA, rule) == BETA * Q(6486480, 13825397)
        else:
            assert marginal_level(3, BETA, rule) == BETA * Q(6, 11)
            assert marginal_level(607, BETA, rule) == BETA * Q(3, 8)
    harmonic = sum(Q(1, k) for k in range(1, 101))
    assert marginal_level(100, BETA, "closed") == BETA / harmonic
    for rule in ("exact", "fixed"):
        for dependence in calibration.DEPENDENCE:
            assert effective_level([(500, 300)] * 3, BETA, rule, dependence) == BETA


@pytest.mark.parametrize(
    "invalid", [(1, 0), (1, 2), (0, 0), (True, 1), (1, True), (1,), None]
)
def test_bad_design(invalid):
    with pytest.raises(ValueError):
        boundary(invalid)
    with pytest.raises(ValueError):
        effective_level([invalid], BETA, "exact")


def test_reject_unsupported_options():
    d = (3, 2)
    for beta in (0, 0.1, Q(0), Q(1), True):
        with pytest.raises(ValueError):
            effective_level([d], beta, "hochberg")
    for score in (-1, 0.25, True, 2):
        with pytest.raises(ValueError):
            mass(d, score)
    for rule in ("exact", "fixed", "closed", "unknown"):
        with pytest.raises(ValueError):
            grid_level(d, 1, BETA, rule)
    with pytest.raises(ValueError):
        effective_level([d], BETA, "closed", "marginal-grid")
    with pytest.raises(ValueError):
        effective_level([d, (4, 2)], BETA, "pooled", "marginal-grid")
    with pytest.raises(ValueError):
        effective_level([d], BETA, "pooled", "unspecified")
    with pytest.raises(ValueError):
        marginal_level(-1, BETA, "hochberg")


def test_guard_costs_only_where_needed():
    large = (calibration.MAX_TRIALS + 1, 1)
    for rule in ("exact", "fixed", "hochberg", "closed"):
        assert effective_level([large], BETA, rule, "marginal") == BETA
    for rule in ("cal-hochberg", "pooled", "cal-pooled"):
        with pytest.raises(ValueError, match="trials"):
            effective_level([large], BETA, rule)
    with pytest.raises(ValueError, match="trials"):
        effective_level([large], BETA, "hochberg", "marginal-grid")
    with pytest.raises(ValueError, match="rows"):
        grid_risks((10, 1), calibration.MAX_GRID_ROWS + 1, BETA, "hochberg")
    with pytest.raises(ValueError, match="candidate"):
        grid_level((100, 50), 2000, BETA, "hochberg")
