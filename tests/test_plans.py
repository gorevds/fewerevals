"""Compare the planners with direct enumeration on short rows."""

from fractions import Fraction as Q
from functools import lru_cache
from itertools import combinations
from math import comb

import pytest

from fewerevals import calendar, firstlook, planner


def calendars(n, limit):
    for size in range(limit):
        for cut in combinations(range(1, n), size):
            yield (*cut, n)


def excess(ends, a, price, later):
    """Largest paid bill above price times the resolution depth."""
    worst = None
    for depth in range(a, ends[-1] + 1):
        end = next(e for e in ends if e >= depth)
        paid = price * ends[0] + later * (end - ends[0])
        worst = max(paid - price * depth, worst or paid - price * depth)
    return worst


@pytest.mark.parametrize("n", range(1, 9))
def test_minimax_calendars(n):
    for h in range(1, n + 1):
        a = min(h, n - h + 1)
        for limit in range(1, n + 1):
            choices = list(calendars(n, limit))
            for tariff, later in (("first", Q(1)), ("every", Q(1, 2))):
                best = min(excess(c, a, Q(1, 2), later) for c in choices)
                doubled, ends = calendar.worst(n, h, limit, tariff)
                assert doubled == 2 * best
                assert len(ends) <= limit and ends[-1] == n
                assert excess(ends, a, Q(1, 2), later) == best
            for price in (Q(0), Q(1, 3), Q(1, 2), Q(4, 5), Q(1)):
                best = min(excess(c, a, price, Q(1)) for c in choices)
                ends = calendar.capped(n, h, limit, price)
                assert len(ends) <= limit and ends[-1] == n
                assert excess(ends, a, price, Q(1)) == best


def test_calendar_inputs():
    for args in (
        (0, 1, 1, "first"),
        (3, 4, 1, "first"),
        (3, 1, 4, "first"),
        (3, 1, 1, "x"),
    ):
        with pytest.raises(ValueError):
            calendar.worst(*args)
    with pytest.raises(ValueError):
        calendar.capped(3, 1, 1, Q(3, 2))


def forecast(n, old, model, x, y):
    """Chance that the next new grade is a failure."""
    a, b = 1 + n - old, 1 + old
    return Q(a + x, a + b + x + y) if model == "beta" else Q(a, a + b)


def words(n, old, model, x, y, k):
    """Distribution of the number of failures in the next k grades."""
    out = {0: Q(1)}
    for t in range(k):
        new = {}
        for i, p in out.items():
            q = forecast(n, old, model, x + i, y + t - i)
            new[i + 1] = new.get(i + 1, 0) + p * q
            new[i] = new.get(i, 0) + p * (1 - q)
        out = new
    return out


def adaptive_value(n, h, old, model):
    @lru_cache(None)
    def value(x, y, left):
        if x >= h or y > n - h:
            return Q(0)
        rest = n - x - y
        best = Q(rest)
        for k in range(1, rest) if left > 1 else ():
            cost = k + sum(
                p * value(x + i, y + k - i, left - 1)
                for i, p in words(n, old, model, x, y, k).items()
            )
            best = min(best, cost)
        return best

    return value


@pytest.mark.parametrize("model", planner.MODELS)
def test_forecast_plans(model):
    for n in range(1, 6):
        for h in range(1, n + 1):
            for old in range(n + 1):
                value = adaptive_value(n, h, old, model)
                for limit in range(1, min(n, 3) + 1):
                    for price in (Q(1, 2), Q(1)):
                        first = [
                            price * k
                            + sum(
                                p * value(i, k - i, limit - 1)
                                for i, p in words(n, old, model, 0, 0, k).items()
                            )
                            for k in (range(1, n + 1) if limit > 1 else [n])
                        ]
                        bill = planner.expected_bill(
                            n, h, old, limit, model, "adaptive", price
                        )
                        assert bill == min(first)
                        k = planner.next_batch(
                            n, h, old, 0, 0, limit, model=model, price=price
                        )
                        assert first[k - 1 if limit > 1 else 0] == bill

                        def unresolved(t):
                            return sum(
                                p
                                for i, p in words(n, old, model, 0, 0, t).items()
                                if i < h and t - i <= n - h
                            )

                        def static_cost(ends):
                            return sum(
                                (price if s == 0 else 1) * (e - s) * unresolved(s)
                                for s, e in zip((0, *ends), ends)
                            )

                        ends = planner.static_plan(n, h, old, limit, model, price)
                        best = min(map(static_cost, calendars(n, limit)))
                        assert static_cost(ends) == best
                        assert best == planner.expected_bill(
                            n, h, old, limit, model, "static", price
                        )
                        assert bill <= best


@pytest.mark.parametrize("model", planner.MODELS)
def test_later_orders_take_the_shortest_cheapest_block(model):
    n = 6
    for h in range(1, n + 1):
        for old in range(n + 1):
            value = adaptive_value(n, h, old, model)
            for x in range(h):
                for y in range(n - h + 1):
                    rest = n - x - y
                    for left in range(1, min(rest, 4) + 1):
                        if x + y == 0:
                            continue
                        costs = [
                            k
                            + sum(
                                p * value(x + i, y + k - i, left - 1)
                                for i, p in words(n, old, model, x, y, k).items()
                            )
                            for k in (range(1, rest + 1) if left > 1 else [rest])
                        ]
                        k = planner.next_batch(n, h, old, x, y, left, model)
                        best = min(costs)
                        assert best == value(x, y, left)
                        assert k == (1 + costs.index(best) if left > 1 else rest)


def test_first_look_costs_use_the_later_plans():
    # Doubled costs in units of (n+2)^n, without any exclusion.
    for n, old, d, orders in [(7, 5, 2, 3), (8, 8, 3, 2), (6, 3, 1, 4)]:
        h = n - old + d
        value = adaptive_value(n, h, old, "plugin")
        for cost, k, c, _, _ in firstlook.options(n, old, d, orders):
            if c == max(0, k - n + h) - 1:
                later = sum(
                    p * value(i, k - i, orders - 1)
                    for i, p in words(n, old, "plugin", 0, 0, k).items()
                )
                assert cost == (k + 2 * later) * (n + 2) ** n


def test_planner_inputs():
    with pytest.raises(ValueError, match="no submissions left"):
        planner.next_batch(5, 2, 4, 0, 0, 0)
    with pytest.raises(ValueError, match="exceeds"):
        planner.next_batch(5, 2, 4, 3, 3, 1)
    assert planner.next_batch(5, 2, 4, 2, 0, 0) == 0
    for call in (
        lambda: planner.static_plan(5, 2, 4, 2, "other"),
        lambda: planner.static_plan(5, 2, 4, 2, price=2),
        lambda: planner.expected_bill(5, 2, 4, 2, policy="other"),
        lambda: planner.static_plan(5, 2.0, 4, 2),
    ):
        with pytest.raises(ValueError):
            call()


@pytest.mark.parametrize("n", range(2, 6))
def test_first_look_is_the_cheapest_allowed(n):
    for d in range(1, n + 1):
        for old in range(d, n + 1):
            h = n - old + d
            value = adaptive_value(n, h, old, "plugin")
            for orders in range(1, min(n, 3) + 1):
                for m, beta in ((1, Q(0)), (1, Q(1, 5)), (2, Q(1, 2))):
                    for price in (Q(1, 2), Q(1)):

                        def cost(k, c):
                            return price * k + sum(
                                p * value(i, k - i, orders - 1)
                                for i, p in words(n, old, "plugin", 0, 0, k).items()
                                if i > c
                            )

                        def allowed(k, c):
                            # A row at the boundary has exactly h failures.
                            tail = sum(
                                comb(h, x) * comb(n - h, k - x)
                                for x in range(max(0, k - n + h), c + 1)
                            )
                            return tail * m <= beta * comb(n, k) and c < h

                        options = [
                            (k, c)
                            for k in (range(1, n + 1) if orders > 1 else [n])
                            for c in range(-1, k + 1)
                            if allowed(k, c)
                        ]
                        k, c = firstlook.first(n, old, d, orders, m, beta, price)
                        assert allowed(k, c)
                        assert cost(k, c) == min(cost(*o) for o in options)


def test_first_look_follow_up():
    args = (10, 9, 3, 3, 4, Q(1, 5))
    k, c = firstlook.first(*args)
    assert firstlook.after(*args, 0, 0, 0) == ("buy", k)
    if c >= 0:
        assert firstlook.after(*args, 1, c, k - c)[0] in (
            "statistical exclusion",
            "refuted",
        )
    h = 10 - 9 + 3
    assert firstlook.after(*args, 1, h, max(0, k - h))[0] == "verified" or k < h
    assert firstlook.after(10, 2, 3, 3, 4, Q(1, 5), 0, 0, 0) == ("buy", 0)
    with pytest.raises(ValueError, match="Reconcile"):
        firstlook.after(*args, 1, 0, k - 1)
    with pytest.raises(ValueError, match="No responses"):
        firstlook.after(*args, 0, 1, 0)
    with pytest.raises(ValueError, match="Invalid response"):
        firstlook.after(*args, 4, 1, 0)
    for bad in ((10, 11, 3, 3, 4), (10, 9, 3, 0, 4)):
        with pytest.raises(ValueError):
            firstlook.first(*bad)
    with pytest.raises(ValueError, match="exact fraction"):
        firstlook.first(10, 9, 3, 3, 4, 0.05)
