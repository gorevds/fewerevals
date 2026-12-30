"""One fixed first look, then adaptive exact completion. No data needed."""

from fractions import Fraction as Q
from functools import lru_cache
from math import comb

from .planner import next_batch as _next


@lru_cache(maxsize=512)
def options(n, old, d, K):
    """Integer doubled cost numerators, in units of (n+2)^n."""
    h = n - old + d
    assert 1 <= h <= n
    a, b = n - old + 1, old + 1

    @lru_cache(None)
    def value(x, y, r):
        if x >= h or y > n - h:
            return 0
        remaining = n - x - y
        k = _next(n, h, old, x, y, r)
        assert 1 <= k <= remaining
        total = 2 * k * (n + 2) ** remaining
        if k < remaining:
            assert r > 1
            total += sum(
                comb(k, i) * a**i * b ** (k - i) * value(x + i, y + k - i, r - 1)
                for i in range(k + 1)
            )
        return total

    table = []
    for k in range(1 if K > 1 else n, n + 1):
        lo = max(0, k - n + h)
        hi = min(h - 1, k)
        charges = [
            comb(k, x) * a**x * b ** (k - x) * value(x, k - x, K - 1)
            for x in range(lo, hi + 1)
        ]
        cost = k * (n + 2) ** n + sum(charges)
        ways = 0
        table.append((cost, k, lo - 1, ways, comb(n, k)))
        for x, t in enumerate(charges, lo):
            cost -= t
            ways += comb(h, x) * comb(n - h, k - x)
            table.append((cost, k, x, ways, comb(n, k)))
    return tuple(table)


@lru_cache(maxsize=16384)
def first(n, old, d, K, m, beta=Q(0), price=Q(1, 2)):
    if not all(type(v) is int for v in (n, old, d, K, m)) or not (
        1 <= K <= n and 0 <= old <= n and 1 <= d <= n and m > 0
    ):
        raise ValueError(
            "Require positive roster size, 1 <= orders, drop <= n and 0 <= old <= n"
        )
    if not isinstance(beta, (Q, int)) or not 0 <= beta < 1:
        raise ValueError("Use an exact fraction or 0 for beta in [0,1)")
    price = Q(str(price))
    if not 0 <= price <= 1:
        raise ValueError("Invalid price")
    if old < d:
        return (0, -1)
    cost, k, c, _, _ = min(
        (
            z[0] * price.denominator
            + (2 * price.numerator - price.denominator) * z[1] * (n + 2) ** n,
            *z[1:],
        )
        for z in options(n, old, d, K)
        if z[3] * m * beta.denominator <= z[4] * beta.numerator
    )
    return k, c


def after(n, old, d, K, m, beta, sent, x, y, price=Q(1, 2)):
    # sent is a count of nonempty blocks. Validate against that row's preserved ledger.
    k, c = first(n, old, d, K, m, beta, price)
    if (
        not all(type(v) is int for v in (x, y, sent))
        or min(x, y, sent) < 0
        or sent > K
        or x + y > n
    ):
        raise ValueError("Invalid response or submission counts")
    if not sent:
        if x + y:
            raise ValueError("No responses before the first block")
        return "buy", k
    if not k or (sent == 1 and x + y != k) or (sent > 1 and x + y < k + sent - 1):
        raise ValueError("Reconcile the submitted blocks first")
    h = n - old + d
    if x >= h:
        return "verified", 0
    if y > n - h:
        return "refuted", 0
    if sent == 1 and x <= c:
        return "statistical exclusion", 0
    return "buy", _next(n, h, old, x, y, K - sent)
