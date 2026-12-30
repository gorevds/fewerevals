"""Plan cumulative endpoints before seeing the new answers. Python 3.10+."""

from functools import lru_cache


def ceildiv(i, j):
    return (i + j - 1) // j


def validate(n, h, limit, tariff):
    if (
        not all(type(v) is int for v in (n, h, limit))
        or not 1 <= h <= n
        or not 1 <= limit <= n
    ):
        raise ValueError("require integer n >= 1, 1 <= h, limit <= n")
    if tariff not in ("first", "every"):
        raise ValueError("tariff must be first or every")


def worst(n, h, limit, tariff):
    """Return twice the optimal worst regret followed by the maximal calendar."""
    validate(n, h, limit, tariff)
    a = min(h, n - h + 1)
    m = n - a + 1
    if tariff == "every":
        block = ceildiv(m, limit)
    else:
        power = 1 << (limit - 1)
        block = ceildiv(m * power, 2 * power - 1)
    k = a + block - 1
    endpoints = [k]
    while endpoints[-1] < n:
        x = endpoints[-1]
        y = x + block if tariff == "every" else (block + k + x) // 2
        if y <= x or len(endpoints) >= limit:
            raise ArithmeticError("calendar failed to reach horizon")
        endpoints.append(min(n, y))
    return block - 1, tuple(endpoints)


@lru_cache(maxsize=2048)
def capped(n, h, limit, price):
    """Minimize worst excess relative to buying exactly the resolution depth at price.

    With first depth k and previous end p, the largest excess in a later block
    ending at j occurs at resolution p+1. Both its price bound and the first
    block bound permit greedy maximal endpoints. Search in integer price units.
    """
    validate(n, h, limit, "first")
    u, v = price.numerator, price.denominator
    if not 0 <= u <= v:
        raise ValueError("Invalid first price")
    if u == 0:
        return (n,)

    def plan(budget):
        k = min(n, min(h, n - h + 1) + budget // u)
        result = [k]
        while len(result) < limit and result[-1] < n:
            p = result[-1]
            j = min(n, (budget + (v - u) * k + u * (p + 1)) // v)
            if j <= p:
                break
            result.append(j)
        return tuple(result)

    lo, hi = -1, u * n
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if plan(mid)[-1] == n:
            hi = mid
        else:
            lo = mid
    return plan(hi)
