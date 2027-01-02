"""Plan exact threshold decisions under an optional discount on the first submission."""

from array import array
from fractions import Fraction
from functools import lru_cache
from math import comb
from operator import add, mul

MODELS = ("plugin", "beta")


def _validate(n, h, old, limit, model):
    if not all(type(v) is int for v in (n, h, old, limit)):
        raise ValueError(
            "Trial counts, threshold and submission limit must be integers"
        )
    if not (1 <= h <= n and 0 <= old <= n and 1 <= limit <= n):
        raise ValueError("Require 1 <= h, limit <= n and 0 <= old <= n")
    if model not in MODELS:
        raise ValueError("Choose plugin or beta")


def _products(a, n, update):
    out = [1]
    for j in range(n):
        out.append(out[-1] * (a + j if update else a))
    return out


# Masses and costs are integers of up to n*log2(n+2) bits. Their caches stay small
# because one row of 200 trials needs several megabytes. Choices are short.
@lru_cache(maxsize=4)
def _mass(n, old, model):
    # Each entry is the mass of one ordered prefix, scaled to a common denominator.
    update = model == "beta"
    a, b = 1 + n - old, 1 + old
    left, right = _products(a, n, update), _products(b, n, update)
    layers = [None] * (n + 1)
    layers[n] = [left[x] * right[n - x] for x in range(n + 1)]
    for d in reversed(range(n)):
        z = layers[d + 1]
        layers[d] = [z[x] + z[x + 1] for x in range(d + 1)]
    assert layers[0][0] == _total(n, model)
    return layers


def _total(n, model):
    return _products(n + 2, n, model == "beta")[n]


@lru_cache(maxsize=1024)
def _survival(n, h, old, model):
    """Scaled chance that the row is still unresolved at each depth."""
    mass = _mass(n, old, model)
    return [
        sum(comb(t, x) * mass[t][x] for x in range(max(0, t - n + h), min(h, t + 1)))
        for t in range(n + 1)
    ]


@lru_cache(maxsize=4)
def _costs(n, h, old, remaining, model, guard):
    """Cheapest forecast costs and first batches from every unresolved state.

    Entry [x][y] stands for x failures and y successes, with 0 <= x < h and
    0 <= y <= n - h. Costs use the regular price and are multiplied by the
    scaled mass of one ordered prefix. Zeros represent absorbing decisions.
    """
    mass = _mass(n, old, model)
    # For a formerly perfect task, x=0 stays unresolved until y=n.
    sizes = [n if guard and x == 0 else n - h + 1 for x in range(h)]
    width = max(sizes) + 1
    rates = [[mass[x + y][x] for y in range(m)] for x, m in enumerate(sizes)]
    choice = [array("I", range(n - x, n - x - m, -1)) for x, m in enumerate(sizes)]
    cost = [list(map(mul, r, c)) for r, c in zip(rates, choice)]
    if remaining > 1:
        before = _costs(n, h, old, remaining - 1, model, guard)[0]
        tail = [row + [0] * (width - len(row)) for row in before]
        tail.append([0] * width)
        paid = [[0] * m for m in sizes]
        # Layer d sums child costs over all ordered extensions of length d.
        for d in range(1, n):
            for x, m in enumerate(sizes):
                m = min(m, n - x - d + 1)
                if m <= 0:
                    break
                # Row x+1 still refers to the prior layer.
                row = list(map(add, tail[x][1 : m + 1], tail[x + 1]))
                tail[x] = row + [0] * (width - m)
                paid[x] = list(map(add, paid[x][:m], rates[x]))
                best, pick = cost[x], choice[x]
                for y, value in enumerate(map(add, row, paid[x])):
                    if value <= best[y] and (value < best[y] or d < pick[y]):
                        best[y], pick[y] = value, d
    return cost, choice


@lru_cache(maxsize=4096)
def _choices(n, h, old, remaining, model, guard=False):
    if remaining > 1:
        # Keep the smaller allowances too. The following orders need them.
        _choices(n, h, old, remaining - 1, model, guard)
    return _costs(n, h, old, remaining, model, guard)[1]


@lru_cache(maxsize=4096)
def _first(n, h, old, remaining, model, price, guard=False):
    """Scaled cost and size of the first order, the only one with a discount."""
    rate = price.numerator * _total(n, model)
    options = [(rate * n, n)]
    if remaining > 1:
        _choices(n, h, old, remaining - 1, model, guard)
        later = _costs(n, h, old, remaining - 1, model, guard)[0]
        for d in range(1, n):
            tail = sum(
                comb(d, x) * later[x][d - x]
                for x in range(min(h, d + 1))
                if d - x < len(later[x])
            )
            options.append((rate * d + price.denominator * tail, d))
    return min(options)


@lru_cache(maxsize=768)
def _static(n, h, old, limit, model, price):
    survival = _survival(n, h, old, model)

    @lru_cache(None)
    def continuation(t, r):
        if t == n:
            return 0, ()
        rate = price.numerator if t == 0 else price.denominator
        options = []
        for end in range(n if r == 1 else t + 1, n + 1):
            tail, seq = continuation(end, r - 1)
            options.append((rate * (end - t) * survival[t] + tail, (end,) + seq))
        return min(options)

    return continuation(0, limit)


def next_batch(
    n, h, old, x, y, remaining, model="plugin", price=Fraction(1, 2), guard=False
):
    """Return the number of new grades to order. x failures and y successes are paid.

    old counts successes in n old trials. h is the new failure threshold.
    remaining includes the order being planned. Only x=y=0 gets the discount.
    guard requests a second decision on whether any failure occurs.
    A resolved row needs zero more grades.
    """
    if not all(type(v) is int and v >= 0 for v in (x, y, remaining)):
        raise ValueError("Require nonnegative integer counts and remaining allowance")
    price = Fraction(str(price))
    if not 0 <= price <= 1:
        raise ValueError("Invalid rate")
    _validate(n, h, old, max(1, remaining), model)
    if x + y > n:
        raise ValueError("Paid count exceeds row length")
    if x >= h or (y > n - h and not (guard and x == 0 and y < n)):
        return 0
    if not remaining:
        raise ValueError("Unresolved row with no submissions left")
    if x + y == 0:
        return _first(n, h, old, remaining, model, price, guard)[1]
    return _choices(n, h, old, remaining, model, guard)[x][y]


def static_plan(n, h, old, limit, model="plugin", price=Fraction(1, 2)):
    """Return cumulative endpoints for an optimal precommitted calendar."""
    price = Fraction(str(price))
    if not 0 <= price <= 1:
        raise ValueError("Invalid rate")
    _validate(n, h, old, limit, model)
    return _static(n, h, old, limit, model, price)[1]


def expected_bill(
    n, h, old, limit, model="plugin", policy="adaptive", price=Fraction(1, 2)
):
    """Return the ex ante forecast bill as a fraction of a regular unit price."""
    price = Fraction(str(price))
    if not 0 <= price <= 1:
        raise ValueError("Invalid rate")
    _validate(n, h, old, limit, model)
    if policy in ("adaptive", "dual"):
        value = _first(n, h, old, limit, model, price, policy == "dual" and old == n)[0]
    elif policy == "static":
        value = _static(n, h, old, limit, model, price)[0]
    else:
        raise ValueError("Choose adaptive, dual or static")
    return Fraction(value, price.denominator * _total(n, model))


if __name__ == "__main__":
    from argparse import ArgumentParser

    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--old", type=int, required=True, help="old success count")
    parser.add_argument("--loss", type=int, default=15)
    parser.add_argument("--failures", type=int, default=0)
    parser.add_argument("--successes", type=int, default=0)
    parser.add_argument(
        "--remaining", type=int, default=3, help="submissions left including the next"
    )
    parser.add_argument("--model", choices=MODELS, default="plugin")
    args = parser.parse_args()
    n, s, x, y = args.trials, args.old, args.failures, args.successes
    if (
        not 1 <= args.loss <= n
        or not 0 <= s <= n
        or min(x, y, args.remaining) < 0
        or x + y > n
    ):
        parser.error("Invalid trial, loss, grade or submission count")
    h = n - s + args.loss
    if h > n:
        print("Loss impossible with this old score. No order needed.")
    else:
        try:
            count = next_batch(n, h, s, x, y, args.remaining, args.model)
        except ValueError as exc:
            parser.error(str(exc))
        if count:
            print("Buy", count, "positions through cumulative depth", x + y + count)
        else:
            print("Verified loss." if x >= h else "Loss ruled out.")
