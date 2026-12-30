"""Plan exact threshold decisions under an optional discount on the first submission."""

from fractions import Fraction
from functools import lru_cache
from math import comb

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


@lru_cache(maxsize=256)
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
    assert layers[0][0] == _products(a + b, n, update)[n]
    return layers


@lru_cache(maxsize=256)
def _layout(n, h, old, model, price, guard=False):
    # The unresolved rectangle has 0 <= x < h and 0 <= y < g.
    # One extra row and column represent absorbing decisions.
    g = n - h + 1
    # For a formerly perfect task, x=0 stays unresolved until y=n.
    stride = (n if guard else g) + 1
    mass = _mass(n, old, model)
    states = []
    survival = [0] * (n + 1)
    for x in range(h):
        for y in range(n if guard and x == 0 else g):
            t = x + y
            weight = mass[t][x]
            survival[t] += comb(t, x) * weight
            states.append(
                (
                    x * stride + y,
                    n - t,
                    (price.numerator if t == 0 else price.denominator) * weight,
                )
            )
    return stride, states, survival


@lru_cache(maxsize=768)
def _adaptive(n, h, old, remaining, model, price, guard=False):
    # Integer costs are scaled by the price denominator and multiplied by the scaled prefix mass.
    stride, states, _ = _layout(n, h, old, model, price, guard)
    size = stride * (h + 1)
    cost, choice = [0] * size, [0] * size
    for i, length, rate in states:
        cost[i], choice[i] = rate * length, length
    if remaining > 1:
        tail = _adaptive(n, h, old, remaining - 1, model, price, guard)[0].copy()
        # In increasing index order both successors still refer to the prior layer.
        # Layer d sums child costs over all ordered extensions of length d.
        for d in range(1, n):
            for i, length, rate in states:
                if d > length:
                    continue
                tail[i] = tail[i + 1] + tail[i + stride]
                value = rate * d + tail[i]
                if value < cost[i] or (value == cost[i] and d < choice[i]):
                    cost[i], choice[i] = value, d
    return cost, choice


@lru_cache(maxsize=768)
def _static(n, h, old, limit, model, price):
    _, _, survival = _layout(n, h, old, model, price)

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
    stride = n + 1 if guard else n - h + 2
    return _adaptive(n, h, old, remaining, model, price, guard)[1][x * stride + y]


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
        value = _adaptive(
            n, h, old, limit, model, price, policy == "dual" and old == n
        )[0][0]
    elif policy == "static":
        value = _static(n, h, old, limit, model, price)[0]
    else:
        raise ValueError("Choose adaptive, dual or static")
    return Fraction(value, price.denominator * _mass(n, old, model)[0][0])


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
