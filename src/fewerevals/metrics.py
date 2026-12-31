"""Fixed-sample summaries for complete matched binary evaluation tables."""

from __future__ import annotations

import math
import random
from fractions import Fraction
from statistics import NormalDist
from typing import Mapping, Sequence, TypeVar

from .core import fraction_text


def _integer(name: str, value: int, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _number(name: str, value: float) -> float:
    if type(value) not in (int, float):
        raise ValueError(f"{name} must be a finite number")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{name} must be a finite number")


def _probability(name: str, value: float) -> float:
    x = _number(name, value)
    if not 0 < x < 1:
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return x


def _bit(value: int) -> int:
    if type(value) is not int or value not in (0, 1):
        raise ValueError("grades must be integers 0 or 1")
    return value


def _bits(values: Sequence[int]) -> None:
    if not isinstance(values, (list, tuple)):
        raise ValueError("expected a list or tuple of grades")
    for value in values:
        _bit(value)


def _counts(n: int, successes: int, k: int = 1) -> None:
    _integer("n", n, 1)
    _integer("successes", successes)
    _integer("k", k, 1)
    if successes > n or k > n:
        raise ValueError("successes and k must each be <= n")


def pass_at_k(n: int, successes: int, k: int = 1) -> float:
    """Fraction of k-subsets containing at least one success."""
    _counts(n, successes, k)
    total = math.comb(n, k)
    return (total - math.comb(n - successes, k)) / total


def pass_power_k(n: int, successes: int, k: int = 1) -> float:
    """pass^k, the fraction of k-subsets consisting entirely of successes."""
    _counts(n, successes, k)
    return math.comb(successes, k) / math.comb(n, k)


def wilson(successes: int, n: int, alpha: float = 0.05) -> list[float]:
    """Two-sided Wilson score interval for one Bernoulli success probability."""
    _counts(n, successes)
    tail = _probability("alpha", alpha) / 2
    if not tail:
        raise ValueError("alpha is too small for floating-point quantiles")
    z = -NormalDist().inv_cdf(tail)
    p = successes / n
    center = successes + z * z / 2
    radius = z * math.sqrt(successes * (1 - p) + z * z / 4)
    den = n + z * z
    return [
        max(0.0, (center - radius) / den) if successes else 0.0,
        min(1.0, (center + radius) / den) if successes < n else 1.0,
    ]


def _tails(losses: int, gains: int) -> tuple[Fraction, Fraction]:
    # Both inclusive binomial tails share the mass at the observation.
    n = losses + gains
    weight = cumulative = 1
    for i in range(1, min(losses, gains) + 1):
        weight = weight * (n - i + 1) // i
        cumulative += weight
    total = 1 << n
    low = Fraction(cumulative, total)
    high = Fraction(total - cumulative + weight, total)
    return (low, high) if losses >= gains else (high, low)


def _pfloat(p: Fraction) -> float:
    # Preserve the distinction from a true zero even below the subnormal range.
    return max(math.ulp(0.0), float(p)) if p else 0.0


def _matched(old: Sequence[int], new: Sequence[int]) -> tuple[dict, Fraction, Fraction]:
    _bits(old)
    _bits(new)
    if not old or len(old) != len(new):
        raise ValueError("each task requires nonempty, complete matched pairs")
    losses = sum(a > b for a, b in zip(old, new))
    gains = sum(b > a for a, b in zip(old, new))
    worse, better = _tails(losses, gains)
    return (
        {
            "pairs": len(old),
            "losses": losses,
            "gains": gains,
            "ties": len(old) - losses - gains,
            "delta": (gains - losses) / len(old),
            "p_regression": _pfloat(worse),
            "p_improvement": _pfloat(better),
            "p_two_sided": min(1.0, _pfloat(2 * min(worse, better))),
        },
        worse,
        better,
    )


def mcnemar(old: Sequence[int], new: Sequence[int]) -> dict:
    """Exact directional and two-sided McNemar tests conditional on discordance."""
    return _matched(old, new)[0]


_Key = TypeVar("_Key")


def _adjust(pvalues: Mapping[_Key, Fraction]) -> dict[_Key, Fraction]:
    largest = Fraction(0)
    adjusted = {}
    for i, key in enumerate(sorted(pvalues, key=pvalues.__getitem__)):
        scaled = (len(pvalues) - i) * pvalues[key]
        largest = min(Fraction(1), max(largest, scaled))
        adjusted[key] = largest
    return adjusted


def holm(pvalues: Mapping[str, float]) -> dict[str, float]:
    """Holm adjusted p-values for one declared family, keyed by hypothesis."""
    if not isinstance(pvalues, Mapping) or not pvalues:
        raise ValueError("expected a nonempty mapping of p-values")
    ps = {}
    for key, value in pvalues.items():
        p = _number("p-value", value)
        if not 0 <= p <= 1:
            raise ValueError("p-values must lie in [0, 1]")
        ps[key] = Fraction(p)
    return {key: _pfloat(p) for key, p in _adjust(ps).items()}


def _row(values: Sequence[int], k: int, alpha: float) -> dict:
    n, c = len(values), sum(values)
    return {
        "trials": n,
        "successes": c,
        "accuracy": c / n,
        "wilson": wilson(c, n, alpha),
        "pass_at_k": pass_at_k(n, c, k),
        "pass_power_k": pass_power_k(n, c, k),
    }


def _summary(tasks: dict, side: str) -> dict:
    rows = [task[side] for task in tasks.values()]
    n = sum(row["trials"] for row in rows)
    c = sum(row["successes"] for row in rows)
    result = {"trials": n, "successes": c, "micro_accuracy": c / n}
    for metric in ("accuracy", "pass_at_k", "pass_power_k"):
        result[metric] = math.fsum(row[metric] for row in rows) / len(rows)
    return result


def _bootstrap(deltas: list[float], draws: int, seed: int, alpha: float) -> dict:
    # Sampling the paired differences preserves the alignment inside each task.
    rng = random.Random(seed)
    n = len(deltas)
    samples = sorted(math.fsum(rng.choices(deltas, k=n)) / n for _ in range(draws))
    cut = int(draws * (alpha / 2))
    return {
        "unit": "task",
        "metric": "accuracy_delta",
        "draws": draws,
        "seed": seed,
        "interval": [samples[cut], samples[-1 - cut]],
    }


def compare(
    old: dict[str, list[int]],
    new: dict[str, list[int]],
    *,
    k: int = 1,
    alpha: float | Fraction = 0.05,
    bootstrap: int = 0,
    seed: int = 0,
) -> dict:
    """Compare two complete fixed samples. Equal task weights, new minus old.

    Holm controls both directions jointly across all tasks under the paired
    sign assumptions. PASS requires confirmed gains on every task. See
    docs/statistics.md for sampling assumptions and limits of the decision.
    Fraction levels stay exact through the Holm gate. The intervals use floats.
    """
    _integer("k", k, 1)
    if isinstance(alpha, Fraction):
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between 0 and 1")
        level = alpha
        alpha = float(level)
        if not 0 < alpha < 1:
            raise ValueError("alpha is outside the range of floating-point quantiles")
    else:
        level = alpha = _probability("alpha", alpha)
    _integer("bootstrap", bootstrap)
    _integer("seed", seed)
    if not isinstance(old, Mapping) or not isinstance(new, Mapping) or not old:
        raise ValueError("expected two nonempty task mappings")
    if old.keys() != new.keys() or any(
        not isinstance(key, str)
        or not key
        or key.strip() != key
        or not key.isprintable()
        for key in old
    ):
        raise ValueError(
            "expected identical rosters with printable, unpadded string IDs"
        )
    if bootstrap and len(old) < 2:
        raise ValueError("task bootstrap requires at least two tasks")
    tasks = {}
    family = {}
    for key in sorted(old):
        row, worse, better = _matched(old[key], new[key])
        row["old"] = _row(old[key], k, alpha)
        row["new"] = _row(new[key], k, alpha)
        tasks[key] = row
        family[key, "regression"] = worse
        family[key, "improvement"] = better
    adjusted = _adjust(family)
    changes: dict[str, list[str]] = {"regression": [], "improvement": []}
    for key, row in tasks.items():
        for direction in changes:
            p = adjusted[key, direction]
            row["holm_" + direction] = _pfloat(p)
            if p <= level:
                changes[direction].append(key)
    deltas = [row["delta"] for row in tasks.values()]
    decision = "INCONCLUSIVE"
    if changes["regression"]:
        decision = "FAIL"
    elif len(changes["improvement"]) == len(tasks):
        decision = "PASS"
    result = {
        "decision": decision,
        "test": "fixed_paired_mcnemar_holm",
        "hypotheses": len(family),
        "alpha": alpha,
        "k": k,
        "regressions": changes["regression"],
        "improvements": changes["improvement"],
        "tasks": tasks,
        "old": _summary(tasks, "old"),
        "new": _summary(tasks, "new"),
        "delta": math.fsum(deltas) / len(deltas),
        "bootstrap": _bootstrap(deltas, bootstrap, seed, alpha) if bootstrap else None,
    }
    if isinstance(level, Fraction):
        result["alpha_exact"] = fraction_text(level)
    return result


def resource_ratio(old: Sequence[float], new: Sequence[float]) -> dict:
    """Compare total cost or duration on the same roster, in one unit."""
    if not isinstance(old, (list, tuple)) or not isinstance(new, (list, tuple)):
        raise ValueError("expected lists or tuples of resource records")
    if not old or len(old) != len(new):
        raise ValueError("expected complete, nonempty matched resource records")

    def total(values: Sequence[float]) -> float:
        numbers = [_number("resource", value) for value in values]
        if min(numbers) < 0:
            raise ValueError("resource values must be nonnegative")
        try:
            return math.fsum(numbers)
        except OverflowError as exc:
            raise ValueError("resource total out of range") from exc

    a, b = total(old), total(new)
    ratio = b / a if a else None
    if ratio is not None and not math.isfinite(ratio):
        raise ValueError("resource ratio out of range")
    return {"old": a, "new": b, "delta": b - a, "ratio": ratio}
