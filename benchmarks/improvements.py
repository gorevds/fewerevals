"""Offline comparison of an additional exact list and first-order pricing.

Replays use the same seeded order for every rule. A separate path counter
conditions on the observed number of failures in each task and counts every
possible arrangement. No comparison packages or model access are required.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import product
from math import comb
from pathlib import Path
from statistics import median

from fewerevals import __version__, run
from fewerevals.planner import next_batch

if __package__:
    from .competitors import DROP, SCENARIOS, bank, ordered
else:
    from competitors import DROP, SCENARIOS, bank, ordered


SEED = 20261230
ORDERS = 3
ADDITIONAL = range(20)
REFERENCE = Path(__file__).with_name("results") / "improvements.json"
# Left policy minus right policy, charged at the last entry's rate.
# A positive saving means that the right policy costs less.
DIFFERENCES = {
    "dual_extra_half": ("dual_half", "adaptive_half", 0.5),
    "dual_extra_flat": ("dual_flat", "adaptive_flat", 1.0),
    "joint_saving_half": ("followup_half", "dual_half", 0.5),
    "joint_saving_flat": ("followup_flat", "dual_flat", 1.0),
    "reschedule_saving_adaptive": ("adaptive_half", "adaptive_flat", 1.0),
    "reschedule_saving_dual": ("dual_half", "dual_flat", 1.0),
}


def required(condition, reason):
    if not condition:
        raise ArithmeticError(reason)


def targets(streams, drop):
    thresholds, consistency = [], []
    for task, rows in streams.items():
        old = sum(r["old"] for r in rows)
        new = sum(r["candidate"] for r in rows)
        if old - new >= drop:
            thresholds.append(task)
        if old == len(rows) and new < len(rows):
            consistency.append(task)
    return {
        "threshold_regressions": sorted(thresholds),
        "consistency_losses": sorted(consistency),
        "regressions": sorted(set(thresholds) | set(consistency)),
    }


def check(report, streams, truth, drop, rate):
    """Check both full answers and the evidence present in each bought prefix."""
    dual = report["rule"] == "dual"
    union_only = report["rule"] == "guard"
    expected = truth["regressions" if dual or union_only else "threshold_regressions"]
    required(report["complete"] and not report["reason"], "unfinished audit")
    required(sorted(report["regressions"]) == expected, "wrong list")
    required(report["decision"] == ("FAIL" if expected else "PASS"), "wrong decision")
    if dual:
        for key in ("threshold_regressions", "consistency_losses"):
            required(sorted(report[key]) == truth[key], f"incorrect {key}")
    waves = report["waves"]
    required(1 <= len(waves) == report["rounds"] <= ORDERS, "round limit")
    required(sum(waves) == report["calls"], "incorrect call total")
    required(
        sum(waves[1:]) + rate * waves[0] == report["flat_units"], "incorrect charge"
    )
    required(set(report["tasks"]) == set(streams), "incomplete task roster")
    for task, rows in streams.items():
        recorded = report["tasks"][task]
        n, seen = len(rows), recorded["observed"]
        required(0 <= seen <= n, "invalid prefix length")
        old = sum(r["old"] for r in rows)
        wins = sum(r["candidate"] for r in rows[:seen])
        required(wins == recorded["successes"], "different grade prefix")
        required(seen - wins == recorded["failures"], "different failure count")
        if (dual or union_only) and old == n:
            required(seen > wins or seen == n, "consistency remains unresolved")
            if union_only:
                continue
        # Possible final net losses form [old-wins-unseen, old-wins].
        if task in truth["threshold_regressions"]:
            required(old - wins - (n - seen) >= drop, "threshold lacks evidence")
        else:
            required(old - wins < drop, "threshold remains possible")
    required(
        sum(t["observed"] for t in report["tasks"].values()) == sum(waves),
        "inconsistent prefix charges",
    )


def cost(waves, rate):
    return {
        "waves": waves,
        "calls": sum(waves),
        "units": rate * waves[0] + sum(waves[1:]),
    }


def followup(adaptive, rate):
    """Extend every still-perfect threshold refutation by one suffix order."""
    waves = list(adaptive["waves"])
    extra = sum(
        t["n"] - t["observed"]
        for t in adaptive["tasks"].values()
        if t["old"] == t["n"] and not t["failures"]
    )
    if extra:
        # All perfect rows use the same first schedule in these fixtures.
        # Locate the threshold stop on their all-success path.
        row = next(
            t
            for t in adaptive["tasks"].values()
            if t["old"] == t["n"] and not t["failures"] and t["observed"] < t["n"]
        )
        n = row["n"]
        seen = 0
        for wave in range(1, ORDERS):
            seen += next_batch(
                n, row["threshold"], n, 0, seen, ORDERS - wave + 1, "beta", rate
            )
            if seen == row["observed"]:
                if wave == len(waves):
                    waves.append(0)
                waves[wave] += extra
                break
        else:
            raise ArithmeticError("missing follow-up wave")
    return cost(waves, rate)


def replay(cases, seed, drop):
    streams = ordered(cases, seed)
    truth = targets(streams, drop)
    schedules = {}
    for rate, suffix in ((0.5, "half"), (1.0, "flat")):
        for rule in ("adaptive", "dual"):
            report = run(
                cases,
                rule=rule,
                seed=seed,
                mode="repeated",
                drop=drop,
                orders=ORDERS,
                first_rate=rate,
                forecast="beta",
            )
            check(report, streams, truth, drop, rate)
            schedules[f"{rule}_{suffix}"] = cost(report["waves"], rate)
            if rule == "adaptive":
                schedules[f"followup_{suffix}"] = followup(report, rate)
    differences = {}
    for key, (left, right, rate) in DIFFERENCES.items():
        # Both plans face the same realized tariff, even when designed at
        # different rates. At a flat price the charge equals the grade count.
        a = cost(schedules[left]["waves"], rate)
        b = cost(schedules[right]["waves"], rate)
        differences[key] = a["units"] - b["units"]
    return {"schedules": schedules, "differences": differences}


@lru_cache(maxsize=None)
def row_histogram(n, old, failures, drop, comparison):
    """Integer counts by twice the signed cost difference on one shuffled row."""
    left, right, tariff = DIFFERENCES[comparison]
    h = n - old + drop
    required(1 <= h <= n, "expected an eligible row")

    def advance(policy, t, x, remaining):
        # A negative allowance marks a terminal cost. A follow-up buys all
        # residual grades if the threshold stopped with no failure in sight.
        y = t - x
        threshold_known = x >= h or y > n - h
        consistency_unknown = old == n and x == 0 and t < n
        if threshold_known:
            if not consistency_unknown or policy.startswith("adaptive"):
                return (t, -1)
            if policy.startswith("followup"):
                required(remaining > 0, "follow-up exceeds order limit")
                return (n, -1)
        rate = 0.5 if policy.endswith("half") else 1.0
        size = next_batch(
            n,
            h,
            old,
            x,
            y,
            remaining,
            "beta",
            rate,
            guard=policy.startswith("dual") and old == n,
        )
        required(0 < size <= n - t and remaining > 0, "invalid next order")
        return (t + size, remaining - 1)

    start_a = advance(left, 0, 0, ORDERS)
    start_b = advance(right, 0, 0, ORDERS)
    discount = start_a[0] - start_b[0] if tariff == 0.5 else 0

    @lru_cache(maxsize=None)
    def count(t, x, a, b):
        if a[1] < 0 and b[1] < 0:
            delta = 2 * (a[0] - b[0]) - discount
            return Counter({delta: comb(n - t, failures - x)})
        end = min(depth for depth, remaining in (a, b) if remaining >= 0)
        length = end - t
        possible = range(
            max(0, failures - x - (n - end)), min(length, failures - x) + 1
        )
        result = Counter()
        for extra in possible:
            z = x + extra
            u = advance(left, end, z, a[1]) if a[1] >= 0 and a[0] == end else a
            v = advance(right, end, z, b[1]) if b[1] >= 0 and b[0] == end else b
            paths = comb(length, extra)
            for value, multiplicity in count(end, z, u, v).items():
                result[value] += paths * multiplicity
        return result

    histogram = count(0, 0, start_a, start_b)
    required(sum(histogram.values()) == comb(n, failures), "missing order paths")
    return histogram


def convolve(a, b):
    result = Counter()
    for x, u in a.items():
        for y, v in b.items():
            result[x + y] += u * v
    return result


def permutation_summary(streams, comparison, observed):
    dist = Counter({0: 1})
    for rows in streams.values():
        n = len(rows)
        old = sum(row["old"] for row in rows)
        failures = n - sum(row["candidate"] for row in rows)
        dist = convolve(dist, row_histogram(n, old, failures, DROP, comparison))
    required(
        all(2 * value in dist for value in observed), "replay outside order support"
    )
    total = sum(dist.values())
    mean = Fraction(sum(delta * w for delta, w in dist.items()), 2 * total)
    positive = sum(w for delta, w in dist.items() if delta > 0)
    zero = dist[0]
    negative = total - zero - positive
    return {
        "minimum": min(dist) / 2,
        "maximum": max(dist) / 2,
        "mean": float(mean),
        "mean_exact": str(mean),
        "p_positive": positive / total,
        "p_zero": zero / total,
        "p_negative": negative / total,
        "pattern_counts": {
            k: str(v)
            for k, v in (("positive", positive), ("zero", zero), ("negative", negative))
        },
    }


def exhaustive_check():
    """Compare path counts to direct execution on every binary length-eight row."""
    n, drop = 8, 2
    for old in (7, 8):
        histograms = {name: [Counter() for _ in range(n + 1)] for name in DIFFERENCES}
        for bits in product((0, 1), repeat=n):
            rows = [
                {"task": "test", "id": str(i), "old": int(i < old), "candidate": b}
                for i, b in enumerate(bits)
            ]
            outcomes = replay(rows, SEED, drop)
            for comparison, amount in outcomes["differences"].items():
                histograms[comparison][n - sum(bits)][2 * amount] += 1
        for comparison, observed in histograms.items():
            for failures, counts in enumerate(observed):
                expected = row_histogram(n, old, failures, drop, comparison)
                required(
                    counts == expected,
                    f"path mismatch for {old} {comparison} {failures}",
                )
    return {
        "rows": 2 * 2**n,
        "trials": n,
        "old_successes": [7, 8],
        "drop": drop,
        "histograms_checked": 2 * len(DIFFERENCES) * (n + 1),
    }


def widespread_check(summary):
    """Independent binomial check for one failure on each formerly perfect row."""
    counts = Counter()
    weighted = 0
    for late in range(9):
        ways = comb(8, late) * 13**late * 37 ** (8 - late)
        saving = 13 * late - 52
        weighted += ways * saving
        counts["positive" if saving > 0 else "negative" if saving < 0 else "zero"] += (
            ways
        )
    paths = {k: int(v) for k, v in summary["pattern_counts"].items()}
    probability = Fraction(counts["negative"], 50**8)
    mean = Fraction(weighted, 50**8)
    for sign, value in counts.items():
        required(
            Fraction(value, 50**8) == Fraction(paths[sign], sum(paths.values())),
            "binomial sign probability mismatch",
        )
    required(str(mean) == summary["mean_exact"], "binomial mean mismatch")
    return {
        "perfect_tasks": 8,
        "late_failure_probability": "13/50",
        "mean_saving": str(mean),
        "joint_costlier_probability": str(probability),
    }


def sample_summary(values):
    return {
        "minimum": min(values),
        "median": median(values),
        "maximum": max(values),
        "positive": sum(v > 0 for v in values),
        "zero": values.count(0),
        "negative": sum(v < 0 for v in values),
        "first_minimum_seed": values.index(min(values)),
        "first_maximum_seed": values.index(max(values)),
    }


def evaluate(name):
    cases = bank(name)
    streams = ordered(cases, SEED)
    truth = targets(streams, DROP)
    census = run(cases, rule="full", seed=SEED, drop=DROP, first_rate=0.5)
    check(census, streams, truth, DROP, 0.5)
    required(census["waves"] == [600], "expected 600 complete candidate grades")
    example = replay(cases, SEED, DROP)
    for rate, suffix in ((0.5, "half"), (1.0, "flat")):
        union = run(
            cases,
            rule="guard",
            seed=SEED,
            drop=DROP,
            orders=ORDERS,
            first_rate=rate,
            forecast="beta",
        )
        check(union, streams, truth, DROP, rate)
        example["schedules"][f"guard_{suffix}"] = cost(union["waves"], rate)
    additional = [replay(cases, seed, DROP)["differences"] for seed in ADDITIONAL]
    summaries, exact = {}, {}
    for key in DIFFERENCES:
        values = [record[key] for record in additional]
        summaries[key] = sample_summary(values)
        exact[key] = permutation_summary(
            streams, key, values + [example["differences"][key]]
        )
    return {
        "full_table": truth,
        "reference": example,
        "additional_orders": summaries,
        "all_orders": exact,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="compare against the saved JSON"
    )
    args = parser.parse_args()
    output = {
        "fewerevals": __version__,
        "design": {
            "reference_seed": SEED,
            "additional_seeds": list(ADDITIONAL),
            "drop": DROP,
            "orders": ORDERS,
            "forecast": "beta",
            "tasks": 12,
            "attempts": 50,
            "full_half_units": 300,
            "full_flat_units": 600,
            "comparison_columns": ["left", "right", "realized_first_rate"],
            "differences_left_minus_right": DIFFERENCES,
        },
        "exhaustive_check": exhaustive_check(),
        "scenarios": {name: evaluate(name) for name in SCENARIOS},
    }
    output["widespread_check"] = widespread_check(
        output["scenarios"]["widespread"]["all_orders"]["joint_saving_half"]
    )
    text = json.dumps(output, sort_keys=True, indent=2, allow_nan=False)
    if args.check:
        if json.loads(text) != json.loads(REFERENCE.read_text(encoding="utf-8")):
            raise SystemExit("Results differ from the saved comparison")
        print(
            "Matched the saved comparison, exhaustive checks and order distributions."
        )
    else:
        print(text)


if __name__ == "__main__":
    main()
