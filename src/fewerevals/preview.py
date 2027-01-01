"""Forecast the work of an audit from old results only. No candidate calls."""

from collections import defaultdict
from functools import lru_cache
from itertools import accumulate
from math import comb, expm1, log1p
from random import Random

from .data import grade, index
from .runtime import EXACT, RANK, run

RULES = ("exact", "adaptive", "one-look", "hochberg", "pooled")
# Forecast plans and boundary distributions support up to 200 attempts per task.
LONG_RULES = ("exact", "minimax", "hochberg")


def _tasks(cases, mode):
    """Return task -> (relevant attempts, old failures, old successes)."""
    grades = defaultdict(list)
    for (task, _), row in index(cases).items():
        grades[task].append(row["old"])
    table = {}
    for task, old in grades.items():
        wins = sum(old)
        # Paired audits concern previous successes only, as in the planner.
        table[task] = (
            (wins, 0, wins) if mode == "paired" else (len(old), len(old) - wins, wins)
        )
    return table


@lru_cache(maxsize=4096)
def tails(n, failures, successes):
    """Chance of at least k failures in n new attempts, for k = 0, ..., n.

    The failure rate has a uniform prior updated on the old results. The
    integer weights count C(f+x, x) C(s+n-x, n-x) for x new failures.
    """
    weight = comb(successes + n, n)
    weights = [weight]
    for x in range(n):
        weight = (
            weight * (failures + x + 1) * (n - x) // ((x + 1) * (successes + n - x))
        )
        weights.append(weight)
    total = comb(failures + successes + n + 1, n)
    above = list(accumulate(reversed(weights)))[::-1]
    if above[0] != total:
        raise ArithmeticError("Incomplete forecast distribution")
    return tuple(count / total for count in above)


def alarms(tasks, drop, guard=False):
    """Chance that any unchanged task is listed, and the expected number.

    With guard one failure lists a previously perfect task.
    """
    chances = []
    for n, failures, successes in tasks.values():
        need = 1 if guard and not failures else failures + drop
        if need <= n:
            chances.append(tails(n, failures, successes)[need])
    if 1.0 in chances:
        return 1.0, sum(chances)
    return -expm1(sum(log1p(-p) for p in chances)), sum(chances)


def plan(
    cases,
    *,
    drop=1,
    mode="repeated",
    rules=None,
    orders=3,
    beta=0.01,
    dependence="independent",
    first_rate=1.0,
    repeats=20,
    seed=7,
    target=0.05,
):
    """Preview grades, orders and false alarms if nothing has changed.

    Each simulated audit draws a failure rate for every task from a uniform
    prior updated on its old results. This matches the default forecast of the
    adaptive planner. Candidate grades in the input are ignored.
    """
    if mode not in ("paired", "repeated"):
        raise ValueError("Unknown mode")
    for name, value, top in (("drop", drop, None), ("repeats", repeats, 1000)):
        if type(value) is not int or value < 1 or (top and value > top):
            raise ValueError(
                f"{name} must be an integer of at least 1"
                + (f" and at most {top}" if top else "")
            )
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if not 0 < target < 1:
        raise ValueError("target must lie strictly between 0 and 1")
    bank = [
        {"task": task, "id": k, "old": grade(row, "old")}
        for (task, k), row in index(cases).items()
    ]
    tasks = _tasks(bank, mode)

    longest = max(n for n, _, _ in tasks.values())
    if rules is None:
        rules = RULES if longest <= 200 else LONG_RULES
    rules = tuple(dict.fromkeys(rules))
    known = EXACT + ("one-look",) + RANK[1:]
    if not rules or not set(rules) <= set(known):
        raise ValueError("Choose rules from " + ", ".join(known))
    guard = bool({"guard", "dual"} & set(rules))
    curve = []
    for d in range(1, max(longest, 1) + 1):
        any_task, expected = alarms(tasks, d, guard)
        curve.append(dict(drop=d, any_task=any_task, expected_tasks=expected))
        if any_task <= target and d >= drop:
            break
    quiet = next((c["drop"] for c in curve if c["any_task"] <= target), None)
    here = alarms(tasks, drop, guard)

    seen = {rule: [] for rule in rules}
    for r in range(repeats):
        rng = Random(f"{seed}/{r}")
        rate = {t: rng.betavariate(1 + f, 1 + s) for t, (_, f, s) in tasks.items()}
        rows = [
            dict(row, candidate=int(rng.random() >= rate[row["task"]])) for row in bank
        ]
        for rule in rules:
            report = run(
                rows,
                rule=rule,
                drop=drop,
                mode=mode,
                orders=orders,
                seed=seed + r,
                beta=None if rule in EXACT else beta,
                dependence=dependence if rule in RANK[1:] else "independent",
                first_rate=first_rate,
            )
            seen[rule].append(report)
    forecast = []
    for rule, reports in seen.items():
        calls = [r["calls"] for r in reports]
        mean = sum(calls) / repeats
        census = reports[0]["eligible"]
        units = sum(r["flat_units"] for r in reports) / repeats
        whole = reports[0]["first_rate"] * census
        forecast.append(
            dict(
                rule=rule,
                may_omit=rule not in EXACT,
                mean_calls=mean,
                lowest_calls=min(calls),
                highest_calls=max(calls),
                saving=1 - mean / census if census else None,
                mean_orders=sum(r["rounds"] for r in reports) / repeats,
                mean_flat_units=units,
                flat_saving=1 - units / whole if whole else None,
            )
        )
    return dict(
        schema="fewerevals/plan-v1",
        assumption="unchanged success rates",
        mode=mode,
        drop=drop,
        orders=orders,
        first_rate=first_rate,
        beta=None if set(rules) <= set(EXACT) else str(beta),
        repeats=repeats,
        seed=seed,
        tasks=len(tasks),
        enrolled=len(bank),
        eligible=sum(n for n, f, _ in tasks.values() if f + drop <= n),
        consistency=guard,
        false_alarm=here[0],
        false_alarm_tasks=here[1],
        target=target,
        quiet_drop=quiet,
        drops=curve,
        forecast=forecast,
    )
