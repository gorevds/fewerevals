"""Reproducible offline replay through two optional packages and FewerEvals."""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from statistics import median
from importlib.metadata import version

from fewerevals import __version__, compare, run
from fewerevals.connectors import agentassay, reliagate
from fewerevals.metrics import mcnemar
from fewerevals.sequential import decide


SCENARIOS = {
    "control": (range(0), 0),
    "small": (range(2), 1),
    "widespread": (range(8), 1),
    "large": (range(8), 18),
    "localized": (range(8, 10), 18),
}
ALPHA = 0.05
K = 3
DROP = 15
FIRST_RATE = 0.5


def bank(scenario):
    """Twelve tasks of 50 trials. Eight perfect baselines and four at 45/50."""
    affected, loss = SCENARIOS[scenario]
    rows = []
    for i in range(12):
        for j in range(50):
            old = int(i < 8 or j < 45)
            new = 0 if i in affected and j < loss else old
            rows.append(
                {"task": f"T{i + 1:02d}", "id": str(j), "old": old, "candidate": new}
            )
    return rows


def ordered(rows, seed):
    """Reproduce the repeated-mode runner's within-task permutations."""
    tasks = defaultdict(list)
    for row in rows:
        tasks[row["task"]].append(row)
    rng = random.Random(seed)
    for attempts in tasks.values():
        rng.shuffle(attempts)
    return tasks


def replay(scenario, seed):
    cases = bank(scenario)
    streams = ordered(cases, seed)
    old = {t: [row["old"] for row in rows] for t, rows in streams.items()}
    new = {t: [row["candidate"] for row in rows] for t, rows in streams.items()}
    rg = reliagate.evaluate(cases, k=K, alpha=ALPHA, max_regression=0.05)
    fixed = compare(old, new, k=K, alpha=ALPHA)
    for side in ("old", "new"):
        for key in ("pass_at_k", "pass_power_k"):
            if not math.isclose(
                rg[side][key], fixed[side][key], abs_tol=1e-14, rel_tol=0
            ):
                raise ArithmeticError(f"Reliability metric mismatch for {side} {key}")

    native = rg["native"]
    gate = native["comparison"]
    indicator = mcnemar(
        [int(all(old[t])) for t in streams],
        [int(all(new[t])) for t in streams],
    )
    if gate["test_used"] != "mcnemar_exact" or not math.isclose(
        indicator["p_two_sided"], gate["p_value"], abs_tol=1e-14, rel_tol=0
    ):
        raise ArithmeticError("McNemar test mismatch on the all-attempt indicators")
    result = {
        "fewerevals_consistency_p": indicator["p_two_sided"],
        "accuracy_delta": fixed["delta"],
        "pass_at_k": [fixed[side]["pass_at_k"] for side in ("old", "new")],
        "pass_power_k": [fixed[side]["pass_power_k"] for side in ("old", "new")],
        "reliagate": {
            "decision": rg["decision"],
            "calls": rg["calls"],
            "exit_code": native["exit_code"],
            "consistent": [native["base_pass_pow_n"], native["new_pass_pow_n"]],
            "test": gate["test_used"],
            "p_value": gate["p_value"],
            "lost_consistency": gate["c_lost"],
        },
        "fewerevals_fixed": {
            "decision": fixed["decision"],
            "calls": len(cases),
            "regressions": fixed["regressions"],
            "improvements": fixed["improvements"],
        },
    }
    candidate_order = [row for rows in streams.values() for row in rows]
    aa = agentassay.evaluate(candidate_order, alpha=ALPHA, beta=ALPHA)
    result["agentassay_sprt"] = {
        "decision": aa["decision"],
        "calls": aa["calls"],
        "regressions": aa["regressions"],
        "inconclusive": [
            t for t, r in aa["tasks"].items() if r["decision"] == "INCONCLUSIVE"
        ],
    }

    answer = sorted(t for t in old if sum(old[t]) - sum(new[t]) >= DROP)
    for rule in ("full", "exact", "adaptive", "sprt", "paired", "precision"):
        finite = rule in ("full", "exact", "adaptive")
        report = run(
            cases,
            rule=rule,
            seed=seed,
            drop=DROP,
            orders=3,
            first_rate=FIRST_RATE,
            beta=None if finite else ALPHA,
        )
        if report["reason"]:
            raise RuntimeError(report["reason"])
        if finite and (
            not report["complete"] or sorted(report["regressions"]) != answer
        ):
            raise ArithmeticError(f"{rule} disagrees with the full table")
        if not finite:
            params = {"beta": ALPHA / len(old)} if rule == "sprt" else {}
            for task, row in report["tasks"].items():
                direct = decide(
                    rule,
                    old[task],
                    new[task],
                    alpha=ALPHA / len(old),
                    max_pairs=len(new[task]),
                    **params,
                )
                if any(
                    row["monitor"][key] != direct[key]
                    for key in ("decision", "pairs", "successes", "reason")
                ):
                    raise ArithmeticError(f"Monitor replay mismatch for {task} {rule}")
        result["fewerevals_" + rule] = {
            "decision": report["decision"],
            "calls": report["calls"],
            "rounds": report["rounds"],
            "regressions": report["regressions"],
            "inconclusive": [
                t
                for t, row in report["tasks"].items()
                if row["status"] == "INCONCLUSIVE"
            ],
        }
    return result


def order_check(count):
    """Repeat the synthetic cases with seeds 0 through count - 1."""
    output = {}
    for scenario in SCENARIOS:
        runs = [replay(scenario, seed) for seed in range(count)]
        methods = {}
        for method, result in runs[0].items():
            if not isinstance(result, dict):
                continue
            calls = [r[method]["calls"] for r in runs]
            methods[method] = {
                "minimum": min(calls),
                "median": median(calls),
                "maximum": max(calls),
                "decisions": dict(Counter(r[method]["decision"] for r in runs)),
            }
        output[scenario] = methods
    return {"first_seed": 0, "count": count, "scenarios": output}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261230)
    parser.add_argument(
        "--order-check",
        type=int,
        default=0,
        help="also replay the first N nonnegative integer seeds",
    )
    args = parser.parse_args()
    if args.order_check < 0:
        parser.error("--order-check must be nonnegative")
    report = {
        "versions": {
            "fewerevals": __version__,
            "agentassay": version("agentassay"),
            "reliagate": version("reliagate"),
        },
        "design": {
            "seed": args.seed,
            "tasks": 12,
            "attempts": 50,
            "k": K,
            "drop": DROP,
            "first_rate": FIRST_RATE,
            "adaptive_orders": 3,
            "alpha": ALPHA,
            "sprt_beta": ALPHA,
            "sprt_p_bad": 0.7,
            "sprt_p_good": 0.9,
            "unit": "candidate grades consumed from synthetic replay",
            "metric_order": ["old", "new"],
        },
        "scenarios": {name: replay(name, args.seed) for name in SCENARIOS},
    }
    if args.order_check:
        report["order_check"] = order_check(args.order_check)
    print(json.dumps(report, indent=2, allow_nan=False, sort_keys=True))


if __name__ == "__main__":
    main()
