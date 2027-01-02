"""Grading, prompt variants and cost comparisons on one paired bank."""

from collections import defaultdict, Counter
import json
from .data import UnfinishedAnswer, bit, grade, index, strict_json
from .core import DEPENDENCE, DISCRETE
from .runtime import run, EXACT, RANK
from .metrics import compare


def score(output, expected, method="exact"):
    """Local deterministic literal, substring and structured equality checks."""
    if method == "exact":
        return int(str(output).strip() == str(expected).strip())
    if method == "contains":
        if not isinstance(expected, str) or not expected.strip():
            raise ValueError("Empty substring")
        return int(expected.casefold() in str(output).casefold())
    if method == "json":

        def normalized(o):
            if isinstance(o, str):
                o = strict_json(o)
            return json.dumps(o, allow_nan=False, sort_keys=True, separators=(",", ":"))

        try:
            reference = normalized(expected)
        except (TypeError, ValueError, RecursionError) as exc:
            raise ValueError("Invalid expected JSON for the grader") from exc
        try:
            return int(normalized(output) == reference)
        except (TypeError, ValueError, RecursionError):
            return 0
    raise ValueError("Use exact, contains or json")


def model_callback(model, *, grader="exact", judge=None, unfinished="stop"):
    """Only explicit calls submit prompts. Return token totals for generation and scoring.

    A refused, truncated or empty answer stops the audit by default. With
    unfinished="fail" it counts as a failure. An unfinished verdict always stops.
    """
    if unfinished not in ("stop", "fail"):
        raise ValueError("unfinished must be stop or fail")
    from .connectors import models

    def callback(row):
        prompt = row["input"]
        if not isinstance(prompt, str):
            prompt = json.dumps(
                prompt, ensure_ascii=False, sort_keys=True, allow_nan=False
            )
        try:
            answer = models.generate(prompt, **model)
        except UnfinishedAnswer as exc:
            if unfinished == "stop":
                raise
            return dict(exc.tokens, score=0)
        result = {k: answer[k] for k in ("input_tokens", "output_tokens")}
        if judge is None:
            result["score"] = score(answer["text"], row["expected"], grader)
        else:
            review = models.grade(
                prompt, expected=row["expected"], output=answer["text"], **judge
            )
            result["score"] = review["score"]
            for field in ("input_tokens", "output_tokens"):
                result[field] = (
                    None
                    if result[field] is None or review[field] is None
                    else result[field] + review[field]
                )
        return result

    return callback


def analyze(cases, **options):
    a, b = defaultdict(list), defaultdict(list)
    for (name, _), row in index(cases).items():
        a[name].append(grade(row, "old"))
        b[name].append(grade(row, "candidate"))
    return compare(a, b, **options)


def benchmark(
    cases,
    *,
    rules=(
        "full",
        "exact",
        "minimax",
        "static",
        "adaptive",
        "one-look",
        "fixed",
        "hochberg",
        "closed",
    ),
    drop=1,
    mode="repeated",
    orders=3,
    seed=7,
    beta=0.01,
    dependence="independent",
    paper=False,
    first_rate=1.0,
    **prices,
):
    """Use one frozen order per row for all policies. No candidate calls."""
    if not set(prices) <= set(("input_price", "output_price", "forecast")):
        raise ValueError("Unknown comparison option")
    if type(seed) is not int:
        raise ValueError("Comparison requires matched seeded orders")
    if dependence not in DEPENDENCE or type(paper) is not bool:
        raise ValueError("Invalid benchmark settings")
    if paper:
        rules = (*rules, *DISCRETE)
    if dependence == "marginal-grid":
        # The paper has no grid correction for closed Simes. Keep this explicit in the results.
        closed_dependence = "marginal"
    else:
        closed_dependence = dependence
    data = list(index(cases).values())
    output = []
    for rule in dict.fromkeys(("full", *rules)):
        r = run(
            data,
            rule=rule,
            drop=drop,
            mode=mode,
            seed=seed,
            orders=orders,
            beta=None if rule in EXACT else beta,
            dependence=closed_dependence
            if rule == "closed"
            else dependence
            if rule in RANK[1:]
            else "independent",
            first_rate=first_rate,
            **prices,
        )
        taken = set(r["regressions"] or [])
        if rule == "full":
            full = taken
            ref = r["flat_units"]
            cost = r["cost"]
        finite = r["target"] != "monitor"
        truth = full
        if rule in ("guard", "dual"):
            imperfect = {z["task"] for z in data if z["old"] == 0}
            truth = full | {
                z["task"]
                for z in data
                if z["candidate"] == 0 and z["task"] not in imperfect
            }
        if rule in EXACT and (not r["complete"] or taken != truth):
            raise RuntimeError("Exact method disagrees with exhaustive check")
        output.append(
            dict(
                rule=rule,
                calls=r["calls"],
                rounds=r["rounds"],
                complete=r["complete"],
                target=r["target"],
                decision=r["decision"],
                dependence=r.get("dependence"),
                allowance=r["allowance"],
                effective_allowance=r.get("effective_allowance"),
                flat_units=r["flat_units"],
                cost=r["cost"],
                flat_saving=None if not ref else 1 - r["flat_units"] / ref,
                price_saving=None
                if not cost or r["cost"] is None
                else 1 - r["cost"] / cost,
                missed=sorted(truth - taken) if finite and r["complete"] else None,
                added=sorted(taken - truth) if finite and r["complete"] else None,
            )
        )
    return output


def trace_profile(events):
    """Summarize ordered tool calls and errors without storing arguments or outputs."""
    steps = list(events)
    if not steps:
        raise ValueError("Trace is empty")
    tools = []
    for event in steps:
        if (
            not isinstance(event, dict)
            or not isinstance(event.get("tool"), str)
            or not event["tool"]
        ):
            raise ValueError("Expected named tool events")
        if type(event.get("error", False)) is not bool:
            raise ValueError("Binary error flag required")
        tools.append(event["tool"])
    return dict(
        steps=len(tools),
        calls=dict(Counter(tools)),
        errors=sum(e.get("error", False) for e in steps),
        transitions=[list(z) for z in sorted(set(zip(tools, tools[1:])))],
        consecutive_repeats=sum(a == b for a, b in zip(tools, tools[1:])),
    )


def variants(cases, candidate, mutations, *, max_calls=None):
    """Evaluate invariance under named transformations. Each transform preserves the reference."""
    from copy import deepcopy

    rows = list(index(cases).values())
    if not mutations or not all(
        isinstance(k, str) and callable(v) for k, v in mutations.items()
    ):
        raise ValueError("Provide named input transformations")
    required = (1 + len(mutations)) * len(rows)
    if max_calls is not None and required > max_calls:
        raise ValueError("Budget below planned suite")

    def grade(row):
        value = candidate(row)
        return bit(value["score"] if isinstance(value, dict) else value)

    counts = Counter()
    diffs = []
    for r in rows:
        clean = {
            k: deepcopy(v)
            for k, v in r.items()
            if k in ("task", "id", "input", "expected")
        }
        base = grade(deepcopy(clean))
        for name, change in mutations.items():
            copy = deepcopy(clean)
            copy["input"] = change(copy["input"])
            result = grade(copy)
            if result != base:
                diffs.append(
                    dict(
                        task=r["task"], id=r["id"], mutation=name, old=base, new=result
                    )
                )
                if result < base:
                    counts[name] += 1
    return dict(calls=required, changes=diffs, losses={k: counts[k] for k in mutations})


def sensitivity(
    cases,
    *,
    repeats=20,
    seed=7,
    rule="adaptive",
    drop=1,
    mode="repeated",
    orders=3,
    beta=None,
    dependence="independent",
    first_rate=1.0,
    forecast="beta",
):
    """Vary only the within-task order of an already scored bank, never the model."""
    if type(repeats) is not int or not 1 <= repeats <= 1000 or type(seed) is not int:
        raise ValueError("Choose 1 to 1000 orders and a fixed first seed")
    if rule not in EXACT + RANK[1:] + ("one-look",):
        raise ValueError("The order check requires a finite-list rule")
    bank = list(index(cases).values())
    settings = dict(
        mode=mode, drop=drop, orders=orders, first_rate=first_rate, forecast=forecast
    )
    # Calculate the reference separately from all stopping logic.
    rows = defaultdict(list)
    for r in bank:
        grade(r, "old")
        grade(r, "candidate")
        rows[r["task"]].append(r)
    truth = set()
    losses = {}
    for task, records in rows.items():
        loss = sum(
            v["old"] - v["candidate"] for v in records if mode == "repeated" or v["old"]
        )
        guard = all(v["old"] for v in records) and any(
            not v["candidate"] for v in records
        )
        if loss >= drop or (rule in ("guard", "dual") and guard):
            truth.add(task)
            losses[task] = loss
    bills = []
    missed = Counter()
    severity = Counter()
    omitted = Counter()
    for i in range(repeats):
        report = run(
            bank, rule=rule, seed=seed + i, beta=beta, dependence=dependence, **settings
        )
        listed = set(report["regressions"] or [])
        if (
            not report["complete"]
            or listed - truth
            or rule in EXACT
            and listed != truth
        ):
            raise RuntimeError("Reference list check failed")
        bills.append(report["flat_units"])
        missing = truth - listed
        missed[len(missing)] += 1
        severity.update(losses[task] for task in missing)
        omitted.update(missing)
    ref = report["flat_census"]
    return dict(
        rule=rule,
        first_seed=seed,
        dependence=report.get("dependence"),
        allowance=report["allowance"],
        effective_allowance=report.get("effective_allowance"),
        repeats=repeats,
        minimum=min(bills),
        maximum=max(bills),
        mean=sum(bills) / repeats,
        census=ref,
        cheaper=sum(v < ref for v in bills),
        more_expensive=sum(v > ref for v in bills),
        missed_orders=repeats - missed[0],
        missed_total=sum(severity.values()),
        missed_by_task=dict(sorted(omitted.items())),
        loss_profile=[
            dict(
                loss=loss, tasks=count, exposures=count * repeats, misses=severity[loss]
            )
            for loss, count in sorted(Counter(losses.values()).items())
        ],
        missed_tasks_histogram={str(k): v for k, v in sorted(missed.items())},
    )
