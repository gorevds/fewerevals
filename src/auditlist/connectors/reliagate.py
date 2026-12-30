"""Optional all-attempt consistency gate using the installed Reliagate package."""

from collections import Counter
from importlib.metadata import version

from ..data import bit, index
from ..metrics import _integer, _number, _probability


def evaluate(cases, *, k=1, alpha=0.05, max_regression=0.05):
    """Evaluate two complete versions with Reliagate's own metrics and gate.

    The native gate tests a change in the fraction of always-successful tasks.
    Its decision is independent of the selected k for the descriptive metrics.
    """
    _integer("k", k, 1)
    alpha = _probability("alpha", alpha)
    limit = _number("max_regression", max_regression)
    if not 0 <= limit <= 1:
        raise ValueError("max_regression must lie in [0, 1]")
    table = index(cases)
    values = []
    counts = Counter()
    for (task, _), row in table.items():
        old, new = bit(row.get("old")), bit(row.get("candidate"))
        values.append((task, counts[task], old, new))
        counts[task] += 1
    if k > min(counts.values()):
        raise ValueError("every task must have at least k attempts")

    import reliagate

    def experiment(name, column):
        # Both versions share one mapping from opaque attempt IDs to integers.
        return reliagate.EvalRun(
            name,
            [
                reliagate.Run(record[0], record[1], bool(record[column]))
                for record in values
            ],
        )

    def metrics(experiment):
        return {
            "pass_at_k": reliagate.pass_at_k(experiment, k),
            "pass_power_k": reliagate.pass_pow_k(experiment, k),
        }

    baseline = experiment("old", 2)
    candidate = experiment("candidate", 3)
    report = reliagate.gate(baseline, candidate, alpha=alpha, max_regression=limit)
    if report.decision == "error":
        raise ValueError(f"Reliagate gate rejected the experiment: {report.reason}")
    status = {"pass": "PASS", "regression": "FAIL", "inconclusive": "INCONCLUSIVE"}
    return {
        "package": "reliagate",
        "version": version("reliagate"),
        "decision": status[report.decision],
        "calls": len(table),
        "k": k,
        "old": metrics(baseline),
        "new": metrics(candidate),
        "native": report.to_dict(),
    }
