"""Short text for people. Reports keep every detail in JSON, HTML and JUnit."""


def _names(tasks, limit=5):
    tasks = [str(t) for t in tasks]
    more = len(tasks) - limit
    return ", ".join(tasks[:limit]) + (f" and {more} more" if more > 0 else "")


def _count(n, noun):
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def summarize(report):
    """One or two lines on the decision, its cost and its main limit."""
    decision = report.get("decision", "INCONCLUSIVE")
    lines = []
    if decision == "INCONCLUSIVE":
        lines.append(
            f"{decision}. {report.get('reason') or 'The evidence is insufficient'}."
        )
        if report.get("verified_so_far"):
            lines.append("Verified so far: " + _names(report["verified_so_far"]) + ".")
    else:
        found = report.get("regressions") or []
        text = f"{decision}. "
        text += (
            f"{_count(len(found), 'task')} listed: {_names(found)}."
            if found
            else "No task listed."
        )
        lines.append(text)
    if "calls" in report and "eligible" in report:
        cost = f"Used {report['calls']:,} of {_count(report['eligible'], 'eligible grade')}"
        if report.get("rounds"):
            cost += f" in {_count(report['rounds'], 'request')}"
        lines.append(cost + ".")
    if decision == "PASS" and report.get("allowance") is not None:
        lines.append(
            f"The rule may omit a loss. Its nominal risk limit is {report['allowance']}."
        )
    return "\n".join(lines)


def table(comparison):
    """Compare rules on one matched order. Savings refer to the first row."""
    head = ("rule", "decision", "grades", "requests", "flat cost", "missed")
    rows = [
        (
            r["rule"],
            r["decision"],
            f"{r['calls']:,}",
            f"{r['rounds']:,}",
            f"{r['flat_units']:,.1f}",
            str(len(r["missed"])),
        )
        for r in comparison
    ]
    width = [max(len(x[i]) for x in (head, *rows)) for i in range(len(head))]
    return "\n".join(
        "  ".join(
            x.ljust(w) if i < 2 else x.rjust(w)
            for i, (x, w) in enumerate(zip(row, width))
        ).rstrip()
        for row in (head, *rows)
    )
