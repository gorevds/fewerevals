"""Short text for people. Reports keep every detail in JSON, HTML and JUnit."""

from .preview import alarms


def _names(tasks, limit=5):
    tasks = [str(t) for t in tasks]
    more = len(tasks) - limit
    return ", ".join(tasks[:limit]) + (f" and {more} more" if more > 0 else "")


def _count(n, noun):
    return f"{n:,} {noun}" + ("" if n == 1 else "s")


def summarize(report):
    """A few lines on the decision, its cost and its main limit."""
    decision = report.get("decision", "INCONCLUSIVE")
    lines = []
    if "improvements" in report and "delta" in report:
        return _paired(report)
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
            cost += f" in {_count(report['rounds'], 'order')}"
        lines.append(cost + ".")
    if decision == "PASS" and report.get("allowance") is not None:
        lines.append(
            f"The rule may omit a loss. Its nominal risk limit is {report['allowance']}."
        )
    if decision == "FAIL" and report.get("mode") == "repeated" and report.get("drop"):
        # Repeated trials vary by chance. Put the list into proportion.
        tasks = {
            t: (r["n"], r["n"] - r["old"], r["old"]) for t, r in report["tasks"].items()
        }
        chance, _ = alarms(tasks, report["drop"], report["rule"] in ("guard", "dual"))
        if chance > 0.05:
            lines.append(
                f"At drop {report['drop']} chance alone would list a task in "
                f"{_percent(chance)} of audits with unchanged success rates."
            )
    return "\n".join(lines)


def _paired(report):
    """Describe a fixed-sample comparison. Its decision tests single tasks."""
    worse, better = report["regressions"], report["improvements"]
    total = len(report["tasks"])
    lines = [
        f"{report['decision']}. "
        + (
            f"Confirmed loss on {_count(len(worse), 'task')}: {_names(worse)}."
            if worse
            else "No task has a confirmed loss."
        )
        + f" Confirmed gains: {len(better):,} of {total:,}.",
        f"Mean accuracy was {report['old']['accuracy']:.1%} and is now "
        f"{report['new']['accuracy']:.1%}. The decision tests each task, not this mean.",
    ]
    if report.get("bootstrap"):
        low, high = report["bootstrap"]["interval"]
        lines.append(
            f"Approximate bootstrap interval for the change: "
            f"{100 * low:+.1f} to {100 * high:+.1f} points."
        )
    return "\n".join(lines)


def spread(report):
    """Describe how the cost of one rule varies with the order of the trials."""
    n = report["repeats"]
    return (
        f"{report['rule']} over {_count(n, 'random order')} of the saved grades:\n"
        f"Flat cost {report['mean']:,.1f} on average, {report['minimum']:,.1f} to "
        f"{report['maximum']:,.1f}. One full order costs {report['census']:,.1f}.\n"
        f"Cheaper than the full order in {report['cheaper']:,}, more expensive in "
        f"{report['more_expensive']:,}. A loss was missed in {report['missed_orders']:,}."
    )


def table(comparison):
    """Compare rules on one matched order. Savings refer to the first row."""
    head = ("rule", "decision", "grades", "orders", "flat cost", "missed")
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
    return _columns(head, rows, left=2)


def _columns(head, rows, left):
    width = [max(len(x[i]) for x in (head, *rows)) for i in range(len(head))]
    return "\n".join(
        "  ".join(
            x.ljust(w) if i < left else x.rjust(w)
            for i, (x, w) in enumerate(zip(row, width))
        ).rstrip()
        for row in (head, *rows)
    )


def outlook(forecast):
    """Expected work if nothing changed, and how often noise alone is listed."""
    # A discount applies to the first order only, so it changes the saving.
    priced = forecast["first_rate"] != 1
    key = "flat_saving" if priced else "saving"
    saved = "price saved" if priced else "saved"
    head = ("rule", "grades", "range", saved, "orders", "may miss a loss")
    rows = [
        (
            r["rule"],
            f"{r['mean_calls']:,.0f}",
            f"{r['lowest_calls']:,}-{r['highest_calls']:,}",
            "" if r[key] is None else f"{r[key]:.0%}",
            f"{r['mean_orders']:.1f}",
            "yes" if r["may_omit"] else "no",
        )
        for r in forecast["forecast"]
    ]
    drop, quiet = forecast["drop"], forecast["quiet_drop"]
    lines = [
        f"{_count(forecast['tasks'], 'task')}, {_count(forecast['eligible'], 'eligible grade')}. "
        "Forecast for unchanged success rates:",
        _columns(head, rows, left=1),
        f"At drop {drop} chance alone lists a task in {_percent(forecast['false_alarm'])} of audits.",
    ]
    if quiet and quiet > drop:
        lines.append(
            f"Drop {quiet} is the smallest that keeps this within {forecast['target']:.0%}."
        )
    elif quiet is None:
        lines.append(f"No drop keeps this within {forecast['target']:.0%}.")
    return "\n".join(lines)


def _percent(p):
    if 0 < p < 0.001:
        return "under 0.1%"
    return "over 99.9%" if 0.999 < p < 1 else f"{p:.1%}"
