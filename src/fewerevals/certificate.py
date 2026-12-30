"""Check completed fewerevals reports against explicit external inputs."""

from collections.abc import Mapping
from fractions import Fraction
from math import comb

from .core import Record, Report, Row

__all__ = ["verify"]


def _need(ok, message):
    if not ok:
        raise ValueError(message)


def _identifier(name):
    _need(
        type(name) is str and name and name == name.strip() and name.isprintable(),
        "Invalid identifier",
    )


def _bit(value):
    _need(type(value) is int and value in (0, 1), "Expected an integer success bit")


def _ratio(n, h, x, s):
    # At x failures, s successes the hypergeometric probability has a
    # common denominator for all hypotheses. Cancel it before mixing.
    def weight(k):
        return comb(k, x) * comb(n - k, s)

    num = 10 * weight(h)
    den = sum(weight(k * h // 10) for k in (0, 0, 0, 0, 1, 1, 3, 3, 6, 9))
    return Fraction(num, den) if den else Fraction(1)


def _closed_size(ps, beta, extra):
    # Largest failing subset. With extra=1 reserve the first rank for
    # a hypothetical omission, checking only the remaining ranks.
    p = sorted(ps, reverse=True)
    for count in range(len(p), 0, -1):
        d = count + extra
        if all(d * p[i] > (d - i) * beta for i in range(count)):
            return d
    return extra


def _survivors(values, rule, beta):
    """Apply the full statistical rule to one completely specified endpoint."""
    m = len(values)
    if not m:
        return set()
    if rule == "hochberg":
        ranked = sorted(values, key=values.get, reverse=True)
        for i, key in enumerate(ranked, 1):
            if i * values[key] <= beta:
                return set(ranked[: i - 1])
        return set(ranked)
    if rule == "closed":
        d = _closed_size(values.values(), beta, 0)
        if not d:
            return set()
        return {key for key, p in values.items() if d * p > beta}
    threshold = beta / m if rule == "fixed" else 0
    return {key for key, p in values.items() if p > threshold}


def _cutoff(rule, m, frozen, beta):
    if rule == "exact" or not m:
        return Fraction(0)
    if rule == "fixed":
        return beta / m
    d = len(frozen) + 1 if rule == "hochberg" else _closed_size(frozen, beta, 1)
    return beta / d


def _path(rec, n, h, exact):
    # One (failures, successes, running p) entry per purchased prefix.
    path = [(0, 0, Fraction(int(h <= n)))]
    for bit in rec.observed:
        _bit(bit)
        x, s, p = path[-1]
        _need(x < h and p > 0, "Grade after physical resolution")
        x += 1 - bit
        s += bit
        if s > n - h:
            p = Fraction(0)
        elif not exact and x < h:
            p = min(p, _ratio(n, h, x, s))
        path.append((x, s, p))
    x, s, p = path[-1]
    _need(type(rec.p) is Fraction and rec.p == p, "Incorrect row evidence")
    status = (
        "INELIGIBLE"
        if h > n
        else "REFUTED"
        if not p
        else "VERIFIED"
        if x == h
        else "PAUSED"
    )
    _need(type(rec.status) is str and rec.status == status, "Incorrect physical status")
    return path


def _waves(report, paths, m, width):
    used = {rec.row: 0 for rec in report.records}
    _need(type(report.waves) is tuple, "Invalid waves")
    for wave in report.waves:
        _need(
            type(wave) is tuple and wave and (width is None or len(wave) <= width),
            "Empty or oversized wave",
        )
    cap = width or max(map(len, report.waves), default=0)
    for wave in report.waves:
        frozen = []
        for rec in report.records:
            x, _, p = paths[rec.row][used[rec.row]]
            if x == rec.failures_needed:
                frozen.append(p)
        q = _cutoff(report.rule, m, frozen, report.beta)
        # Reconstruct each wave from pre-wave information only. Linear scan
        # on hypothetical successes, stopping at the first possible endpoint.
        expected = []
        for rec in report.records:
            key, h, n = rec.row, rec.failures_needed, len(rec.order)
            t = used[key]
            x, s, p = paths[key][t]
            if p <= q or x == h:
                continue
            limit = min(h - x, n - h - s + 1, cap - len(expected))
            for j in range(1, limit + 1):
                expected.append((key, rec.order[t + j - 1]))
                used[key] += 1
                if s + j > n - h or (q and _ratio(n, h, x, s + j) <= q):
                    break
            if len(expected) == cap:
                break
        _need(wave == tuple(expected), "Wrong request order or wave size")
        _need(all(used[k] < len(paths[k]) for k in used), "Unobserved request")
    _need(all(used[k] + 1 == len(paths[k]) for k in used), "Unsubmitted observation")


def verify(
    report, rows, *, rule, beta, grades=None, mode=None, width=None, budget=None
):
    """Return True for a consistent COMPLETE report. Raise ValueError on mismatch.

    Optional grades must contain exactly the submitted (row, slot) success bits.
    Supply mode, width and budget to enforce external execution settings.
    """
    _need(
        type(report) is Report
        and type(report.status) is str
        and report.status == "COMPLETE"
        and type(report.reason) is str
        and not report.reason,
        "Expected a completed fewerevals.Report",
    )
    _need(
        type(rule) is str
        and rule in ("closed", "hochberg", "fixed", "exact")
        and type(report.rule) is str
        and report.rule == rule,
        "Wrong rule",
    )
    _need(
        type(beta) is Fraction
        and 0 < beta < 1
        and type(report.beta) is Fraction
        and report.beta == beta,
        "Wrong risk level",
    )
    _need(
        type(report.mode) is str
        and report.mode in ("REPLAY", "RANDOMIZED")
        and (mode is None or (type(mode) is str and mode == report.mode)),
        "Wrong mode",
    )
    _need(width is None or (type(width) is int and width > 0), "Invalid width")
    _need(
        type(report.submitted) is int
        and report.submitted >= 0
        and (budget is None or (type(budget) is int and budget >= report.submitted)),
        "Invalid charge or budget",
    )
    _need(
        isinstance(rows, Mapping)
        and type(report.records) is tuple
        and len(rows) == len(report.records),
        "Wrong roster size",
    )
    paths, lower, upper, listed, observed = {}, {}, {}, {}, {}
    for (name, spec), rec in zip(rows.items(), report.records):
        _identifier(name)
        _need(
            type(rec) is Record
            and type(rec.row) is str
            and rec.row == name
            and name not in paths,
            "Wrong row identity or order",
        )
        _need(
            type(spec) is Row
            and type(spec.slots) is tuple
            and type(spec.failures) is int
            and spec.failures > 0
            and type(rec.failures_needed) is int
            and rec.failures_needed == spec.failures,
            "Wrong row specification",
        )
        n, h = len(spec.slots), spec.failures
        _need(
            type(rec.order) is tuple
            and len(rec.order) == n
            and type(rec.observed) is tuple
            and len(rec.observed) <= n,
            "Invalid prefix",
        )
        for slot in spec.slots + rec.order:
            _identifier(slot)
        _need(
            len(set(spec.slots)) == n and set(rec.order) == set(spec.slots),
            "Invalid slot permutation",
        )
        _need(report.mode != "REPLAY" or rec.order == spec.slots, "Wrong replay order")
        paths[name] = _path(rec, n, h, rule == "exact")
        observed.update(((name, z), b) for z, b in zip(rec.order, rec.observed))
        if h <= n:
            x, _, p = paths[name][-1]
            upper[name] = p
            lower[name] = p if x == h else Fraction(0)
            if x == h:
                listed[name] = p
    if grades is not None:
        _need(isinstance(grades, Mapping), "Invalid external grades")
        for value in grades.values():
            _bit(value)
        _need(dict(grades) == observed, "External grades differ")
    _need(report.submitted == len(observed), "Incorrect submitted count")
    q = _cutoff(rule, len(upper), list(listed.values()), beta)
    _need(type(report.cutoff) is Fraction and report.cutoff == q, "Wrong final cutoff")
    _need(
        all(p <= q for key, p in upper.items() if key not in listed),
        "Insufficient evidence to omit a row",
    )
    for endpoint in (lower, upper):
        _need(
            _survivors(endpoint, rule, beta) == set(listed),
            "Full rule does not certify the reported list",
        )
    _waves(report, paths, len(upper), width)
    return True
