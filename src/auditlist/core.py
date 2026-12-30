"""Finite audit lists for repeated or paired binary grades. One means success."""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb
from random import SystemRandom
from collections.abc import Mapping

__all__ = ["Row", "Report", "paired", "repeated", "audit", "replay"]


@dataclass(frozen=True)
class Row:
    slots: tuple[str, ...]
    failures: int


@dataclass(frozen=True)
class Record:
    row: str
    failures_needed: int
    order: tuple
    observed: tuple
    status: str
    p: Fraction

    @property
    def witness(self):
        if self.status != "VERIFIED":
            return ()
        return tuple(slot for slot, bit in zip(self.order, self.observed) if bit == 0)


@dataclass(frozen=True)
class Report:
    status: str
    reason: str
    mode: str
    rule: str
    beta: Fraction
    cutoff: Fraction
    records: tuple
    submitted: int
    waves: tuple

    @property
    def listed(self):
        if self.status != "COMPLETE":
            raise RuntimeError("No completed list")
        return tuple(r.row for r in self.records if r.status == "VERIFIED")


def identifier(s):
    if type(s) is not str or not s or s != s.strip() or not s.isprintable():
        raise ValueError("Require nonempty, printable, unpadded identifiers")
    return s


def old_table(values):
    if not isinstance(values, Mapping) or not values:
        raise ValueError(
            "Provide a nonempty mapping of trial IDs to observed old successes"
        )
    for key, v in values.items():
        identifier(key)
        if type(v) is not int or v not in (0, 1):
            raise ValueError(
                "Historical grades must be integers 1 success or 0 failure"
            )


def paired(old, losses):
    """Count new failures restricted to predeclared items previously correct."""
    old_table(old)
    if type(losses) is not int or not 1 <= losses <= len(old):
        raise ValueError("Provide a positive loss count up to the original row size")
    return Row(tuple(key for key in old if old[key]), losses)


def repeated(old, drop):
    """At least drop fewer successes over the same number of repeated trials."""
    old_table(old)
    if type(drop) is not int or not 1 <= drop <= len(old):
        raise ValueError("Provide a positive drop up to the original number of trials")
    return Row(tuple(old), len(old) - sum(old.values()) + drop)


@lru_cache(120000)
def evidence(n, h, t, x):
    """Inverse likelihood mixture. Called before verification, x is failures."""
    if t - x > n - h:
        return Fraction(0)
    if t == 0:
        return Fraction(1)
    null = Fraction(comb(n - t, h - x), comb(n, h))
    alt = sum(
        Fraction(w * comb(n - t, b - x), 10 * comb(n, b))
        for a, w in ((0, 4), (1, 2), (3, 2), (6, 1), (9, 1))
        for b in (a * h // 10,)
        if b >= x
    )
    return min(Fraction(1), null / alt) if alt else Fraction(1)


def cutoff(rule, m, verified, beta):
    if rule == "exact" or not m:
        return Fraction(0)
    if rule == "fixed":
        return beta / m
    if rule == "hochberg":
        return beta / (len(verified) + 1)
    if rule != "closed":
        raise ValueError("Unknown rule")
    if not verified or min(verified) > beta:
        return beta / (len(verified) + 1)
    values = sorted(verified)
    for j in range(len(values), 0, -1):
        if all(z * (j + 1) > (k + 2) * beta for k, z in enumerate(values[-j:])):
            return beta / (j + 1)
    return beta


class _State:
    def __init__(self, row, spec):
        self.row = row
        self.order = spec.slots
        self.n = len(self.order)
        self.h = spec.failures
        self.bits = []
        self.x = 0
        self.p = Fraction(0 if self.h > self.n else 1)

    def needs(self, q):
        return self.x < self.h and self.p > q

    def advance(self, bit, exact):
        self.bits.append(bit)
        self.x += bit == 0
        if bit and exact:
            if len(self.bits) - self.x > self.n - self.h:
                self.p = Fraction(0)
        elif bit:
            self.p = min(self.p, evidence(self.n, self.h, len(self.bits), self.x))

    def due(self, q, limit):
        if not self.needs(q):
            return 0
        t = len(self.bits)
        hi = min(self.h - self.x, self.n - self.h + 1 - (t - self.x), limit)
        # Earliest all-success stop, capped at verification distance and width.
        if not q:
            return hi
        lo = 1
        while lo < hi:
            mid = (lo + hi) // 2
            if evidence(self.n, self.h, t + mid, self.x) <= q:
                hi = mid
            else:
                lo = mid + 1
        return lo

    def record(self, q):
        status = (
            "INELIGIBLE"
            if self.n < self.h
            else "VERIFIED"
            if self.x == self.h
            else "REFUTED"
            if self.p == 0
            else "PAUSED"
            if self.p <= q
            else "UNRESOLVED"
        )
        return Record(self.row, self.h, self.order, tuple(self.bits), status, self.p)


def _run(
    rows,
    submit,
    mode,
    *,
    rule="hochberg",
    beta=Fraction(1, 100),
    budget=None,
    width=None,
):
    if not isinstance(rows, Mapping) or not callable(submit):
        raise ValueError("Supply a mapping and a batch callback")
    if rule not in ("hochberg", "closed", "fixed", "exact"):
        raise ValueError("Unknown rule")
    if type(beta) is not Fraction or not 0 < beta < 1:
        raise ValueError("Use a Fraction strictly between zero and one")
    for value, minimum in [(budget, 0), (width, 1)]:
        if value is not None and (type(value) is not int or value < minimum):
            raise ValueError("Invalid grade budget or batch width")
    states = []
    rng = SystemRandom()
    for name, spec in rows.items():
        identifier(name)
        if (
            type(spec) is not Row
            or type(spec.slots) is not tuple
            or type(spec.failures) is not int
            or spec.failures < 1
        ):
            raise ValueError(
                "Use Row with a tuple of trial IDs and a positive failure threshold"
            )
        ids = [identifier(z) for z in spec.slots]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate trial")
        if mode == "RANDOMIZED":
            rng.shuffle(ids)
        states.append(_State(name, Row(tuple(ids), spec.failures)))
    m = sum(s.n >= s.h for s in states)
    maximum = sum(s.n for s in states)
    waves = []
    bill = 0

    def finish(reason):
        return Report(
            "DEFER" if reason else "COMPLETE",
            reason,
            mode,
            rule,
            beta,
            q,
            tuple(s.record(q) for s in states),
            bill,
            tuple(waves),
        )

    while True:
        q = cutoff(rule, m, [s.p for s in states if s.x == s.h], beta)
        if not any(s.needs(q) for s in states):
            return finish("")
        if budget is not None and bill == budget:
            return finish("budget exhausted")
        cap = min(width or maximum, maximum if budget is None else budget - bill)
        batch = []
        owners = []
        for s in states:
            remaining = cap - len(batch)
            if not remaining:
                break
            count = s.due(q, remaining)
            offset = len(s.bits)
            batch.extend((s.row, i) for i in s.order[offset : offset + count])
            owners.extend([s] * count)
        if not batch:
            raise RuntimeError("No next probe")
        request = tuple(batch)
        waves.append(request)
        bill += len(request)
        try:
            response = submit(request)
            if not isinstance(response, Mapping) or set(response) != set(request):
                return finish("missing or unexpected keys")
            values = tuple(response[key] for key in request)
            if any(type(x) is not int or x not in (0, 1) for x in values):
                return finish("invalid or unavailable grade")
        except Exception:
            return finish("callback failed")
        for s, bit in zip(owners, values):
            s.advance(bit, rule == "exact")


def audit(rows, submit, **options):
    """Randomize every row independently, then ask for batches keyed by (row, slot)."""
    return _run(rows, submit, "RANDOMIZED", **options)


def replay(rows, submit, **options):
    """Use the supplied orders. Arbitrary orders give no statistical guarantee."""
    return _run(rows, submit, "REPLAY", **options)
