"""Finite audit lists for repeated or paired binary grades. One means success."""

from bisect import bisect_right
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import comb, lcm
from random import SystemRandom
from collections import Counter
from collections.abc import Mapping

from . import calibration

DISCRETE = ("cal-hochberg", "pooled", "cal-pooled")
PREFIX_RULES = ("exact", "fixed", "hochberg", "closed") + DISCRETE
DEPENDENCE = calibration.DEPENDENCE

__all__ = [
    "Row",
    "Report",
    "paired",
    "repeated",
    "audit",
    "replay",
    "PREFIX_RULES",
    "DEPENDENCE",
]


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
    cutoff: Fraction | None = None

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
    cutoff: Fraction | None
    records: tuple
    submitted: int
    waves: tuple
    dependence: str = "independent"
    effective_beta: Fraction | None = None

    @property
    def listed(self):
        if self.status != "COMPLETE":
            raise RuntimeError("No completed list")
        return tuple(r.row for r in self.records if r.status == "VERIFIED")


def fraction_text(value):
    """Serialize exact levels even when a harmonic denominator has thousands of digits."""
    try:
        return str(value)
    except ValueError:
        from decimal import Decimal

        numerator = format(Decimal(value.numerator), "f")
        if value.denominator == 1:
            return numerator
        return numerator + "/" + format(Decimal(value.denominator), "f")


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


@lru_cache(maxsize=1024)
def _mixture(n, h):
    """Alternative failure counts with integer weights over a common scale."""
    weights = {}
    for a, w in ((0, 4), (1, 2), (3, 2), (6, 1), (9, 1)):
        b = a * h // 10
        weights[b] = weights.get(b, 0) + w
    common = lcm(*(comb(n, b) for b in weights))
    parts = tuple((b, w * (common // comb(n, b))) for b, w in weights.items())
    return parts, 10 * common, comb(n, h)


@lru_cache(120000)
def evidence(n, h, t, x):
    """Inverse likelihood mixture. Called before verification, x is failures."""
    if t - x > n - h:
        return Fraction(0)
    if t == 0:
        return Fraction(1)
    parts, scale, total = _mixture(n, h)
    null = scale * comb(n - t, h - x)
    alt = total * sum(w * comb(n - t, b - x) for b, w in parts if b >= x)
    return Fraction(null, alt) if null < alt else Fraction(1)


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


def _discrete_cutoff(design, grids, frozen, rule, level, prior=None):
    """Invert the gate on attainable raw scores, including equality at a stop."""
    raw, cdf = grids[design]
    if rule == "cal-hochberg" or len(grids) == 1:
        return raw[bisect_right(cdf, level / (sum(frozen.values()) + 1)) - 1]
    calibrated = rule == "cal-pooled"

    def stops(i):
        z = cdf[i] if calibrated else raw[i]
        charge = cdf[i]
        for other, count in frozen.items():
            charge += count * calibration.lookup(grids[other], z, calibrated)
            if charge > level:
                return False
        return True

    # Adding verified rows can only tighten a gate. Usually the old
    # cutoff still works, or it moves down by just one support point.
    top = (
        bisect_right(cdf, level) - 1 if prior is None else bisect_right(raw, prior) - 1
    )
    if not top or stops(top):
        return raw[top]
    if top == 1 or stops(top - 1):
        return raw[top - 1]
    lo, hi = 0, top - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if stops(mid):
            lo = mid
        else:
            hi = mid
    return raw[lo]


class _State:
    def __init__(self, row, spec):
        self.row = row
        self.order = spec.slots
        self.n = len(self.order)
        self.h = spec.failures
        self.design = self.n, self.h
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

    def record(self, q, discrete):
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
        local = q if discrete and self.x < self.h <= self.n else None
        return Record(
            self.row, self.h, self.order, tuple(self.bits), status, self.p, local
        )


def _run(
    rows,
    submit,
    mode,
    *,
    rule="hochberg",
    beta=Fraction(1, 100),
    dependence="independent",
    budget=None,
    width=None,
):
    if not isinstance(rows, Mapping) or not callable(submit):
        raise ValueError("Supply a mapping and a batch callback")
    if rule not in PREFIX_RULES:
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
    designs = tuple(s.design for s in states if s.n >= s.h)
    m = len(designs)
    level = calibration.effective_level(designs, beta, rule, dependence)
    discrete = rule in DISCRETE
    grids = {d: calibration.boundary(d) for d in set(designs)} if discrete else {}
    local = {}
    previous = -1
    q = None

    zero = Fraction(0)

    def gate(state):
        return local.get(state.design, zero) if discrete else q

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
            tuple(s.record(gate(s), discrete) for s in states),
            bill,
            tuple(waves),
            dependence,
            level,
        )

    while True:
        verified = [s for s in states if s.x == s.h]
        if not discrete:
            q = cutoff(rule, m, [s.p for s in verified], level)
        elif len(verified) != previous:
            frozen = Counter(s.design for s in verified)
            local = {
                d: _discrete_cutoff(d, grids, frozen, rule, level, local.get(d))
                for d in grids
            }
            previous = len(verified)
        if not any(s.needs(gate(s)) for s in states):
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
            count = s.due(gate(s), remaining)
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
