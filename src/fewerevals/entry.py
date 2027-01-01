"""Reconcile historical grades with a separate enrollment before an exact-first audit."""

from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
import csv
from pathlib import Path
import re

from . import core as fewerevals
from .certificate import verify

__all__ = ["Decision", "run"]
_KEYS = {"paired": ("row", "item"), "repeated": ("row", "item", "trial")}


@dataclass(frozen=True)
class Decision:
    status: str
    reason: str
    rule: str
    beta: Fraction | None
    listed: tuple | None
    witnesses: tuple
    paused: tuple
    requested: int
    accepted: int
    batches: tuple
    dependence: str = "independent"
    effective_beta: Fraction | None = None


def _load(path, fields, enrollment):
    grades, targets = {}, {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = csv.reader(f, strict=True)
        header = fields + ("old",) + (("threshold",) if enrollment else ())
        if tuple(next(rows, ())) != header:
            raise ValueError("Expected " + ",".join(header))
        for row in rows:
            if not row:
                continue
            key = tuple(row[: len(fields)])
            if (
                len(row) != len(header)
                or key in grades
                or any(not v or v != v.strip() or not v.isprintable() for v in key)
                or row[len(fields)] not in ("0", "1")
            ):
                raise ValueError("Invalid record or duplicate key")
            grades[key] = int(row[len(fields)])
            if enrollment:
                raw = row[-1]
                if not re.fullmatch("[1-9][0-9]{0,17}", raw):
                    raise ValueError("Expected a positive integer threshold")
                if targets.setdefault(key[:-1], int(raw)) != int(raw):
                    raise ValueError("Inconsistent thresholds in one unit")
    if not grades:
        raise ValueError("Empty roster")
    return grades, targets


def run(
    history,
    enrollment,
    submit,
    *,
    mode,
    rule="exact",
    beta=None,
    width=32,
    budget=None,
    dependence="independent",
):
    """Submit batches of original CSV keys. No final list is exposed after deferral."""
    if mode not in _KEYS or rule not in fewerevals.PREFIX_RULES:
        raise ValueError("Unknown mode or rule")
    if rule == "exact":
        if beta is not None:
            raise ValueError("Exact mode takes no risk allowance")
    elif type(beta) is not Fraction or not 0 < beta < 1:
        raise ValueError("Statistical mode requires an explicit Fraction in (0,1)")
    if not callable(submit):
        raise ValueError("Missing batch callback")
    history, enrollment = Path(history), Path(enrollment)
    if history.samefile(enrollment):
        raise ValueError("Require a separate enrollment file")
    grades, _ = _load(history, _KEYS[mode], False)
    expected, targets = _load(enrollment, _KEYS[mode], True)
    if grades != expected:
        raise ValueError("Enrollment keys or historical grades differ")

    units = {}
    for key, bit in expected.items():
        units.setdefault(key[:-1], {})[key[-1]] = bit
    if mode == "repeated":
        trials = next(iter(units.values())).keys()
        if len(trials) < 2 or any(u.keys() != trials for u in units.values()):
            raise ValueError(
                "Require the same set of at least two trials for each task"
            )
    names = {str(i): unit for i, unit in enumerate(units)}
    build = fewerevals.paired if mode == "paired" else fewerevals.repeated
    rows = {i: build(units[unit], targets[unit]) for i, unit in names.items()}
    accepted = {}

    def external(batch):
        return tuple(names[i] + (slot,) for i, slot in batch)

    def send(batch):
        keys = external(batch)
        answers = submit(keys)
        if not isinstance(answers, Mapping) or set(answers) != set(keys):
            return {}
        bits = {pair: answers[key] for pair, key in zip(batch, keys)}
        if any(type(x) is not int or x not in (0, 1) for x in bits.values()):
            return (
                bits  # fewerevals rejects the whole batch and reports an invalid grade.
            )
        accepted.update(bits)
        return bits

    # Both low-level functions require a Fraction even under the exact rule.
    # That rule always has zero statistical cutoff.
    options = dict(
        rule=rule,
        beta=beta if beta is not None else Fraction(1, 100),
        width=width,
        budget=budget,
        dependence=dependence,
    )
    report = fewerevals.audit(rows, send, **options)
    status, reason, listed = "UNRESOLVED", report.reason, None
    if report.status == "COMPLETE":
        try:
            ok = verify(report, rows, mode="RANDOMIZED", grades=accepted, **options)
        except ValueError:
            ok = False
        if ok:
            status = "EXACT" if rule == "exact" else "STATISTICAL"
            listed = tuple(names[i] for i in report.listed)
        else:
            return Decision(
                "UNRESOLVED",
                "Certificate failed",
                rule,
                beta,
                None,
                (),
                (),
                report.submitted,
                len(accepted),
                tuple(map(external, report.waves)),
                dependence,
                report.effective_beta if beta is not None else None,
            )
    witnesses = tuple(names[r.row] + (z,) for r in report.records for z in r.witness)
    paused = tuple(names[r.row] for r in report.records if r.status == "PAUSED")
    return Decision(
        status,
        reason,
        rule,
        beta,
        listed,
        witnesses,
        paused,
        report.submitted,
        len(accepted),
        tuple(map(external, report.waves)),
        dependence,
        report.effective_beta if beta is not None else None,
    )
