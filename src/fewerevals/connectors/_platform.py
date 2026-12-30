"""Common checks for single-run evaluation imports and aggregate exports."""

import json
from collections.abc import Mapping
from copy import deepcopy
from math import isfinite
from pathlib import Path
from uuid import UUID

from ..runtime import RULES


def field(record, name, default=None):
    """Read an SDK object or its JSON representation without importing the SDK."""
    if isinstance(record, Mapping):
        return record.get(name, default)
    return getattr(record, name, default)


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def read(path):
    source = Path(path)
    text = source.read_text(encoding="utf-8-sig")
    if source.suffix.lower() in (".jsonl", ".ndjson"):
        return [
            json.loads(line, object_pairs_hook=_unique)
            for line in text.splitlines()
            if line.strip()
        ]
    return json.loads(text, object_pairs_hook=_unique)


def rows(data, key):
    if isinstance(data, Mapping):
        data = data.get(key, [data])
    if not isinstance(data, list):
        raise ValueError(f"expected a list of {key}")
    return data


def write(data, path):
    """Create a new JSON file, refusing to clobber any existing artifact."""

    def encode(row, indent=None):
        return json.dumps(row, ensure_ascii=False, allow_nan=False, indent=indent)

    if Path(path).suffix.lower() in (".jsonl", ".ndjson"):
        if not isinstance(data, list):
            raise ValueError("use a .json file for a complete log")
        text = "\n".join(encode(row) for row in data)
    else:
        text = encode(data, 2)
    with Path(path).open("x", encoding="utf-8") as output:
        output.write(text + "\n")


def name(value, what):
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"missing or invalid {what}")
    return value


def bit(value):
    if type(value) not in (int, float, bool) or value not in (0, 1):
        raise ValueError("expected a binary score (0 or 1)")
    return int(value)


def measurements(source):
    """Include supplied measurements only. Never infer that a missing price is zero."""
    result = {}
    for key in ("input_tokens", "output_tokens", "latency_ms", "cost"):
        value = field(source, key)
        if value is None:
            continue
        if key.endswith("_tokens"):
            if type(value) is not int or value < 0:
                raise ValueError(f"invalid {key}")
        elif type(value) not in (int, float) or not isfinite(value) or value < 0:
            raise ValueError(f"invalid {key}")
        result[key] = value
    return result


def records(items, *, task, score_key):
    """Validate identities and select a single consistent metric before pairing."""
    seen = set()
    result = []
    metric = None if score_key is None else name(score_key, "score key")
    for group, identifier, prompt, expected, scores, usage in items:
        group = name(task if task is not None else group, "task")
        if isinstance(identifier, UUID) or type(identifier) is int:
            identifier = str(identifier)
        identifier = name(identifier, "stable example ID")
        if (group, identifier) in seen:
            raise ValueError(f"duplicate example {group!r}/{identifier!r}")
        seen.add((group, identifier))
        if prompt is None:
            raise ValueError(f"missing input for example {identifier!r}")
        if not isinstance(scores, Mapping) or not scores:
            raise ValueError(f"missing scores for example {identifier!r}")
        if score_key is None:
            if len(scores) != 1:
                raise ValueError("multiple scores, specify score_key")
            if metric is None:
                metric = name(next(iter(scores)), "score key")
        if metric not in scores:
            raise ValueError(f"missing score {metric!r} for example {identifier!r}")
        result.append(
            dict(
                task=group,
                id=identifier,
                input=prompt,
                expected=expected,
                score=bit(scores[metric]),
                **measurements(usage),
            )
        )
    if not result:
        raise ValueError("empty evaluation")
    return result


def bind(evaluate_one, convert, score_key, task):
    if not callable(evaluate_one):
        raise TypeError("expected an evaluation callback")

    def grade(case):
        result = evaluate_one(deepcopy(case))
        rows = convert(result, score_key=score_key, task=task)
        if len(rows) != 1:
            raise ValueError("the callback must return exactly one graded example")
        row = rows[0]
        for key in ("task", "id", "input", "expected"):
            if row[key] != case.get(key):
                raise ValueError(f"{key} changed during evaluation")
        return {"score": row["score"], **measurements(row)}

    return grade


def summary(report, run_name):
    """Construct an allowlist of public aggregates. No sample IDs or task names."""
    if not isinstance(report, Mapping) or report.get("rule") not in RULES:
        raise ValueError("expected an audit report with a recognized rule")
    decision = report.get("decision")
    failures = report.get("regressions")
    if decision not in ("PASS", "FAIL", "INCONCLUSIVE"):
        raise ValueError("invalid audit decision")
    if decision == "INCONCLUSIVE":
        if failures is not None and failures != []:
            raise ValueError("unresolved audit cannot have a final list")
    elif not isinstance(failures, list) or bool(failures) != (decision == "FAIL"):
        raise ValueError("audit decision and regression list disagree")
    complete = report.get("complete", decision != "INCONCLUSIVE")
    if (
        type(complete) is not bool
        or (decision == "PASS" and not complete)
        or (decision == "INCONCLUSIVE" and complete)
    ):
        raise ValueError("invalid completion state")
    counts = {key: report.get(key) for key in ("calls", "rounds")}
    if any(type(n) is not int or n < 0 for n in counts.values()):
        raise ValueError("invalid counts")
    return dict(
        run=name(run_name, "run name"),
        decision=decision,
        rule=report["rule"],
        complete=complete,
        regression_count=len(failures) if complete else None,
        **counts,
    )


def grades(data):
    """An unresolved audit has no pass/fail score."""
    if data["decision"] == "INCONCLUSIVE":
        return {}
    return {"fewerevals_pass": int(data["decision"] == "PASS")}
