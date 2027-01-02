"""Join complete experiment exports without relying on row order."""

import csv
import json
from pathlib import Path
from importlib import import_module

FORMATS = (
    "auto",
    "csv",
    "json",
    "jsonl",
    "promptfoo",
    "braintrust",
    "langsmith",
    "inspect",
    "reliagate",
)


class ProviderError(RuntimeError):
    """A failed request. Its text never includes prompts, answers or keys."""


class UnfinishedAnswer(ProviderError):
    """The model answered, but refused, was cut off or returned no text."""

    def __init__(self, message, tokens):
        super().__init__(message)
        self.tokens = tokens


def strict_json(text):
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("Repeated JSON key")
            obj[k] = v
        return obj

    def reject(s):
        raise ValueError("Invalid JSON number")

    obj = json.loads(text, object_pairs_hook=unique, parse_constant=reject)
    json.dumps(obj, allow_nan=False)
    return obj


def bit(v):
    if type(v) is not int or v not in (0, 1):
        raise ValueError("A grade must be integer 0 or 1")
    return v


def grade(row, field):
    """Read one grade. An error names the case but never shows its content."""
    return _grade(row.get(field), f"Task {row['task']}, id {row['id']}: {field}")


def _grade(value, name):
    if type(value) is int and value in (0, 1):
        return value
    problem = "is missing" if value in (None, "") else "must be 0 or 1"
    raise ValueError(f"{name} {problem}")


def key(row):
    if not isinstance(row, dict):
        raise ValueError("Expected objects with task and id")
    values = (row.get("task"), row.get("id"))
    if not all(
        isinstance(s, str) and s and s == s.strip() and s.isprintable() for s in values
    ):
        raise ValueError("Require printable, unpadded task and id strings")
    return values


def index(rows):
    out = {}
    for number, row in enumerate(rows, 1):
        try:
            k = key(row)
        except ValueError as exc:
            raise ValueError(f"Record {number}: {exc}") from None
        if k in out:
            raise ValueError(f"Duplicate (task,id) pair: {k[0]}, {k[1]}")
        out[k] = dict(row)
    if not out:
        raise ValueError("Empty evaluation")
    return out


def pair(old_records, new_records):
    old, new = index(old_records), index(new_records)
    if old.keys() != new.keys():
        sides = []
        for name, here, there in (("old", old, new), ("new", new, old)):
            only = [k for k in here if k not in there]
            if only:
                task, id = only[0]
                sides.append(
                    f"{len(only):,} only in the {name} results, "
                    f"first task {task}, id {id}"
                )
        raise ValueError("The two result sets differ: " + "; ".join(sides))
    result = []
    for k, a in old.items():
        b = new[k]
        for col in ("expected", "input"):
            if (
                col in a
                and col in b
                and json.dumps(a[col], sort_keys=True, allow_nan=False)
                != json.dumps(b[col], sort_keys=True, allow_nan=False)
            ):
                raise ValueError(
                    f"Task {k[0]}, id {k[1]}: {col} differs between the result sets"
                )
        r = {c: a[c] for c in ("task", "id", "input", "expected") if c in a}
        r.update(old=grade(a, "score"), candidate=grade(b, "score"))
        r.update(
            {
                col: b[col]
                for col in ("input_tokens", "output_tokens", "latency_ms", "cost")
                if col in b
            }
        )
        result.append(r)
    return result


def _csv(stream, score_key, required):
    reader = csv.DictReader(stream, strict=True)
    try:
        names = reader.fieldnames
        if not names or len(set(names)) != len(names):
            raise ValueError("Missing or repeated CSV headers")
        for name in required:
            if name not in names:
                raise ValueError(
                    f"The CSV header has no column {name}. Separate columns with commas"
                )
        rows = []
        for row in reader:
            line = f"CSV line {reader.reader.line_num}"
            if None in row or None in row.values():
                raise ValueError(f"{line} does not have {len(names)} columns")
            for c in ("old", "candidate", "score", score_key):
                if c in row and row[c] in ("0", "1"):
                    row[c] = int(row[c])
            for c, number in (
                ("cost", float),
                ("latency_ms", float),
                ("input_tokens", int),
                ("output_tokens", int),
            ):
                if row.get(c) == "":
                    del row[c]
                elif c in row:
                    try:
                        row[c] = number(row[c])
                    except ValueError:
                        raise ValueError(f"{line}: {c} is not a number") from None
            rows.append(row)
    except csv.Error as exc:
        raise ValueError(f"CSV line {reader.reader.line_num}: {exc}") from exc
    return rows


def _lines(stream):
    rows = []
    for number, line in enumerate(stream, 1):
        if line.strip():
            try:
                rows.append(strict_json(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Line {number}, column {exc.colno}: {exc.msg}"
                ) from None
            except ValueError as exc:
                raise ValueError(f"Line {number}: {exc}") from None
    return rows


def load(path, format="auto", *, score_key=None, task=None):
    """Load a case bank or one platform's experiment for pair()."""
    path = Path(path)
    if format == "auto":
        format = path.suffix.lower().lstrip(".")
        if format == "eval":
            format = "inspect"
    if format not in FORMATS or format == "auto":
        raise ValueError("Specify a supported format")
    if format not in ("csv", "json", "jsonl", "reliagate"):
        name = "inspect_ai" if format == "inspect" else format
        return import_module(f".connectors.{name}", __package__).load(
            path, score_key=score_key, task=task
        )
    with path.open(encoding="utf-8-sig", newline="") as f:
        if format == "csv":
            rows = _csv(f, score_key, ("id",) if task is not None else ("task", "id"))
        elif format == "json":
            rows = strict_json(f.read())
        else:
            rows = _lines(f)
    if not isinstance(rows, list) or any(not isinstance(z, dict) for z in rows):
        raise ValueError("Expected an array of cases")
    for number, row in enumerate(rows, 1):
        if format == "reliagate":
            if (
                "task_id" not in row
                or type(row.get("success")) is not bool
                or type(row.get("attempt")) is not int
                or row["attempt"] < 0
                or not isinstance(row.get("metadata", {}), dict)
            ):
                raise ValueError(
                    f"Record {number}: Require decided Reliagate trial records"
                )
            row.update(
                task=row["task_id"], id=str(row["attempt"]), score=int(row["success"])
            )
        if task is not None:
            row["task"] = task
        if score_key is not None:
            if "candidate" in row or "old" in row:
                raise ValueError("Use score_key only with single-experiment exports")
            row["score"] = _grade(row.get(score_key), f"Record {number}: {score_key}")
    return list(index(rows).values())


def demo():
    """Thirty good cases, ten borderline ones and two clear drops, no network."""
    cases = []
    for i in range(42):
        nbad = (
            [0, 1, 2, 4, 0][i % 5]
            if i < 30
            else 10 + (i % 5)
            if i < 40
            else 17 + 2 * (i - 40)
        )
        for j in range(50):
            cases.append(
                dict(
                    task=f"case-{i + 1:02d}",
                    id=str(j + 1),
                    input=f"Item {i + 1}/{j + 1}",
                    expected="ok",
                    old=1,
                    candidate=int((j * 17 + i * 3) % 50 >= nbad),
                )
            )
    return cases
