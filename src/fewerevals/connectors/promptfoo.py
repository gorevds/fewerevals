"""Read Promptfoo exports or evaluate one selected case with a trusted CLI."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile

from ..data import ProviderError, index, key


def _unique(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON field")
    return obj


def _number(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("nonfinite JSON value")
    return number


def _read(text):
    return json.loads(
        text, object_pairs_hook=_unique, parse_constant=_number, parse_float=_number
    )


def _records(path):
    with Path(path).open(encoding="utf-8-sig") as file:
        if Path(path).suffix.lower() in {".jsonl", ".ndjson"}:
            records = [_read(line) for line in file if line.strip()]
        else:
            records = _read(file.read())
            if isinstance(records, dict):
                records = records.get("results")
                if isinstance(records, dict):
                    records = records.get("results")
    if not isinstance(records, list) or not all(isinstance(r, dict) for r in records):
        raise ValueError("expected Promptfoo results.results, result array or JSONL")
    return records


def _mapping(obj, key):
    value = obj.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("invalid Promptfoo object")
    return value


def _score(row, score_key):
    success = row.get("success")
    grading = _mapping(row, "gradingResult")
    reason = row.get("failureReason")
    # Promptfoo can put the assertion's explanation into the top-level error.
    # A transport error or a no-assertions run supplies no grade.
    if type(success) is not bool or grading.get("pass") is not success:
        raise ValueError("missing or inconsistent Promptfoo grade")
    if (
        grading.get("reason") == "No assertions"
        or _mapping(row, "testCase").get("assert") == []
    ):
        raise ValueError("Promptfoo test has no assertions")
    if reason is not None and (type(reason) is not int or reason != int(not success)):
        raise ValueError("Promptfoo error or inconsistent failureReason")
    if row.get("error") is not None and (reason != 1 or success):
        raise ValueError("Promptfoo execution error")
    response = _mapping(row, "response")
    for obj in (row, response, _mapping(response, "metadata")):
        status = obj.get("statusCode", obj.get("status"))
        if status is not None and (type(status) is not int or not 200 <= status < 300):
            raise ValueError("Promptfoo response has a non-success status")
    if response.get("error") is not None or grading.get("error") is not None:
        raise ValueError("Promptfoo provider or grader error")
    if score_key in (None, "success"):
        return int(success)
    if score_key == "score":
        value = row.get("score")
    else:
        named = _mapping(row, "namedScores") or _mapping(grading, "namedScores")
        value = named.get(score_key)
    if type(value) not in (int, float, bool) or value not in (0, 1):
        raise ValueError("missing or nonbinary Promptfoo score")
    return int(value)


def _identity(row, task):
    case = _mapping(row, "testCase")
    meta = _mapping(case, "metadata")
    variables = _mapping(row, "vars") or _mapping(case, "vars")
    task = (
        task
        if task is not None
        else variables.get("task", meta.get("task", "promptfoo"))
    )
    item = variables.get("id", meta.get("id", row.get("testIdx")))
    if type(item) is int and item >= 0:
        item = str(item)
    # Row.id is a generated result UUID. It changes between runs.
    fields = {k: v for k, v in variables.items() if k not in {"task", "id", "expected"}}
    if set(fields) == {"input"}:
        fields = fields["input"]
    elif not fields:
        fields = _mapping(row, "prompt").get("raw")
    if fields is None:
        raise ValueError("missing Promptfoo input")
    return dict(
        task=task,
        id=item,
        input=fields,
        expected=variables.get("expected", meta.get("expected")),
    )


def _metrics(row):
    usage = _mapping(row, "tokenUsage") or _mapping(
        _mapping(row, "response"), "tokenUsage"
    )
    out = {}
    for source, name in (("prompt", "input_tokens"), ("completion", "output_tokens")):
        value = usage.get(source)
        if value is not None:
            if type(value) is not int or value < 0:
                raise ValueError("invalid Promptfoo token count")
            out[name] = value
    for source, name in (("cost", "cost"), ("latencyMs", "latency_ms")):
        value = row.get(source)
        if value is not None:
            if type(value) not in (float, int) or value < 0:
                raise ValueError("invalid Promptfoo cost or latency")
            out[name] = value
    return out


def load(path, *, score_key=None, task=None) -> list[dict]:
    """Read one graded prompt/provider column. Pair two imports with data.pair."""
    rows = []
    columns = set()
    for row in _records(path):
        provider = row.get("provider")
        if isinstance(provider, dict):
            provider = [provider.get("id"), provider.get("label")]
        for field in ("promptIdx", "testIdx"):
            if field in row and (type(row[field]) is not int or row[field] < 0):
                raise ValueError("invalid Promptfoo index")
        columns.add(
            json.dumps(
                [
                    row.get("evalId"),
                    row.get("promptIdx"),
                    row.get("promptId"),
                    provider,
                ],
                sort_keys=True,
            )
        )
        if len(columns) != 1:
            raise ValueError("import one Promptfoo run, prompt and provider at a time")
        rows.append(
            dict(**_identity(row, task), score=_score(row, score_key), **_metrics(row))
        )
    return list(index(rows).values())


def _literal(value):
    if not isinstance(value, str):
        value = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False)
    if re.search(r"\{[\{%#]|(?:file|https?|data)://", value, re.I):
        raise ValueError("use literal test values without template or URL references")
    return value


def _config(path):
    config = _read(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(config, dict) or set(config) - {
        "description",
        "providers",
        "prompts",
        "defaultTest",
    }:
        raise ValueError(
            "use a Promptfoo template without tests, scenarios or other options"
        )
    for name in ("providers", "prompts"):
        if not isinstance(config.get(name), list) or len(config[name]) != 1:
            raise ValueError("provide exactly one prompt and one provider")
    default = _mapping(config, "defaultTest")
    assertions = default.get("assert")
    if set(default) != {"assert"} or not isinstance(assertions, list) or not assertions:
        raise ValueError("provide a nonempty defaultTest.assert list")
    return config


def runner(
    config_path,
    *,
    executable="promptfoo",
    timeout=120,
    env_names=(),
    with_metrics=False,
):
    """Build a callback that evaluates a single case via Promptfoo.

    Only trust operator-supplied executable, template, case values and env names.
    Promptfoo is a separate program with its own provider and retry behavior.
    """
    template = _config(config_path)
    if type(with_metrics) is not bool:
        raise ValueError("with_metrics must be a boolean")
    if type(timeout) not in (int, float) or not 0 < timeout <= 86400:
        raise ValueError("timeout must be positive and at most one day")
    if isinstance(env_names, str):
        raise ValueError("pass a sequence of environment variable names")
    env_names = tuple(env_names)
    for name in env_names:
        if not isinstance(name, str) or not re.fullmatch(
            r"[A-Za-z_][A-Za-z0-9_]*", name
        ):
            raise ValueError("invalid environment variable name")
        if not os.environ.get(name):
            raise ValueError("selected Promptfoo environment variable missing")
    program = os.fspath(executable)
    if os.path.dirname(program):
        program = os.path.abspath(program)

    def evaluate(case):
        key(case)
        if "input" not in case:
            raise ValueError("missing case input")
        variables = {
            field: _literal(case.get(field))
            for field in ("task", "id", "input", "expected")
        }
        config = {**template, "tests": [{"vars": variables}]}
        with tempfile.TemporaryDirectory(prefix="fewerevals-") as directory:
            root = Path(directory)
            path, output = root / "case.json", root / "result.json"
            path.write_text(json.dumps(config, allow_nan=False), encoding="utf-8")
            env = {name: os.environ[name] for name in env_names}
            env.update(
                PATH=os.environ.get("PATH", os.defpath),
                HOME=directory,
                TMPDIR=directory,
                PROMPTFOO_CONFIG_DIR=directory,
                PROMPTFOO_DISABLE_TELEMETRY="1",
                PROMPTFOO_DISABLE_UPDATE="1",
                PROMPTFOO_DISABLE_TEMPLATE_ENV_VARS="1",
                PROMPTFOO_DISABLE_SHARING="1",
                PROMPTFOO_DISABLE_VAR_EXPANSION="1",
            )
            args = [
                program,
                "eval",
                "--config",
                str(path),
                "--output",
                str(output),
                "--no-write",
                "--no-cache",
                "--no-progress-bar",
                "--no-table",
            ]
            try:
                result = subprocess.run(
                    args,
                    cwd=root,
                    env=env,
                    timeout=timeout,
                    check=False,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except (OSError, subprocess.TimeoutExpired):
                raise ProviderError("Promptfoo unavailable or timed out") from None
            if result.returncode not in (0, 100):
                raise ProviderError(f"Promptfoo failed with status {result.returncode}")
            try:
                rows = load(output)
            except (OSError, ValueError):
                raise ProviderError("invalid or ungraded Promptfoo result") from None
            if (
                len(rows) != 1
                or any(rows[0][field] != value for field, value in variables.items())
                or rows[0]["score"] != int(result.returncode == 0)
            ):
                raise ProviderError(
                    "Promptfoo result does not match request or exit status"
                )
            if with_metrics:
                return {
                    name: rows[0][name]
                    for name in (
                        "score",
                        "input_tokens",
                        "output_tokens",
                        "cost",
                        "latency_ms",
                    )
                    if name in rows[0]
                }
            return rows[0]["score"]

    return evaluate
