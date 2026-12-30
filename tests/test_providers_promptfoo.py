"""Promptfoo imports and one-test runner. No paid endpoints."""

import json
import os
from pathlib import Path
import subprocess

import pytest

from fewerevals import data
from fewerevals.connectors import promptfoo


def record(i=0, success=True):
    result = {
        "testIdx": i,
        "promptIdx": 0,
        "provider": {"id": "echo"},
        "id": "result-uuid",
        "vars": {
            "id": f"ex-{i}",
            "task": "math",
            "input": f"input {i}",
            "expected": "3",
        },
        "success": success,
        "score": float(success),
        "failureReason": int(not success),
        "gradingResult": {"pass": success, "reason": "ok" if success else "mismatch"},
        "tokenUsage": {"prompt": 4, "completion": 2},
        "latencyMs": 11,
        "cost": 0,
    }
    if not success:
        result["error"] = "mismatch"
    return result


def write(path, content):
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_promptfoo_json_jsonl_pair(tmp_path):
    old = [record(0), record(1)]
    new = [record(1, False), record(0)]
    initial = write(tmp_path / "old.json", {"results": {"version": 3, "results": old}})
    final = tmp_path / "new.jsonl"
    final.write_text("\n".join(map(json.dumps, new)) + "\n", encoding="utf-8")
    rows = data.pair(data.load(initial, "promptfoo"), promptfoo.load(final))
    assert [(row["id"], row["old"], row["candidate"]) for row in rows] == [
        ("ex-0", 1, 1),
        ("ex-1", 1, 0),
    ]
    assert rows[0]["input_tokens"] == 4 and rows[0]["output_tokens"] == 2
    assert rows[0]["cost"] == 0 and rows[0]["latency_ms"] == 11


def test_identity_and_metrics(tmp_path):
    row = record(3)
    del row["vars"]
    row["testCase"] = {"metadata": {"task": "geo"}, "vars": {"a": 1, "b": "question"}}
    row["namedScores"] = {"custom": 0.0, "fuzzy": 0.6}
    path = write(tmp_path / "cases.json", {"results": [row]})
    (item,) = promptfoo.load(path, score_key="custom")
    assert (
        item["id"] == "3"
        and item["task"] == "geo"
        and item["input"] == {"a": 1, "b": "question"}
    )
    assert item["score"] == 0
    assert promptfoo.load(path, task="fixed", score_key="score")[0]["task"] == "fixed"
    for metric in ("missing", "fuzzy"):
        with pytest.raises(ValueError):
            promptfoo.load(path, score_key=metric)


@pytest.mark.parametrize(
    "change",
    [
        {"failureReason": 2},
        {"failureReason": 1},
        {"error": "connection failed"},
        {"response": {"error": "timeout"}},
        {"response": {"status": 429}},
        {"gradingResult": {"pass": False}},
        {"gradingResult": None},
        {"gradingResult": {"pass": True, "reason": "No assertions"}},
        {"testCase": {"assert": []}},
        {"success": 1},
        {"testIdx": -1},
        {"vars": {}},
        {"tokenUsage": {"prompt": -2}},
        {"cost": float("nan")},
    ],
)
def test_refuse_errors_and_incomplete_grades(change, tmp_path):
    path = write(tmp_path / "invalid.json", [{**record(), **change}])
    with pytest.raises(ValueError):
        promptfoo.load(path)


@pytest.mark.parametrize(
    "rows",
    [
        [],
        [record(), record()],
        [record(), {**record(1), "provider": "different"}],
        [record(), {**record(1), "promptIdx": 1}],
        [record(), {**record(1), "evalId": "other"}],
    ],
)
def test_one_complete_column(rows, tmp_path):
    path = write(tmp_path / "bad.json", rows)
    with pytest.raises(ValueError):
        promptfoo.load(path)


TEMPLATE = {
    "providers": ["echo"],
    "prompts": ["{{input}}"],
    "defaultTest": {"assert": [{"type": "equals", "value": "{{expected}}"}]},
}


@pytest.mark.parametrize("success", [True, False])
def test_runner_submits_only_requested_case(success, tmp_path, monkeypatch):
    item = record(2, success)
    case = {**item["vars"], "old": 1, "candidate": 0}
    monkeypatch.setenv("CLOUD_ACCESS", "unrelated")
    monkeypatch.setenv("TEST_API_KEY", "synthetic")
    workdirs = []

    def fake(args, cwd, env, timeout, **kwargs):
        workdirs.append(cwd)
        assert "CLOUD_ACCESS" not in env and env["TEST_API_KEY"] == "synthetic"
        assert timeout == 30 and env["HOME"] == str(cwd)
        assert "--no-write" in args and "--no-cache" in args
        source = Path(args[args.index("--config") + 1])
        request = json.loads(source.read_text())
        assert request == {**TEMPLATE, "tests": [{"vars": item["vars"]}]}
        assert "synthetic" not in source.read_text()
        write(Path(args[args.index("--output") + 1]), {"results": {"results": [item]}})
        return subprocess.CompletedProcess(args, 0 if success else 100)

    monkeypatch.setattr(subprocess, "run", fake)
    template = write(tmp_path / "template.json", TEMPLATE)
    callback = promptfoo.runner(template, timeout=30, env_names=("TEST_API_KEY",))
    assert not workdirs
    assert callback(case) == int(success)
    assert len(workdirs) == 1 and not workdirs[0].exists()
    measured = promptfoo.runner(
        template, timeout=30, env_names=("TEST_API_KEY",), with_metrics=True
    )
    assert measured(case) == {
        "score": int(success),
        "input_tokens": 4,
        "output_tokens": 2,
        "cost": 0,
        "latency_ms": 11,
    }


@pytest.mark.parametrize(
    "change",
    [
        {"tests": []},
        {"scenarios": [{}]},
        {"providers": ["echo", "echo"]},
        {"prompts": []},
        {"defaultTest": {}},
        {"defaultTest": {"assert": []}},
    ],
)
def test_runner_rejects_bad_templates(change, tmp_path):
    with pytest.raises(ValueError):
        promptfoo.runner(write(tmp_path / "bad.json", {**TEMPLATE, **change}))


@pytest.mark.parametrize(
    "value", ["file:///tmp/value", "{{env.TEST_KEY}}", "{% include 'secret' %}"]
)
def test_runner_rejects_template_values(tmp_path, value):
    callback = promptfoo.runner(write(tmp_path / "config.json", TEMPLATE))
    with pytest.raises(ValueError):
        callback({**record()["vars"], "input": value})


@pytest.mark.parametrize(
    "outcome", ["wrong_case", "no_output", "status", "timeout", "wrong_grade"]
)
def test_unresolved_runner(outcome, tmp_path, monkeypatch):
    def fake(args, **kwargs):
        if outcome == "timeout":
            raise subprocess.TimeoutExpired(args, 1)
        if outcome != "no_output":
            row = record(int(outcome == "wrong_case"), outcome != "wrong_grade")
            write(Path(args[args.index("--output") + 1]), [row])
        return subprocess.CompletedProcess(args, 2 if outcome == "status" else 0)

    monkeypatch.setattr(subprocess, "run", fake)
    callback = promptfoo.runner(write(tmp_path / "config.json", TEMPLATE))
    with pytest.raises(RuntimeError):
        callback(record()["vars"])


@pytest.mark.skipif(
    not os.environ.get("FEWEREVALS_PROMPTFOO"), reason="optional Promptfoo CLI"
)
def test_real_echo(tmp_path):
    """Use an explicitly supplied executable, optionally a network-isolated wrapper."""
    callback = promptfoo.runner(
        write(tmp_path / "config.json", TEMPLATE),
        executable=os.environ["FEWEREVALS_PROMPTFOO"],
    )
    case = {"task": "math", "id": "01", "input": "one", "expected": "one"}
    assert callback(case) == 1
    assert callback({**case, "id": "02", "expected": "wrong"}) == 0
