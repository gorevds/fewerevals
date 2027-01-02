"""Bad input, damaged checkpoints and sparse provider counters."""

import json
from fractions import Fraction
from http.client import HTTPConnection
from http.server import HTTPServer
from threading import Thread

import pytest

from fewerevals import compare, load, run, runtime
from fewerevals.cli import main
from fewerevals.connectors import models
from fewerevals.evaluate import analyze, benchmark, score, sensitivity
from fewerevals.runtime import CheckpointError
from fewerevals.web import Handler

HEADER = "task,id,input,expected,old,candidate,cost\n"


def bank(n=4, **extra):
    return [
        dict(task="a", id=str(i), input="x", expected="y", old=1, candidate=1, **extra)
        for i in range(n)
    ]


def write(path, costs):
    path.write_text(
        HEADER + "".join(f"a,{i},x,y,1,1,{c}\n" for i, c in enumerate(costs))
    )
    return path


def stopped(capsys, *args):
    assert main(list(map(str, args))) == 2
    return capsys.readouterr().err


def test_null_cache_counters_are_absent():
    usage = {
        "input_tokens": 3,
        "cache_creation_input_tokens": None,
        "cache_read_input_tokens": 2,
        "output_tokens": 1,
    }
    reply = {"content": [{"type": "text", "text": "ok"}], "usage": usage}
    assert models._parse("anthropic", reply)["input_tokens"] == 5
    usage["cache_read_input_tokens"] = -1
    with pytest.raises(ValueError):
        models._parse("anthropic", reply)


def test_deeply_nested_output_is_a_wrong_answer():
    deep = "[" * 200000 + "]" * 200000
    assert score(deep, "[1]", "json") == 0
    with pytest.raises(ValueError, match="expected JSON"):
        score("[]", deep, "json")
    report = run(
        bank(),
        lambda case: score(deep, "[1]", "json"),
        rule="exact",
        drop=1,
    )
    assert report["decision"] == "FAIL"


def test_json_grader_distinguishes_invalid_reference_from_bad_output():
    nested = []
    nested.append(nested)
    assert score(nested, "[]", "json") == 0
    with pytest.raises(ValueError, match="expected JSON"):
        score("bad", nested, "json")


def test_blank_measurement_is_unknown(tmp_path):
    rows = load(write(tmp_path / "cases.csv", ["0.5", "", "0.5", "0.5"]))
    assert ["cost" in r for r in rows] == [True, False, True, True]
    report = run(rows, rule="full")
    assert report["decision"] == "PASS" and report["cost"] is None


@pytest.mark.parametrize("field", ["cost", "input_tokens", "latency_ms"])
def test_invalid_archived_measurement_is_an_input_error(tmp_path, field):
    # Archived grades have no provider to reconcile, so no checkpoint may appear.
    state = tmp_path / "audit.state"
    with pytest.raises(ValueError, match="nonnegative"):
        run(bank(**{field: -1}), checkpoint=state)
    assert not list(tmp_path.iterdir())


def test_checkpoint_errors_reach_the_operator(tmp_path, capsys):
    cases = write(tmp_path / "cases.csv", [1, 1, 1, 1])
    state = tmp_path / "audit.state"
    args = ("run", cases, "--checkpoint", state)

    lock = tmp_path / "audit.state.lock"
    lock.mkdir()
    assert "Checkpoint is locked" in stopped(capsys, *args)
    lock.rmdir()

    for damaged in ("{}", "[]", '{"digest": "x"}'):
        state.write_text(damaged)
        assert "Not a FewerEvals checkpoint" in stopped(capsys, *args)

    def broken(case):
        raise OSError

    state.unlink()
    live = dict(rule="exact", checkpoint=state, version="v1")
    assert run(bank(), broken, **live)["decision"] == "INCONCLUSIVE"
    with pytest.raises(CheckpointError, match="Unconfirmed submission"):
        run(bank(), broken, **live)


@pytest.mark.parametrize("failure", ["lock", "storage"])
def test_checkpoint_errors_reach_the_dashboard(tmp_path, monkeypatch, failure):
    state = tmp_path / "audit.state"
    if failure == "lock":
        (tmp_path / "audit.state.lock").mkdir()
        expected = "Checkpoint is locked"
    else:

        def broken(path, data):
            raise OSError("private message")

        monkeypatch.setattr(runtime, "save", broken)
        expected = "Checkpoint storage failed"
    config = dict(file=write(tmp_path / "cases.csv", [1, 1]), checkpoint=state)
    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        server.token, server.live, server.config = "/token", False, config
        server.local = f"127.0.0.1:{server.server_port}"
        Thread(target=server.handle_request, daemon=True).start()
        client = HTTPConnection(server.local, timeout=10)
        headers = {
            "Origin": "http://" + server.local,
            "Content-Type": "application/json",
        }
        client.request("POST", "/token/run", '{"configured": true}', headers)
        reply = client.getresponse()
        assert reply.status == 400
        message = json.loads(reply.read())["error"]
        assert expected in message and "private message" not in message
        client.close()


@pytest.mark.parametrize(
    "rule,beta", [("adaptive", None), ("exact", None), ("fixed", 0.05)]
)
def test_checkpoint_write_failure_is_not_a_provider_failure(
    tmp_path, monkeypatch, rule, beta
):
    def full(path, data):
        raise OSError("disk full")

    monkeypatch.setattr("fewerevals.runtime.save", full)
    called = []
    with pytest.raises(OSError, match="disk full"):
        run(
            bank(),
            called.append,
            rule=rule,
            beta=beta,
            checkpoint=tmp_path / "audit.state",
            version="v1",
        )
    assert not called


def test_checkpoint_write_error_after_callback_preserves_pending(
    tmp_path, monkeypatch, capsys
):
    state = tmp_path / "audit.state"
    called = []
    real_save = runtime.save

    def broken(path, data):
        if not json.loads(data)["pending"]:
            raise OSError("private message")
        real_save(path, data)

    monkeypatch.setattr(runtime, "save", broken)
    options = dict(rule="exact", checkpoint=state, width=1, version="v1")

    def grade(case):
        called.append(case["id"])
        return 1

    with pytest.raises(OSError, match="private message"):
        run(bank(), grade, **options)
    assert json.loads(state.read_text())["pending"]
    with pytest.raises(CheckpointError, match="Unconfirmed submission"):
        run(bank(), grade, **options)
    assert len(called) == 1
    cases = write(tmp_path / "cases.csv", [1, 1])
    message = stopped(capsys, "run", cases, "--checkpoint", tmp_path / "archive.state")
    assert "Checkpoint storage failed" in message and "Reconcile" in message
    assert "private message" not in message


@pytest.mark.parametrize("link", ["symlink", "hardlink"])
def test_checkpoint_alias_cannot_split_ledger_or_bypass_pending(tmp_path, link):
    state = tmp_path / "real.state"
    alias = tmp_path / "latest.state"
    calls = []

    def grade(case):
        calls.append(case["id"])
        if len(calls) > 1:
            raise OSError("provider unavailable")
        return 1

    opts = dict(rule="exact", seed=1, width=1, version="v1")
    first = run(bank(), grade, checkpoint=state, max_calls=1, **opts)
    assert first["calls"] == 1
    initial = state.read_bytes()
    if link == "symlink":
        alias.symlink_to(state)
    else:
        alias.hardlink_to(state)
        with pytest.raises(CheckpointError, match="regular checkpoint"):
            run(bank(), grade, checkpoint=state, **opts)
    with pytest.raises(CheckpointError, match="regular checkpoint"):
        run(bank(), grade, checkpoint=alias, **opts)
    assert len(calls) == 1 and initial == alias.read_bytes() == state.read_bytes()
    alias.unlink()
    failed = run(bank(), grade, checkpoint=state, **opts)
    assert failed["decision"] == "INCONCLUSIVE"
    assert "provider unavailable" not in failed["reason"]
    with pytest.raises(CheckpointError, match="Unconfirmed submission"):
        run(bank(), grade, checkpoint=state, **opts)
    assert len(set(calls)) == len(calls) == 2


def test_reject_unsafe_checkpoint_before_requests(tmp_path):
    alias = tmp_path / "latest.state"
    alias.symlink_to(tmp_path / "missing.state")
    called = []
    for state in ("", " ", alias, tmp_path):
        with pytest.raises((ValueError, CheckpointError), match="checkpoint"):
            run(bank(), called.append, checkpoint=state, version="v1")
    assert not called and alias.is_symlink() and not alias.exists()


def test_callback_cannot_redirect_a_relative_checkpoint(tmp_path, monkeypatch):
    child = tmp_path / "sub"
    child.mkdir()
    monkeypatch.chdir(tmp_path)
    calls = []

    def grade(case):
        calls.append(case["id"])
        monkeypatch.chdir(child)
        return 1

    options = dict(rule="exact", version="v1", width=1)
    run(bank(), grade, checkpoint="audit.state", **options)
    assert not list(child.iterdir()) and not (tmp_path / "audit.state.lock").exists()
    resumed = run(bank(), grade, checkpoint=tmp_path / "audit.state", **options)
    assert resumed["new_requests"] == 0 and len(calls) == 4


def test_configuration_errors_name_the_setting(tmp_path, capsys):
    write(tmp_path / "cases.csv", [1, 1])
    config = tmp_path / "fewerevals.json"
    for extra, message in [
        ({"max_call": 3}, "settings: max_call"),
        ({"grader": "exact"}, "settings: grader"),
        ({"new": 3}, "Configure new as a path"),
        ({"checkpoint": ""}, "Configure checkpoint as a path"),
    ]:
        config.write_text(json.dumps({"file": "cases.csv", **extra}))
        assert message in stopped(capsys, "run", "--config", config)
    config.write_text(json.dumps({"file": "cases.csv", "new": None}))
    assert main(["run", "--config", str(config)]) == 0


@pytest.mark.parametrize("which", ["model", "judge"])
def test_nested_provider_configuration_names_unknown_keys(
    tmp_path, capsys, monkeypatch, which
):
    write(tmp_path / "cases.csv", [1, 1])
    config = tmp_path / "fewerevals.json"
    provider = dict(provider="ollama", model="local")
    cfg = dict(file="cases.csv", model=provider, max_calls=2)
    cfg[which] = dict(provider, max_token="private value")
    config.write_text(json.dumps(cfg))
    monkeypatch.setattr(models, "_post", lambda *a: pytest.fail("unexpected request"))
    message = stopped(capsys, "run", "--config", config, "--live")
    assert (
        which in message and "max_token" in message and "private value" not in message
    )
    with pytest.raises(ValueError, match="Missing settings: model"):
        models.validate(provider="ollama")


def test_compare_accepts_the_same_levels_as_run(tmp_path, capsys):
    cases = write(tmp_path / "cases.csv", [1, 1])
    reports = []
    for level in ("1/20", "0.05"):
        assert main(["compare", str(cases), "--beta", level]) == 2
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0] == reports[1] and reports[0]["alpha"] == 0.05
    for level in ("1/0", "x", "", "1", "0", "1e400"):
        assert "0 < beta < 1" in stopped(capsys, "compare", cases, "--beta", level)


@pytest.mark.parametrize("gain", [True, False])
def test_compare_fractional_gate_handles_both_sides_of_a_tie(tmp_path, capsys, gain):
    cases = tmp_path / "cases.csv"
    cases.write_text(
        "task,id,old,candidate\n"
        + "".join(f"a,{i},{int(not gain)},{int(gain)}\n" for i in range(5))
    )
    for offset in (-1, 0, 1):
        level = Fraction(10**18 + offset, 16 * 10**18)
        assert float(level) == 1 / 16
        expected, code = (
            ("INCONCLUSIVE", 2)
            if offset < 0
            else (("PASS", 0) if gain else ("FAIL", 1))
        )
        assert main(["compare", str(cases), "--beta", str(level)]) == code
        result = json.loads(capsys.readouterr().out)
        assert result["decision"] == expected
        assert result["alpha_exact"] == str(level)
        assert result["alpha"] == 1 / 16


def test_compare_exact_level_and_float_semantics():
    args = ({"a": [0] * 5}, {"a": [1] * 5})
    level = Fraction(10**18 - 1, 16 * 10**18)
    result = compare(*args, alpha=level)
    assert result["decision"] == "INCONCLUSIVE"
    assert compare(*args, alpha=float(level))["decision"] == "PASS"
    assert json.loads(json.dumps(result, allow_nan=False))["alpha_exact"] == str(level)
    with pytest.raises(ValueError, match="strictly between"):
        compare(*args, alpha=Fraction(10**400, 1))


def test_reliagate_record_needs_a_task(tmp_path):
    path = tmp_path / "trials.jsonl"
    path.write_text(json.dumps({"success": True, "attempt": 0}))
    with pytest.raises(ValueError, match="Reliagate trial records"):
        load(path, "reliagate")


@pytest.mark.parametrize("check", [analyze, benchmark, sensitivity])
def test_missing_grades_are_reported_as_grades(check):
    with pytest.raises(ValueError, match="Task a, id 1: old is missing"):
        check([dict(task="a", id="1", score=1)])


@pytest.mark.parametrize(
    "lines, message",
    [
        (["a,1,1,1", "a,2,1"], "CSV line 3 does not have 4 columns"),
        (["a,1,1,1", 'a,"2,1,0'], "CSV line 3: unexpected end of data"),
        (["a,1,1,1", "a,2,1,yes"], "Task a, id 2: candidate must be 0 or 1"),
        (["a,1,1,1", "a,2,1,"], "Task a, id 2: candidate is missing"),
        (["a,1,1,1", "a,2,1.0,1"], "Task a, id 2: old must be 0 or 1"),
        (["a,1,1,1", "a,1,1,1"], "Duplicate (task,id) pair: a, 1"),
    ],
)
def test_csv_errors_name_the_place(tmp_path, capsys, lines, message):
    path = tmp_path / "cases.csv"
    path.write_text("\n".join(["task,id,old,candidate", *lines]) + "\n")
    assert main(["run", str(path)]) == 2
    assert message in capsys.readouterr().err


def test_csv_header_and_measurements(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text("task;id;old;candidate\na;1;1;1\n")
    with pytest.raises(ValueError, match="no column task"):
        load(path)
    path.write_text("id,score\n1,1\n")
    assert load(path, task="a")[0]["task"] == "a"
    path.write_text("task,id,old,cost\na,1,1,secret answer\n")
    with pytest.raises(ValueError) as error:
        load(path)
    assert str(error.value) == "CSV line 2: cost is not a number"


@pytest.mark.parametrize(
    "line, message",
    [
        ('{"task": "a", "id": 2, "old": 1}', "Record 2: Require printable"),
        ('{"task": "a", "id": " 2", "old": 1}', "Record 2: Require printable"),
        ('{"task": "a" "id": "2"}', "Line 3, column 14: Expecting ',' delimiter"),
        ('{"task": "a", "task": "b"}', "Line 3: Repeated JSON key"),
        ('{"task": "a", "id": "2", "old": NaN}', "Line 3: Invalid JSON number"),
    ],
)
def test_json_lines_errors_name_the_place(tmp_path, line, message):
    path = tmp_path / "cases.jsonl"
    path.write_text('{"task": "a", "id": "1", "old": 1}\n\n' + line + "\n")
    with pytest.raises(ValueError) as error:
        load(path)
    assert str(error.value).startswith(message)


def test_two_exports_explain_how_they_differ(tmp_path, capsys):
    old, new = tmp_path / "old.csv", tmp_path / "new.csv"
    old.write_text("task,id,score,expected\na,1,1,x\na,2,1,x\na,3,1,x\n")
    new.write_text("task,id,score,expected\na,1,1,x\nb,2,1,x\n")
    args = ["run", old, "--new", new]
    assert stopped(capsys, *args).strip() == (
        "FewerEvals stopped: The two result sets differ: "
        "2 only in the old results, first task a, id 2; "
        "1 only in the new results, first task b, id 2"
    )
    new.write_text("task,id,score,expected\na,1,1,x\na,2,1,secret\na,3,1,x\n")
    text = stopped(capsys, *args)
    assert "Task a, id 2: expected differs between the result sets" in text
    assert "secret" not in text


def test_score_key_errors_name_the_record(tmp_path):
    path = tmp_path / "old.csv"
    path.write_text("task,id,exact\na,1,1\na,2,0.5\n")
    with pytest.raises(ValueError, match="Record 2: exact must be 0 or 1"):
        load(path, score_key="exact")
    with pytest.raises(ValueError, match="Record 1: other is missing"):
        load(path, score_key="other")
