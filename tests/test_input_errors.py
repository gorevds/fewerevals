"""Bad input, damaged checkpoints and sparse provider counters."""

from http.client import HTTPConnection
from http.server import HTTPServer
import json
from threading import Thread

import pytest

from fewerevals import load, run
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
    report = run(
        bank(),
        lambda case: score(deep, "[1]", "json"),
        rule="exact",
        drop=1,
    )
    assert report["decision"] == "FAIL"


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


def test_checkpoint_errors_reach_the_dashboard(tmp_path):
    state = tmp_path / "audit.state"
    (tmp_path / "audit.state.lock").mkdir()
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
        assert "Checkpoint is locked" in json.loads(reply.read())["error"]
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


def test_configuration_errors_name_the_setting(tmp_path, capsys):
    write(tmp_path / "cases.csv", [1, 1])
    config = tmp_path / "fewerevals.json"
    for extra, message in [
        ({"max_call": 3}, "settings: max_call"),
        ({"grader": "exact"}, "settings: grader"),
        ({"new": 3}, "Configure new as a path"),
    ]:
        config.write_text(json.dumps({"file": "cases.csv", **extra}))
        assert message in stopped(capsys, "run", "--config", config)
    config.write_text(json.dumps({"file": "cases.csv", "new": None}))
    assert main(["run", "--config", str(config)]) == 0


def test_compare_accepts_the_same_levels_as_run(tmp_path, capsys):
    cases = write(tmp_path / "cases.csv", [1, 1])
    reports = []
    for level in ("1/20", "0.05"):
        assert main(["compare", str(cases), "--beta", level]) == 2
        reports.append(json.loads(capsys.readouterr().out))
    assert reports[0] == reports[1] and reports[0]["alpha"] == 0.05
    for level in ("1/0", "x"):
        assert "0 < beta < 1" in stopped(capsys, "compare", cases, "--beta", level)


def test_reliagate_record_needs_a_task(tmp_path):
    path = tmp_path / "trials.jsonl"
    path.write_text(json.dumps({"success": True, "attempt": 0}))
    with pytest.raises(ValueError, match="Reliagate trial records"):
        load(path, "reliagate")


@pytest.mark.parametrize("check", [analyze, benchmark, sensitivity])
def test_missing_grades_are_reported_as_grades(check):
    with pytest.raises(ValueError, match="grade must be integer"):
        check([dict(task="a", id="1", score=1)])
