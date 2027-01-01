"""An order that stops early keeps its received grades and resends nothing by itself."""

import json
import os
import signal
import sys
import threading

import pytest

from fewerevals import run
from fewerevals.data import ProviderError
from fewerevals.runtime import CheckpointError


def bank(tasks=3, n=10):
    return [
        {"task": f"t{t}", "id": str(i), "old": 1}
        for t in range(tasks)
        for i in range(n)
    ]


def truth(case):
    return int((int(case["task"][1:]) * 7 + int(case["id"])) % 4 > 0)


class Service:
    """Grade each case once. Fail or stop at the given positions."""

    def __init__(self, *bad, error=ProviderError("model request failed with HTTP 429")):
        self.bad, self.error = set(bad), error
        self.sent, self.lock = [], threading.Lock()

    def __call__(self, case):
        with self.lock:
            self.sent.append((case["task"], case["id"]))
            position = len(self.sent)
        if position in self.bad:
            raise self.error
        return truth(case)


OPTIONS = dict(rule="adaptive", drop=3, seed=4, version="v1")


def same(a, b):
    skip = {"elapsed_ms", "latency_sum_ms", "new_requests", "resent_requests"}
    return {k: v for k, v in a.items() if k not in skip} == {
        k: v for k, v in b.items() if k not in skip
    }


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("rule", ["adaptive", "exact", "hochberg"])
def test_resend_only_requests_without_a_grade(tmp_path, workers, rule):
    options = dict(OPTIONS, rule=rule, workers=workers)
    if rule == "hochberg":
        options["beta"] = 0.01
    state = tmp_path / "audit.state"
    whole = run(bank(), truth, **options)
    service = Service(2, 7, 9)
    report = run(bank(), service, checkpoint=state, **options)
    assert report["decision"] == "INCONCLUSIVE" and report["regressions"] is None
    started, resent = report["new_requests"], 0
    while report["decision"] == "INCONCLUSIVE":
        assert "HTTP 429" in report["reason"]
        doc = json.loads(state.read_text())
        assert doc["pending"] and len(service.sent) == started
        before = state.read_bytes()
        with pytest.raises(CheckpointError, match="Unconfirmed submission.*--resend"):
            run(bank(), service, checkpoint=state, **options)
        assert state.read_bytes() == before and len(service.sent) == started
        resent += len(doc["pending"])
        report = run(bank(), service, checkpoint=state, resend=True, **options)
        started += report["new_requests"]
        assert report["resent_requests"] == resent
    assert same(report, whole)
    # Every accepted grade was paid once. Only the failures were repeated.
    assert len(service.sent) == whole["calls"] + 3 and resent == 3
    final = state.read_bytes()
    again = run(bank(), service, checkpoint=state, **options)
    assert again["new_requests"] == 0 and again["resent_requests"] == 3
    assert state.read_bytes() == final


def test_interrupted_request_needs_confirmation(tmp_path):
    state = tmp_path / "audit.state"
    service = Service(4, error=KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt):
        run(bank(), service, checkpoint=state, **OPTIONS)
    doc = json.loads(state.read_text())
    assert len(doc["received"]) == 3 and len(doc["pending"]) == 1
    assert not (tmp_path / "audit.state.lock").exists()
    with pytest.raises(CheckpointError, match="Requests without a grade: 1"):
        run(bank(), service, checkpoint=state, **OPTIONS)
    report = run(bank(), service, checkpoint=state, resend=True, **OPTIONS)
    assert same(report, run(bank(), truth, **OPTIONS))
    assert len(service.sent) == report["calls"] + 1


def test_crash_leaves_the_whole_order_unconfirmed(tmp_path, monkeypatch):
    from fewerevals import runtime

    state = tmp_path / "audit.state"
    real = runtime.save

    def once(path, data):
        if state.exists():
            raise OSError
        real(path, data)

    monkeypatch.setattr(runtime, "save", once)
    with pytest.raises(OSError):
        run(bank(), Service(5), checkpoint=state, **OPTIONS)
    monkeypatch.undo()
    lost = len(json.loads(state.read_text())["pending"])
    report = run(bank(), truth, checkpoint=state, resend=True, **OPTIONS)
    assert report["resent_requests"] == lost == report["waves"][0]


def test_private_errors_stay_private_and_damage_is_found(tmp_path):
    state = tmp_path / "audit.state"
    report = run(
        bank(), Service(3, error=ValueError("prompt")), checkpoint=state, **OPTIONS
    )
    assert "prompt" not in str(report) and "1 of" in report["reason"]
    assert "keeps 2 received grades" in report["reason"]
    doc = json.loads(state.read_text())
    doc["received"][0]["score"] ^= 1
    state.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Checkpoint, settings, or enrollment changed"):
        run(bank(), truth, checkpoint=state, resend=True, **OPTIONS)
    report = run(bank(), Service(3), **OPTIONS)
    assert "lost without a checkpoint" in report["reason"]


def test_received_grades_count_against_the_cap(tmp_path):
    state = tmp_path / "audit.state"
    run(bank(), Service(9), checkpoint=state, **OPTIONS)
    with pytest.raises(ValueError, match="Budget below prior purchases"):
        run(bank(), truth, checkpoint=state, resend=True, max_calls=7, **OPTIONS)


@pytest.mark.skipif(sys.platform == "win32", reason="signals cannot be sent there")
def test_termination_keeps_received_grades(tmp_path, monkeypatch, capsys):
    from fewerevals import cli

    (tmp_path / "cases.json").write_text(
        json.dumps([dict(r, input="q", expected="a") for r in bank()])
    )
    config = tmp_path / "audit.json"
    state = tmp_path / "audit.state"
    settings = dict(OPTIONS, file=str(tmp_path / "cases.json"), max_calls=30)
    settings.update(checkpoint=str(state), model=dict(provider="vllm", model="m"))
    config.write_text(json.dumps(settings))
    sent = []

    def answer(case):
        sent.append(case["id"])
        if len(sent) == 5:
            os.kill(os.getpid(), signal.SIGTERM)
        return truth(case)

    monkeypatch.setattr(cli, "model_callback", lambda *a, **k: answer)
    before = signal.getsignal(signal.SIGTERM)
    command = ["run", "--config", str(config), "--live"]
    assert cli.main(command) == 2
    assert "interrupted" in capsys.readouterr().err
    assert signal.getsignal(signal.SIGTERM) is before
    assert len(json.loads(state.read_text())["received"]) == 4
    assert cli.main(command) == 2
    assert "--resend" in capsys.readouterr().err
    assert cli.main([*command, "--resend"]) == 1
    report = json.loads(capsys.readouterr().out)
    assert report["resent_requests"] == 1 and len(sent) == report["calls"] + 1


def test_unfinished_setting_belongs_to_the_audit(tmp_path, monkeypatch):
    from fewerevals import cli

    cases = tmp_path / "cases.json"
    cases.write_text(json.dumps([dict(r, input="q", expected="a") for r in bank()]))
    used = []

    def callback(*args, unfinished, **options):
        used.append(unfinished)
        return truth

    monkeypatch.setattr(cli, "model_callback", callback)
    settings = dict(OPTIONS, file=str(cases), max_calls=30)
    settings["model"] = dict(provider="vllm", model="m")
    plain = cli.execute(settings, live=True)
    same_audit = cli.execute(dict(settings, unfinished="stop"), live=True)
    other = cli.execute(dict(settings, unfinished="fail"), live=True)
    assert used == ["stop", "stop", "fail"]
    assert plain["enrollment"] == same_audit["enrollment"] != other["enrollment"]
    settings["model"]["retries"] = 5
    assert cli.execute(settings, live=True)["enrollment"] == plain["enrollment"]
    settings["model"]["max_tokens"] = 5
    assert cli.execute(settings, live=True)["enrollment"] != plain["enrollment"]


@pytest.mark.parametrize("workers", [1, 4])
def test_progress_of_each_order(tmp_path, workers):
    seen = []
    options = dict(OPTIONS, workers=workers, progress=lambda *a: seen.append(a))
    report = run(bank(), truth, **options)
    expected = [
        (order, done, size)
        for order, size in enumerate(report["waves"], 1)
        for done in range(size + 1)
    ]
    assert seen == expected
    # A continued order starts from the grades it already has.
    seen.clear()
    state = tmp_path / "audit.state"
    first = report["waves"][0]
    run(bank(), Service(first), checkpoint=state, **options)
    kept = len(json.loads(state.read_text())["received"])
    # Parallel grades may still arrive after the failure.
    assert seen[-1][1] <= kept < first and (workers > 1 or seen[-1][1] == kept)
    seen.clear()
    run(bank(), truth, checkpoint=state, resend=True, **options)
    assert seen[0] == (1, kept, first) and seen[-1] == expected[-1]
    # Archived grades need no progress.
    seen.clear()
    run([dict(r, candidate=1) for r in bank()], drop=3, progress=seen.append)
    assert not seen


def test_progress_lines_are_limited(monkeypatch, capsys):
    from fewerevals import cli

    clock = iter([0, 1, 2.9, 3, 4, 7])
    monkeypatch.setattr(cli.time, "monotonic", lambda: next(clock))
    show = cli._progress()
    for done in range(6):
        show(1, done, 5)
    out = capsys.readouterr()
    assert out.out == ""
    assert [line.split()[2] for line in out.err.splitlines()] == ["0", "3", "5"]
