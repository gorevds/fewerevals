"""The planner command and refusals of the CSV entry point."""

import runpy
import sys
from fractions import Fraction

import pytest

from fewerevals import entry

OLD = "row,item,old\nA,1,1\nA,2,1\n"
ENROLL = "row,item,old,threshold\nA,1,1,1\nA,2,1,1\n"


@pytest.mark.parametrize(
    "options, answer",
    [
        ("--old 50", "Buy 37 positions through cumulative depth 37"),
        ("--old 50 --failures 15 --successes 2", "Verified loss."),
        ("--old 50 --successes 36", "Loss ruled out."),
        ("--old 10", "Loss impossible with this old score. No order needed."),
    ],
)
@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
def test_planner_command(monkeypatch, capsys, options, answer):
    monkeypatch.setattr(sys, "argv", ["planner", *options.split()])
    runpy.run_module("fewerevals.planner", run_name="__main__")
    assert capsys.readouterr().out.strip() == answer


@pytest.mark.filterwarnings("ignore:.*found in sys.modules:RuntimeWarning")
@pytest.mark.parametrize(
    "options", ["--old 60", "--old 50 --remaining 0", "--old 50 --successes 51"]
)
def test_planner_command_refuses_impossible_counts(monkeypatch, capsys, options):
    monkeypatch.setattr(sys, "argv", ["planner", *options.split()])
    with pytest.raises(SystemExit) as stop:
        runpy.run_module("fewerevals.planner", run_name="__main__")
    assert stop.value.code == 2 and "error:" in capsys.readouterr().err


@pytest.fixture
def files(tmp_path):
    def write(old=OLD, enroll=ENROLL):
        a, b = tmp_path / "old.csv", tmp_path / "enroll.csv"
        a.write_text(old)
        b.write_text(enroll)
        return a, b

    return write


def test_entry_checks_the_enrollment_before_any_request(files):
    def never(keys):
        raise AssertionError("A request was sent")

    cases = [
        (dict(enroll=ENROLL.replace("A,2,1,1", "A,3,1,1")), "historical grades differ"),
        (dict(enroll=ENROLL.replace("A,2,1,1", "A,2,1,2")), "Inconsistent thresholds"),
        (dict(enroll=ENROLL.replace("A,2,1,1", "A,2,1,0")), "positive integer"),
        (dict(enroll=ENROLL.replace("A,2,1,1", "A,1,1,1")), "duplicate key"),
        (dict(old="row,item,score\nA,1,1\n"), "Expected row,item,old"),
        (dict(old="row,item,old\n"), "Empty roster"),
    ]
    for texts, message in cases:
        with pytest.raises(ValueError, match=message):
            entry.run(*files(**texts), never, mode="paired")
    a, b = files()
    for change, message in [
        (dict(mode="other"), "Unknown mode"),
        (dict(beta=Fraction(1, 100)), "takes no risk allowance"),
        (dict(rule="pooled"), "explicit Fraction"),
        (dict(rule="pooled", beta=0.01), "explicit Fraction"),
    ]:
        with pytest.raises(ValueError, match=message):
            entry.run(a, b, never, **{"mode": "paired", **change})
    with pytest.raises(ValueError, match="separate enrollment"):
        entry.run(a, a, never, mode="paired")


@pytest.mark.parametrize("answer", [{}, None, "late"])
def test_entry_never_lists_after_an_incomplete_answer(files, answer):
    result = entry.run(*files(), lambda keys: answer, mode="paired")
    assert result.status == "UNRESOLVED" and result.listed is None


def test_entry_rejects_a_batch_with_an_invalid_grade(files):
    result = entry.run(*files(), lambda keys: {k: True for k in keys}, mode="paired")
    assert result.status == "UNRESOLVED" and result.listed is None
