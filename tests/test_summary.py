"""Text for people goes to standard error. Standard output stays JSON."""

import json
from pathlib import Path

import pytest

from fewerevals import run
from fewerevals.cli import main
from fewerevals.summary import summarize, table

CSV = "task,id,old,candidate\n" + "".join(
    f"{t},{i},1,{int(i > bad)}\n"
    for t, bad in (("a", 3), ("b", 0))
    for i in range(1, 9)
)


@pytest.fixture
def cases(tmp_path):
    path = tmp_path / "cases.csv"
    path.write_text(CSV)
    return str(path)


def test_run_prints_json_and_a_summary(cases, capsys):
    assert main(["run", cases, "--drop", "2", "--rule", "exact"]) == 1
    out = capsys.readouterr()
    report = json.loads(out.out)
    assert out.err.startswith("FAIL. 1 task listed: a.\n")
    assert f"Used {report['calls']} of 16 eligible grades" in out.err


def test_statistical_pass_states_its_limit(cases, capsys):
    args = ["run", cases, "--drop", "8", "--rule", "pooled", "--beta", "1/100"]
    assert main(args) == 0
    err = capsys.readouterr().err
    assert err.startswith("PASS. No task listed.")
    assert "may omit a loss" in err and "1/100" in err


def test_inconclusive_gives_the_reason(cases, capsys):
    assert main(["run", cases, "--max-calls", "1"]) == 2
    assert capsys.readouterr().err.startswith("INCONCLUSIVE. Call limit reached")
    text = summarize({"reason": "callback failed", "verified_so_far": list("abcdefg")})
    assert "Verified so far: a, b, c, d, e and 2 more." in text


def test_comparison_table(cases, capsys):
    assert main(["benchmark", cases, "--drop", "2", "--paper"]) == 0
    out = capsys.readouterr()
    lines = out.err.splitlines()
    assert lines[0].split() == [
        "rule",
        "decision",
        "grades",
        "orders",
        "flat",
        "cost",
        "missed",
    ]
    assert len(lines) == 13 and lines[1].split()[:3] == ["full", "FAIL", "16"]
    assert table(json.loads(out.out)["comparison"]) == out.err.rstrip("\n")


@pytest.mark.parametrize(
    "extra,message",
    [
        (["--orders", "0"], "orders must be an integer of at least 1"),
        (["--drop", "0"], "drop must be an integer of at least 1"),
        (["--workers", "65"], "workers must be at most 64"),
        (["--max-calls", "-1"], "max_calls must be an integer of at least 0"),
        (["--rule", "exact", "--width", "0"], "width must be an integer of at least 1"),
        (["--first-rate", "nan"], "first_rate must be a finite nonnegative number"),
        (["--input-price", "1"], "Set input_price and output_price together"),
        (["--input-price", "1", "--output-price", "-1"], "output_price must be"),
    ],
)
def test_errors_name_the_setting(cases, capsys, extra, message):
    assert main(["run", cases, *extra]) == 2
    out = capsys.readouterr()
    assert message in out.err and not out.out


def test_missing_optional_package_is_named(cases, capsys, monkeypatch):
    def absent(cases):
        raise ModuleNotFoundError("No module named 'pandas'", name="pandas")

    monkeypatch.setattr("fewerevals.connectors.optstop.evaluate", absent)
    assert main(["rival", "optstop", cases]) == 2
    assert "optional package pandas" in capsys.readouterr().err


def _compare(tmp_path, capsys, losses, *options):
    path = tmp_path / "grades.csv"
    path.write_text(
        "task,id,old,candidate\n"
        + "".join(
            f"{t},{i},1,{int(i >= lost)}\n" for t, lost in losses for i in range(20)
        )
    )
    code = main(["compare", str(path), *options])
    shown = capsys.readouterr()
    return code, json.loads(shown.out), shown.err


def test_comparison_reports_both_accuracies(tmp_path, capsys):
    code, report, text = _compare(tmp_path, capsys, [("a", 15), ("b", 1)])
    assert code == 1 and report["bootstrap"] is None
    assert text == (
        "FAIL. Confirmed loss on 1 task: a. Confirmed gains: 0 of 2.\n"
        "Mean accuracy was 100.0% and is now 60.0%. "
        "The decision tests each task, not this mean.\n"
    )
    code, _, text = _compare(tmp_path, capsys, [("a", 2), ("b", 1)])
    assert code == 2
    assert text.startswith("INCONCLUSIVE. No task has a confirmed loss. Confirmed")


def test_comparison_interval_uses_the_seed(tmp_path, capsys):
    losses = [(f"t{i}", i) for i in range(8)]
    ends = set()
    for seed in "12":
        _, report, text = _compare(
            tmp_path, capsys, losses, "--bootstrap", "150", "--seed", seed
        )
        low, high = report["bootstrap"]["interval"]
        assert low < report["delta"] < high
        assert f"change: {100 * low:+.1f} to {100 * high:+.1f} points.\n" in text
        ends.add((low, high))
    assert len(ends) == 2


def test_readme_shows_the_real_table(capsys):
    readme = Path(__file__).parents[1] / "README.md"
    if not readme.exists():
        pytest.skip("README is not part of this installation")
    assert main(["demo", "--paper"]) == 0
    shown = capsys.readouterr().err
    assert "```\n" + shown + "```\n" in readme.read_text(encoding="utf-8")


def _audit(rows, **options):
    cases = [
        dict(task=t, id=str(i), old=int(i >= lost), candidate=int(i >= new))
        for t, (n, lost, new) in rows.items()
        for i in range(n)
    ]
    return summarize(run(cases, seed=1, **options))


def test_failed_audit_reports_the_chance_of_noise():
    noisy = {f"t{i}": (50, 3, 6) for i in range(10)}
    text = _audit(noisy, drop=3)
    assert text.startswith("FAIL. 10 tasks listed")
    assert "At drop 3 chance alone would list a task in " in text
    # A clear loss, a pass and an item comparison need no such remark.
    assert "chance" not in _audit({"a": (50, 0, 30)}, drop=25)
    assert "chance" not in _audit({"a": (50, 3, 4)}, drop=3)
    assert "chance" not in _audit({"a": (50, 3, 6)}, drop=1, mode="paired")
