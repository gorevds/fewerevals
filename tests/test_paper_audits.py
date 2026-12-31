"""Published examples, certificate corruption and front-end integration."""

import csv
from dataclasses import replace
from fractions import Fraction as Q
import json

import pytest

from fewerevals import DEPENDENCE, Row, dispatch, entry, replay, run
from fewerevals.certificate import verify
from fewerevals.cli import main
from fewerevals.core import DISCRETE
from fewerevals.evaluate import benchmark, sensitivity


def spec(n, h):
    return Row(tuple(map(str, range(n))), h)


def sample(n=18):
    return [
        dict(task=key, id=str(j), old=1, candidate=int(key != "C"))
        for key in "ABC"
        for j in range(n)
    ]


@pytest.mark.parametrize(
    "dependence,level,depth",
    [
        ("independent", Q(1, 100), 11),
        ("marginal", Q(1, 175), 12),
        ("marginal-grid", Q(5, 534), 11),
    ],
)
def test_paper_three_rows(dependence, level, depth):
    r = run(
        sample(), rule="hochberg", drop=5, seed=7, beta=".01", dependence=dependence
    )
    assert r["regressions"] == ["C"]
    assert [v["observed"] for v in r["tasks"].values()] == [depth, depth, 5]
    assert r["effective_allowance"] == str(level)
    assert r["allowance"] == "1/100"


def test_paper_heterogeneous_tie_can_resume():
    # Section 4.2. The larger score alone fails at equality. Adding the
    # smaller one reopens the other task, so a descending scan would fail.
    rows = {"first": spec(5, 2), "second": spec(9, 1)}

    def submit(keys):
        return {(k, i): int(int(i) < (3 if k == "first" else 8)) for k, i in keys}

    opts = dict(rule="pooled", beta=Q(1, 10), width=1)
    result = replay(rows, submit, **opts)
    assert result.listed == ("first", "second")
    assert tuple(r.p for r in result.records) == (Q(5, 44), Q(1, 9))
    assert result.waves[-1][0][0] == "first"
    assert verify(result, rows, **opts)


@pytest.mark.parametrize("rule", DISCRETE)
@pytest.mark.parametrize("dependence", DEPENDENCE)
def test_discrete_certificates(rule, dependence):
    rows = {"no": spec(1, 2), "a": spec(18, 5), "b": spec(18, 5), "c": spec(18, 5)}
    opts = dict(rule=rule, beta=Q(1, 100), dependence=dependence)

    def submit(keys):
        return {key: int(key[0] != "c") for key in keys}

    full = replay(rows, submit, **opts)
    assert full.listed == ("c",)
    assert full.cutoff is None and full.records[0].cutoff is None
    assert full.records[1].status == "PAUSED"
    assert full.records[1].p <= full.records[1].cutoff
    assert full.records[-1].cutoff is None
    assert verify(full, rows, **opts)
    for width in (1, 3, 7):
        r = replay(rows, submit, width=width, **opts)
        assert r.records == full.records
        assert verify(r, rows, width=width, **opts)
    for broken in (
        replace(full, effective_beta=Q(1, 2)),
        replace(full, dependence="unknown"),
        replace(full, cutoff=Q(0)),
        replace(
            full,
            records=full.records[:1]
            + (replace(full.records[1], cutoff=Q(1, 2)),)
            + full.records[2:],
        ),
        replace(full, waves=full.waves[::-1]),
    ):
        with pytest.raises(ValueError):
            verify(broken, rows, **opts)
    paused = replay(rows, submit, budget=3, **opts)
    assert paused.status == "DEFER" and paused.submitted == 3
    with pytest.raises(RuntimeError):
        _ = paused.listed


@pytest.mark.parametrize("rule", DISCRETE)
def test_prior_validation_and_resume(rule, tmp_path):
    calls = []

    def grade(row):
        calls.append((row["task"], row["id"]))
        return int(row["task"] != "C")

    opts = dict(rule=rule, drop=5, beta="1/100", seed=7, dependence="marginal-grid")
    with pytest.raises(ValueError, match="common design"):
        run(sample()[1:], grade, **opts)
    with pytest.raises(ValueError, match="200"):
        run(sample(201), grade, **opts)
    assert not calls
    opts.update(checkpoint=tmp_path / "plan", version="frozen", width=4)
    first = run(sample(), grade, max_calls=4, **opts)
    assert first["decision"] == "INCONCLUSIVE" and first["regressions"] is None
    assert len(calls) == 4
    with pytest.raises(ValueError, match="Checkpoint"):
        run(sample(), grade, **{**opts, "dependence": "independent"})
    final = run(sample(), grade, **opts)
    assert final["regressions"] == ["C"]
    assert len(set(calls)) == len(calls) == final["calls"]
    assert final["new_requests"] == final["calls"] - 4


def test_cli_and_order_profile(tmp_path, capsys):
    src = tmp_path / "cases.json"
    src.write_text(json.dumps(sample()))
    assert (
        main(
            [
                "run",
                str(src),
                "--rule",
                "pooled",
                "--drop",
                "5",
                "--beta",
                "1/100",
                "--dependence",
                "marginal",
                "--seed",
                "7",
            ]
        )
        == 1
    )
    report = json.loads(capsys.readouterr().out)
    assert report["effective_allowance"] == "3/550"
    assert report["tasks"]["C"]["raw_cutoff"] is None
    assert report["tasks"]["A"]["raw_cutoff"] is not None
    rows = benchmark(sample(), paper=True, drop=5, dependence="marginal-grid")
    assert len(rows) == 12 and {r["rule"] for r in rows} >= set(DISCRETE)
    assert all(r["missed"] == [] for r in rows)
    orders = sensitivity(sample(), rule="cal-pooled", beta=0.01, drop=5, repeats=3)
    assert orders["loss_profile"] == [dict(loss=18, tasks=1, exposures=3, misses=0)]
    assert orders["missed_by_task"] == {}


def test_severity_denominators():
    # A boundary loss on two trials is missed on exactly the success-first orders.
    bank = [dict(task="A", id=str(i), old=1, candidate=i) for i in range(2)]
    result = sensitivity(bank, rule="pooled", drop=1, beta="1/2", repeats=40)
    count = result["missed_orders"]
    assert 0 < count < 40
    assert result["missed_total"] == count
    assert result["missed_by_task"] == {"A": count}
    assert result["loss_profile"] == [dict(loss=1, tasks=1, exposures=40, misses=count)]


def test_large_harmonic_level_after_grading():
    rows = [dict(task=str(i), id="x", old=1) for i in range(10000)]
    report = run(
        rows,
        lambda case: int(case["task"]) % 2,
        rule="closed",
        beta=0.01,
        dependence="marginal",
    )
    assert report["calls"] == 10000 and report["decision"] == "FAIL"
    assert len(report["regressions"]) == 5000
    assert len(report["effective_allowance"].split("/")[1]) > 4300
    assert len(report["raw_cutoff"]) > 4300
    assert len(json.dumps(report)) < 3000000


def test_grid_comparison_preserves_rule_iterators():
    rules = iter(("hochberg", "pooled"))
    results = benchmark(sample(), rules=rules, dependence="marginal-grid")
    assert [r["rule"] for r in results] == ["full", "hochberg", "pooled"]


def test_csv_plan_and_entry(tmp_path):
    old = tmp_path / "old.csv"
    old.write_text("row,item,old\nA,1,1\nA,2,1\n")
    enroll = tmp_path / "enroll.csv"
    enroll.write_text("row,item,old,threshold\nA,1,1,1\nA,2,1,1\n")
    result = entry.run(
        old,
        enroll,
        lambda keys: {k: 0 for k in keys},
        mode="paired",
        rule="cal-pooled",
        dependence="marginal",
        beta=Q(1, 100),
    )
    assert result.status == "STATISTICAL" and result.listed == (("A",),)
    assert result.effective_beta == Q(1, 100)
    folder = tmp_path / "ledger"
    dispatch.main(
        [
            "init",
            "paired",
            str(old),
            str(folder),
            "--percent",
            "50",
            "--rule",
            "pooled",
            "--dependence",
            "marginal",
        ]
    )
    answer = tmp_path / "answer.csv"
    with (folder / "request-0001.csv").open() as src, answer.open("w") as dst:
        rows = csv.reader(src)
        out = csv.writer(dst)
        out.writerow(next(rows))
        out.writerows([*row[:-1], "0"] for row in rows)
    dispatch.main(["advance", str(folder), str(answer)])
    dispatch.main(["verify", str(folder)])
    doc = json.loads((folder / "report.json").read_text())
    assert doc["effective_beta"] == "1/100" and doc["dependence"] == "marginal"
