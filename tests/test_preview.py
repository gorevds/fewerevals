"""Forecasts from old results, compared with direct calculations."""

from fractions import Fraction as Q
from itertools import product
import json
from math import comb
from pathlib import Path
import re

import pytest

from fewerevals import cli, plan, planner, preview
from fewerevals.summary import outlook


def bank(*old):
    return [
        dict(task=f"t{t}", id=str(i), old=int(i >= lost))
        for t, (n, lost) in enumerate(old)
        for i in range(n)
    ]


def beta_integral(a, b):
    """Integral of p^a (1-p)^b over [0,1]."""
    return Q(1, (a + b + 1) * comb(a + b, a))


@pytest.mark.parametrize(
    "n,f,s", [(1, 0, 0), (4, 1, 3), (5, 0, 5), (6, 6, 0), (3, 2, 7)]
)
def test_tails_integrate_the_binomial_law(n, f, s):
    chance = [
        comb(n, x) * beta_integral(f + x, s + n - x) / beta_integral(f, s)
        for x in range(n + 1)
    ]
    assert sum(chance) == 1
    for k, value in enumerate(preview.tails(n, f, s)):
        assert value == pytest.approx(float(sum(chance[k:])), rel=1e-12)


def test_false_alarms_against_all_outcomes():
    shape = [(4, 1), (3, 0), (2, 1)]
    tasks = preview._tasks(bank(*shape), "repeated")
    for drop in (1, 2, 3):
        any_task = expected = 0
        for lost in product(*(range(n + 1) for n, _ in shape)):
            p = 1
            for x, (n, f) in zip(lost, shape):
                p *= (
                    comb(n, x)
                    * beta_integral(f + x, n - f + n - x)
                    / beta_integral(f, n - f)
                )
            listed = sum(x >= f + drop for x, (_, f) in zip(lost, shape))
            any_task += p * (listed > 0)
            expected += p * listed
        assert preview.alarms(tasks, drop) == pytest.approx(
            (float(any_task), float(expected))
        )


def test_simulation_agrees_with_the_exact_forecast():
    # The adaptive planner computes the same expectation without simulation.
    n, lost, drop, repeats = 12, 2, 3, 600
    exact = float(
        planner.expected_bill(n, lost + drop, n - lost, 3, "beta", "adaptive", Q(1))
    )
    result = plan(bank((n, lost)), drop=drop, rules=("adaptive",), repeats=repeats)
    (row,) = result["forecast"]
    assert abs(row["mean_calls"] - exact) < 4 * n / 2 / repeats**0.5
    assert row["lowest_calls"] <= row["mean_calls"] <= row["highest_calls"] <= n
    assert row["mean_flat_units"] == row["mean_calls"]


def test_plan_ignores_new_grades_and_repeats_exactly():
    old = bank((20, 1), (20, 4))
    used = [dict(r, candidate=0, input="secret") for r in old]
    assert plan(old, drop=3, repeats=3) == plan(used, drop=3, repeats=3)
    assert plan(old, drop=3, repeats=3) != plan(old, drop=3, repeats=3, seed=8)


def test_smallest_quiet_drop():
    result = plan(bank((20, 1), (20, 4)), drop=2, rules=("exact",), repeats=1)
    chances = {c["drop"]: c["any_task"] for c in result["drops"]}
    quiet = result["quiet_drop"]
    assert chances[quiet] <= result["target"] < chances[quiet - 1]
    assert result["false_alarm"] == chances[2]
    assert sorted(chances.values(), reverse=True) == list(chances.values())


def test_consistency_rules_count_a_first_failure():
    rows = bank((20, 0), (20, 4))
    loose = plan(rows, drop=10, rules=("exact",), repeats=1)
    strict = plan(rows, drop=10, rules=("dual",), repeats=1)
    first, other = preview.tails(20, 0, 20)[1], preview.tails(20, 4, 16)[14]
    assert strict["false_alarm"] == pytest.approx(1 - (1 - first) * (1 - other))
    assert loose["false_alarm"] < strict["false_alarm"]
    assert strict["quiet_drop"] is None and not loose["consistency"]
    assert outlook(strict).endswith("No drop keeps this within 5%.")


def test_modes_and_rule_defaults():
    paired = plan(bank((30, 10)), mode="paired", drop=2, repeats=2)
    assert paired["eligible"] == 20 and paired["enrolled"] == 30
    assert [r["rule"] for r in paired["forecast"]] == list(preview.RULES)
    assert {r["rule"] for r in paired["forecast"] if r["may_omit"]} == {
        "one-look",
        "hochberg",
        "pooled",
    }
    long = plan(bank((300, 10)), drop=20, repeats=1)
    assert [r["rule"] for r in long["forecast"]] == list(preview.LONG_RULES)


def test_discount_is_priced():
    (row,) = plan(bank((30, 3)), drop=5, rules=("full",), repeats=1, first_rate=0.5)[
        "forecast"
    ]
    assert (row["mean_calls"], row["mean_flat_units"]) == (30, 15)
    assert row["saving"] == row["flat_saving"] == 0


@pytest.mark.parametrize(
    "bad",
    [
        dict(drop=0),
        dict(repeats=0),
        dict(repeats=1001),
        dict(seed=None),
        dict(mode="other"),
        dict(rules=("sprt",)),
        dict(rules=()),
        dict(target=0),
        dict(drop=99),
    ],
)
def test_invalid_plans(bad):
    with pytest.raises(ValueError):
        plan(bank((10, 1)), **bad)


def test_command(tmp_path, capsys):
    path = tmp_path / "old.csv"
    path.write_text(
        "task,id,old\n" + "".join(f"a,{i},{int(i > 1)}\n" for i in range(20))
    )
    args = ["plan", str(path), "--drop", "4", "--rule", "exact", "--rule", "pooled"]
    assert cli.main([*args, "--repeats", "2"]) == 0
    out, err = capsys.readouterr()
    assert [r["rule"] for r in json.loads(out)["forecast"]] == ["exact", "pooled"]
    assert "may miss a loss" in err and "chance alone" in err
    target = tmp_path / "plan.json"
    assert (
        cli.main([*args, "--repeats", "2", "--first-rate", "0.5", "-o", str(target)])
        == 0
    )
    out, err = capsys.readouterr()
    assert not out and "price saved" in err
    assert json.loads(target.read_text())["first_rate"] == 0.5


def test_long_rows_announce_the_wait(tmp_path, capsys):
    path = tmp_path / "old.csv"
    path.write_text("task,id,old\n" + "".join(f"a,{i},1\n" for i in range(101)))
    args = ["plan", str(path), "--drop", "40", "--repeats", "1", "--rule"]
    assert cli.main([*args, "hochberg"]) == 0
    assert capsys.readouterr().err.startswith("Planning tasks of more than 100")
    assert cli.main([*args, "exact"]) == 0
    assert "Planning" not in capsys.readouterr().err


def test_guide_shows_the_real_output(tmp_path, monkeypatch, capsys):
    path = Path(__file__).parents[1] / "docs" / "planning.md"
    text = path.read_text(encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    exec(re.search(r"```python\n(.*?)```", text, re.S)[1], {})
    assert cli.main(["plan", "old.csv", "--drop", "9", "--first-rate", "0.5"]) == 0
    shown = re.search(r"```\n(20 tasks.*?)```", text, re.S)[1]
    assert capsys.readouterr().err.strip() == shown.strip()
