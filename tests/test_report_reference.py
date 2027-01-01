"""Every field and status of a run report must be described in docs/reports.md."""

import re
from pathlib import Path

import pytest

import fewerevals as fe
from fewerevals import runtime

TEXT = (Path(__file__).parents[1] / "docs" / "reports.md").read_text(encoding="utf-8")
KNOWN = set(re.findall(r"`([A-Za-z_]+)`", TEXT))
CASES = [
    dict(task=t, id=str(i), old=int(i >= lost), candidate=int(i >= new))
    for t, n, lost, new in [
        ("perfect", 12, 0, 1),
        ("broken", 12, 2, 11),
        ("same", 12, 2, 2),
        ("short", 2, 0, 0),
    ]
    for i in range(n)
]


@pytest.mark.parametrize("rule", runtime.RULES)
@pytest.mark.parametrize("max_calls", [None, 5])
def test_reference_covers_every_field(rule, max_calls):
    options = dict(rule=rule, mode="repeated", seed=3, max_calls=max_calls)
    if rule not in runtime.SEQUENTIAL:
        options["drop"] = 3
    if rule not in runtime.EXACT:
        options["beta"] = "1/5"
    report = fe.run(CASES, **options)
    if max_calls:
        assert report["decision"] == "INCONCLUSIVE"
    elif rule not in runtime.SEQUENTIAL:
        assert report["decision"] == "FAIL"
    names = set(report) | {report["decision"], report["target"]}
    for task in report["tasks"].values():
        names |= set(task) | {task["status"]}
    assert {n for n in names if "-" not in n} <= KNOWN
    assert f"`{report['target']}`" in TEXT
