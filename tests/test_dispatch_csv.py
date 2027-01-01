"""Blank lines carry no record. Everything else stays strict."""

import csv

import pytest

from fewerevals import dispatch


@pytest.fixture
def ledger(tmp_path):
    old = tmp_path / "old.csv"
    old.write_bytes(b"row,item,old\r\r\nmath,1,1\r\r\nmath,2,1\r\r\nmath,3,1\r\r\n")
    folder = tmp_path / "ledger"
    dispatch.main(["init", "paired", str(old), str(folder), "--percent", "50"])
    with (folder / "request-0001.csv").open(newline="") as stream:
        header, *rows = csv.reader(stream)
    lines = [",".join(header)] + [",".join([*r[:-1], "0"]) for r in rows]
    return folder, tmp_path / "answer.csv", lines


def test_blank_lines_are_skipped(ledger):
    folder, answer, lines = ledger
    answer.write_bytes("\r\r\n".join([*lines, ""]).encode())
    dispatch.main(["advance", str(folder), str(answer)])
    dispatch.main(["verify", str(folder)])
    assert (folder / "answer-0001.csv").read_bytes().count(b"\n") == len(lines)


@pytest.mark.parametrize(
    "change",
    [
        lambda x: x[:-1],
        lambda x: [*x, x[-1]],
        lambda x: [*x[:-1], x[-1][:-1]],
        lambda x: [*x, " "],
        lambda x: ["", *x],
        lambda x: [*x, ",,,"],
    ],
)
def test_incomplete_or_malformed_answers_stop(ledger, change):
    folder, answer, lines = ledger
    before = sorted(p.name for p in folder.iterdir())
    answer.write_text("\n".join(change(lines)) + "\n")
    with pytest.raises(SystemExit):
        dispatch.main(["advance", str(folder), str(answer)])
    assert sorted(p.name for p in folder.iterdir()) == before
