import json
from itertools import product, combinations
from fractions import Fraction
from pathlib import Path
import xml.etree.ElementTree as ET
import pytest
from fewerevals import run, load, pair
from fewerevals.cli import main, execute
from fewerevals.web import junit, export_html
from fewerevals import firstlook, planner, calendar
from fewerevals.evaluate import score, benchmark, trace_profile, variants


def row(old, new, task="task"):
    return [
        dict(
            task=task,
            id=str(i),
            old=int(a),
            candidate=int(b),
            input="secret",
            expected="answer",
        )
        for i, (a, b) in enumerate(zip(old, new))
    ]


@pytest.mark.parametrize("mode", ["repeated", "paired"])
def test_decisions(mode):
    for n in range(1, 5):
        cases = []
        for old in product((0, 1), repeat=n):
            for new in product((0, 1), repeat=n):
                cases += row(old, new, str(len(cases)))
        for d in range(1, n + 1):
            all_regs = set()
            perfect = set()
            for i in range(0, len(cases), n):
                task = cases[i]["task"]
                block = cases[i : i + n]
                loss = sum(
                    z["old"] - z["candidate"]
                    for z in block
                    if mode == "repeated" or z["old"]
                )
                if loss >= d:
                    all_regs.add(task)
                if all(z["old"] for z in block) and not all(
                    z["candidate"] for z in block
                ):
                    perfect.add(task)
            for rule in [
                "guard",
                "adaptive",
                "exact",
                "minimax",
                "static",
                "full",
                "dual",
                "one-look",
                "fixed",
                "hochberg",
                "closed",
            ]:
                risk = rule in ("one-look", "fixed", "hochberg", "closed")
                r = run(
                    cases,
                    rule=rule,
                    drop=d,
                    orders=2,
                    seed=7,
                    first_rate=0.5,
                    mode=mode,
                    beta=0.01 if risk else None,
                )
                assert r["complete"]
                got = set(r["regressions"])
                if rule == "guard":
                    assert got == all_regs | perfect
                elif rule == "dual":
                    assert set(r["threshold_regressions"]) == all_regs
                    assert set(r["consistency_losses"]) == perfect
                    assert got == all_regs | perfect
                else:
                    assert got <= all_regs if risk else got == all_regs
                if rule in (
                    "adaptive",
                    "static",
                    "full",
                    "dual",
                    "one-look",
                    "minimax",
                ):
                    assert r["rounds"] <= 2


def test_extra_target():
    cases = row("11", "10", "lost_once") + row("110", "000", "big")
    a = run(cases, rule="dual", drop=2)
    assert a["consistency_losses"] == ["lost_once"]
    assert a["threshold_regressions"] == ["big"]
    assert ET.fromstring(junit(a)).attrib["failures"] == "3"
    assert run(row("11", "10"), rule="dual", drop=3)["decision"] == "FAIL"
    assert benchmark(cases, drop=2, rules=("dual",))[-1]["added"] == []


@pytest.mark.parametrize(
    "rate", [Fraction(0), Fraction(1, 3), Fraction(1, 2), Fraction(4, 5), Fraction(1)]
)
def test_calendar_oracle(rate):
    for n in range(1, 7):
        for h in range(1, n + 1):
            for K in range(1, min(n, 3) + 1):

                def loss(cal):
                    def cost(t):
                        return (
                            rate * cal[0]
                            + next(v for v in cal if v >= t)
                            - cal[0]
                            - rate * t
                        )

                    return max(cost(t) for t in range(min(h, n - h + 1), n + 1))

                gold = min(
                    loss(c + (n,))
                    for k in range(K)
                    for c in combinations(range(1, n), k)
                )
                got = calendar.capped(n, h, K, rate)
                assert got[-1] == n and len(got) <= K and loss(got) == gold
                old = n
                assert (
                    firstlook.after(n, old, h, K, 1, Fraction(1, 100), 0, 0, 0, rate)[1]
                    == firstlook.first(n, old, h, K, 1, Fraction(1, 100), rate)[0]
                )
                for policy in ("adaptive", "dual", "static"):
                    assert (
                        planner.expected_bill(n, h, old, K, "beta", policy, rate)
                        <= n * rate
                    )


def test_live_resume(tmp_path):
    cases = row("111111", "111111")
    path = tmp_path / "audit.state"
    calls = []

    def grade(x):
        assert not {"candidate", "old", "score"} & set(x)
        calls.append(x["id"])
        return dict(score=1, input_tokens=100, output_tokens=200)

    opts = dict(
        candidate=grade, version="fixed-v1", rule="exact", width=1, checkpoint=path
    )
    a = run(cases, **opts, max_calls=2)
    assert (
        a["decision"] == "INCONCLUSIVE" and a["calls"] == 2 and a["regressions"] is None
    )
    b = run(cases, **opts, input_price=1, output_price=2)
    assert (
        b["decision"] == "PASS"
        and b["new_requests"] == 4
        and b["cost"] == pytest.approx(0.003)
    )
    assert (
        run(cases, **opts)["new_requests"] == 0 and len(set(calls)) == len(calls) == 6
    )
    assert "secret" not in path.read_text()
    with pytest.raises(ValueError):
        run(cases, **opts, drop=2)
    doc = json.loads(path.read_text())
    doc["events"][0][0]["score"] = 0
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError):
        run(cases, **opts)


def test_partial_evidence():
    a = run(row("1", "0", "A") + row("11", "11", "B"), rule="exact", max_calls=2)
    assert a["verified_so_far"] == ["A"] and a["regressions"] is None
    assert a["decision"] == "INCONCLUSIVE"
    b = run(row("11", "10"), rule="dual", seed=0, drop=2, orders=2, max_calls=1)
    assert b["tasks"]["task"]["status"] == "UNRESOLVED"


def test_provider_failure(tmp_path):
    p = tmp_path / "requests.state"
    cases = row("11", "11")

    def error(_):
        raise RuntimeError("sensitive prompt")

    with pytest.raises(ValueError):
        run(cases, error, checkpoint=p)
    a = run(cases, error, version="v1", checkpoint=p)
    assert a["decision"] == "INCONCLUSIVE" and "sensitive" not in str(a)
    with pytest.raises(RuntimeError, match="Unconfirmed"):
        run(cases, error, version="v1", checkpoint=p)


def test_formats(tmp_path):
    for bad in [
        '[{"id":"a","task":"b","old":1,"old":0}]',
        '[{"id":"a","task":"b","old":NaN}]',
    ]:
        p = tmp_path / "test.json"
        p.write_text(bad)
        with pytest.raises(ValueError):
            load(p)
    p = tmp_path / "test.csv"
    p.write_text("task,id,score\nx,1,1\nx,1,0\n")
    with pytest.raises(ValueError):
        load(p)
    a = dict(task="x", id="1", score=1, input={"value": True})
    b = dict(a, score=0)
    assert pair([a], [b])[0]["candidate"] == 0
    with pytest.raises(ValueError):
        pair([a], [dict(b, input={"value": 1})])
    with pytest.raises(ValueError):
        pair([a], [dict(b, id="2")])
    assert score('{"x":1,"x":2}', {"x": 2}, "json") == 0
    assert score('{"x":true}', {"x": 1}, "json") == 0
    assert score('{"b":2,"a":1}', {"a": 1, "b": 2}, "json") == 1


@pytest.mark.parametrize(
    "opts",
    [
        {"workers": None},
        {"orders": None},
        {"max_calls": False},
        {"first_rate": 1.1},
        {"drop": 0},
        {"rule": "fixed"},
        {"rule": "sprt", "beta": 0.01, "sequential": {"beta": 1}},
    ],
)
def test_bad_options(opts):
    with pytest.raises(ValueError):
        run(row("1", "0"), **opts)


def test_mutations():
    report = variants(
        row("11", "11"),
        lambda r: int(r["input"] == "secret"),
        {"caps": str.upper},
        max_calls=4,
    )
    assert report["calls"] == 4 and report["losses"] == {"caps": 2}
    assert (
        trace_profile([{"tool": "get"}, {"tool": "get", "error": True}])[
            "consecutive_repeats"
        ]
        == 1
    )


def test_cli(tmp_path):
    p = tmp_path / "checks"
    assert main(["init", str(p)]) == 0
    assert main(["init", str(p)]) == 2
    path = str(p / "cases.csv")
    cfg = str(p / "fewerevals.json")
    assert (
        main(
            [
                "run",
                "--config",
                cfg,
                "--junit",
                str(tmp_path / "out.xml"),
                "-o",
                str(tmp_path / "out.json"),
            ]
        )
        == 0
    )
    assert main(["run", path, "--drop", "1"]) == 1
    assert main(["run", path, "--drop", "1", "--max-calls", "0"]) == 2
    original = Path(path).read_bytes()
    for args in [
        ["run", path, "--output", path],
        ["run", path, "--orders", "1", "--rule", "exact"],
        ["demo", "--junit", path],
        ["run", "--config", cfg, "--checkpoint", cfg],
        ["run", path, "--html", path],
        ["run", "--config", str(p / "provider.json")],
    ]:
        assert main(args) == 2
    assert original == Path(path).read_bytes()
    for extra in [
        dict(model={"provider": "ollama"}, checkpoint="x"),
        dict(promptfoo="x", judge={}),
    ]:
        with pytest.raises(ValueError):
            execute(dict(file=path, max_calls=1, **extra), live=True)
    tag = "</script><script>alert(1)</script>"
    assert tag not in export_html(run(row("1", "0", tag)))


def test_guard_cost_and_replay():
    from fewerevals.evaluate import sensitivity

    cases = row("11", "00")
    one = run(cases, rule="guard", drop=2, orders=2, seed=7)
    both = run(cases, rule="dual", drop=2, orders=2, seed=7)
    assert one["regressions"] == both["regressions"] == ["task"]
    assert one["calls"] == 1 and both["calls"] == 2
    for rule in ("dual", "guard", "adaptive", "fixed"):
        opts = {"beta": 0.01} if rule == "fixed" else {}
        res = sensitivity(cases, drop=2, rule=rule, **opts)
        assert res["missed_orders"] == 0 and res["repeats"] == 20
    with pytest.raises(ValueError):
        sensitivity(cases, repeats=-1)


def test_end_to_end_provider(tmp_path, monkeypatch):
    from fewerevals.connectors import models

    requests = []

    def stub(url, route, headers, body, timeout):
        assert route == "/chat/completions"
        requests.append(body["model"])
        return dict(
            choices=[dict(message=dict(content="1"), finish_reason="stop")],
            usage=dict(prompt_tokens=5, completion_tokens=1),
        )

    monkeypatch.setattr(models, "_post", stub)
    p = tmp_path / "audit"
    assert (
        main(
            [
                "init",
                str(p),
                "--provider",
                "vllm",
                "--model",
                "local",
                "--base-url",
                "http://127.0.0.1:8080/v1",
            ]
        )
        == 0
    )
    config = json.loads((p / "provider.json").read_text())
    config.update(
        file=p / "cases.csv",
        checkpoint=p / "live.state",
        judge=dict(provider="vllm", model="judge"),
    )
    with pytest.raises(ValueError):
        execute(config)
    with pytest.raises(ValueError):
        execute(dict(config, judge=dict(provider="unknown", model="judge")), live=True)
    assert not requests
    a = execute(config, live=True)
    assert a["decision"] == "PASS" and a["calls"] <= 10
    assert a["input_tokens"] == 10 * a["calls"] and a["output_tokens"] == 2 * a["calls"]
    assert requests == ["local", "judge"] * a["calls"]
    assert execute(config, live=True)["new_requests"] == 0
    assert len(requests) == 2 * a["calls"]


def test_rival_exit_codes(tmp_path, monkeypatch):
    from fewerevals.connectors import agentassay

    p = tmp_path / "audit"
    assert main(["init", str(p)]) == 0
    for decision, code in [("FAIL", 1), ("INCONCLUSIVE", 2), ("PASS", 0)]:
        monkeypatch.setattr(
            agentassay, "evaluate", lambda data: dict(decision=decision)
        )
        assert main(["rival", "agentassay", str(p / "cases.csv")]) == code
    with pytest.raises(ValueError):
        execute(dict(file=p / "cases.csv", rule="exact", orders=1))


def test_csv_dispatch(tmp_path):
    import csv
    from fewerevals import dispatch

    body = tmp_path / "old.csv"
    body.write_text("row,item,old\nmath,1,1\nmath,2,1\n")
    folder = tmp_path / "ledger"
    dispatch.main(["init", "paired", str(body), str(folder), "--percent", "50"])
    request = folder / "request-0001.csv"
    answer = tmp_path / "response.csv"
    with request.open() as src, answer.open("w") as dst:
        r = csv.reader(src)
        w = csv.writer(dst)
        w.writerow(next(r))
        for fields in r:
            w.writerow(fields[:-1] + ["0"])
    dispatch.main(["advance", str(folder), str(answer)])
    dispatch.main(["verify", str(folder)])
    assert (folder / "report.json").is_file()
    request.write_text("changed")
    with pytest.raises(SystemExit):
        dispatch.main(["verify", str(folder)])


def test_repeated_gate_distinction(tmp_path):
    a = row("110", "011")
    assert run(a, mode="repeated", drop=1)["decision"] == "PASS"
    assert run(a, mode="paired", drop=1)["decision"] == "FAIL"
    assert run(a, mode="paired", drop=1, rule="full")["calls"] == 2
