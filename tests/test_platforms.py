"""Offline cross-platform comparisons, error handling and publication contracts."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from fewerevals import load, pair, run
from fewerevals.connectors import braintrust, inspect_ai, langsmith


def langsmith_row(key="fr", score=1):
    return {
        "example": {
            "id": key,
            "inputs": "France",
            "outputs": "Paris",
            "metadata": {"task": "cities"},
        },
        "run": {
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "total_cost": "0.001",
            "start_time": "2026-01-01T10:00:00Z",
            "end_time": "2026-01-01T10:00:01Z",
        },
        "evaluation_results": {"results": [{"key": "exact", "score": score}]},
    }


def braintrust_event(key="fr", score=1):
    return {
        "id": "run-specific",
        "metadata": {"case_id": key, "task": "cities"},
        "input": "France",
        "expected": "Paris",
        "scores": {"exact": score},
        "metrics": {
            "prompt_tokens": 2,
            "completion_tokens": 1,
            "cost": 0.001,
            "start": 10,
            "end": 11,
        },
    }


def inspect_log(key="fr", score="C"):
    return {
        "status": "success",
        "eval": {"task": "cities"},
        "results": {"total_samples": 1, "completed_samples": 1},
        "samples": [
            {
                "id": key,
                "input": "France",
                "target": "Paris",
                "epoch": 1,
                "scores": {"exact": {"value": score}},
                "total_time": 1,
                "model_usage": {
                    "mock": {
                        "input_tokens": 1,
                        "input_tokens_cache_read": 1,
                        "output_tokens": 1,
                        "total_cost": 0.001,
                    }
                },
            }
        ],
    }


@pytest.mark.parametrize(
    "module,format,source",
    [
        (langsmith, "langsmith", [langsmith_row()]),
        (braintrust, "braintrust", [braintrust_event()]),
        (inspect_ai, "inspect", inspect_log()),
    ],
)
def test_export_and_pair(module, format, source, tmp_path):
    path = tmp_path / "source.json"
    module.export(source, path)
    old = load(path, format=format)
    assert old == [
        {
            "task": "cities",
            "id": "fr",
            "input": "France",
            "expected": "Paris",
            "score": 1,
            "latency_ms": 1000,
            "input_tokens": 2,
            "output_tokens": 1,
            "cost": 0.001,
        }
    ]
    cases = pair(old, inspect_ai.from_log(inspect_log(score="I")))
    report = run(cases, rule="full", mode="paired", drop=1)
    assert report["decision"] == "FAIL" and report["regressions"] == ["cities"]
    assert report["cost"] == 0.001 and report["input_tokens"] == 2
    with pytest.raises(FileExistsError):
        module.export(source, path)


def test_braintrust_roots_and_reference_ids(tmp_path):
    root = braintrust_event()
    root.update(span_id="abc", root_span_id="abc", origin={"id": "stable"})
    del root["metadata"]["case_id"]
    path = tmp_path / "events.ndjson"
    child = {"span_id": "child", "root_span_id": "abc"}
    path.write_text(json.dumps(child) + "\n" + json.dumps(root))
    (result,) = braintrust.load(path)
    assert result["id"] == "stable"
    with pytest.raises(ValueError, match="failed"):
        braintrust.from_results([{**root, "error": "failed"}])


@pytest.mark.parametrize("score", [None, 0.23, -1, "0", "P", float("nan"), {"ok": 1}])
def test_invalid_scores(score):
    with pytest.raises(ValueError):
        braintrust.from_results([braintrust_event(score=score)])
    with pytest.raises(ValueError):
        langsmith.from_results([langsmith_row(score=score)])
    with pytest.raises(ValueError):
        inspect_ai.from_log(inspect_log(score=score))


def test_ambiguous_or_malformed_grades(tmp_path):
    a = braintrust_event()
    b = braintrust_event(key="be")
    b["scores"] = {"other": True}
    with pytest.raises(ValueError, match="missing score"):
        braintrust.from_results([a, b])
    b["scores"]["exact"] = False
    with pytest.raises(ValueError, match="multiple"):
        braintrust.from_results([a, b])
    left = braintrust.from_results([a, b], score_key="exact")
    right = langsmith.from_results([langsmith_row("be"), langsmith_row("fr", 0)])
    assert [r["candidate"] for r in pair(left, right)] == [0, 1]
    with pytest.raises(ValueError, match="duplicate"):
        braintrust.from_results([a, a])
    duplicate = langsmith_row()
    duplicate["evaluation_results"]["results"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        langsmith.from_results([duplicate])
    path = tmp_path / "bad.json"
    path.write_text('{"scores":{"exact":1,"exact":0}}')
    with pytest.raises(ValueError, match="duplicate"):
        braintrust.load(path)


def test_incomplete_or_repeated_inspect():
    log = inspect_log()
    with pytest.raises(ValueError):
        inspect_ai.from_log({**log, "status": "cancelled"})
    with pytest.raises(ValueError):
        inspect_ai.from_log({**log, "samples": []})
    sample = log["samples"][0]
    for key in ["error", "invalidation", "limit", "epoch"]:
        with pytest.raises(ValueError):
            inspect_ai.from_log({**log, "samples": [{**sample, key: 2}]})
    before = inspect_ai.from_log(log)
    sample["choices"] = ["Paris", "Rome"]
    with pytest.raises(ValueError, match="input"):
        pair(before, inspect_ai.from_log(log))


def test_hosted_reads_with_fake_clients(monkeypatch):
    client = Mock()
    client.read_project.return_value = SimpleNamespace(
        reference_dataset_id="bank", id="exp"
    )
    session = SimpleNamespace(id="r", end_time="2026-01-01T12:00:00Z", error=None)
    example = SimpleNamespace(**langsmith_row()["example"], runs=[session])

    async def query(**kwargs):
        assert kwargs["experiment_ids"] == ["exp"]
        yield example

    client.datasets.experiment_runs.query.side_effect = query
    client.list_feedback.return_value = [
        SimpleNamespace(run_id="r", key="exact", score=True)
    ]
    left = langsmith.fetch("previous", score_key="exact", client=client)
    client.list_feedback.assert_called_once_with(run_ids=["r"], feedback_key=["exact"])
    session.error = "error"
    with pytest.raises(ValueError):
        langsmith.fetch("previous", score_key="exact", client=client)
    factory = Mock()
    factory.return_value.fetch.return_value = [braintrust_event(score=False)]
    monkeypatch.setattr(braintrust, "_experiment", factory)
    right = braintrust.fetch("p", "candidate")
    factory.assert_called_once_with("p", "candidate", readonly=True)
    assert pair(left, right)[0]["candidate"] == 0


@pytest.mark.parametrize(
    "decision,regressions,grade",
    [
        ("PASS", [], 1),
        ("FAIL", ["private-task"], 0),
        ("INCONCLUSIVE", None, None),
        ("INCONCLUSIVE", [], None),
    ],
)
def test_minimal_aggregate_publication(tmp_path, decision, regressions, grade):
    report = dict(
        decision=decision,
        regressions=regressions,
        rule="adaptive",
        calls=21,
        rounds=2,
        tasks={"private-task": "secret text"},
    )
    client = Mock()
    client.read_project.return_value.id = "id"
    langsmith.publish(report, project="test", run_name="run", client=client)
    feedback = client.create_feedback.call_args.kwargs
    assert feedback["project_id"] == "id" and feedback["score"] == grade
    experiment = Mock()
    experiment.name = "run"
    braintrust.publish(report, project="test", run_name="run", experiment=experiment)
    experiment.flush.assert_called_once_with()
    event = experiment.log.call_args.kwargs
    assert event["scores"].get("fewerevals_pass") == grade
    path = inspect_ai.publish(report, project=str(tmp_path), run_name="run")["path"]
    with open(path) as source:
        log = json.load(source)
    assert feedback["value"] == event["output"] == log["eval"]["metadata"]
    assert "private-task" not in repr([feedback, event, log])
    assert "secret text" not in repr([feedback, event, log])
    with pytest.raises(ValueError):
        inspect_ai.publish(report, project=str(tmp_path), run_name="../escape")
    with pytest.raises(ValueError):
        langsmith.publish(
            dict(report, decision="INVALID"), project="test", run_name="x"
        )


@pytest.mark.parametrize(
    "module,result",
    [
        (langsmith, [langsmith_row(score=False)]),
        (braintrust, [braintrust_event(score=0.0)]),
        (inspect_ai, inspect_log(score="I")),
    ],
)
def test_sdk_callback(module, result):
    previous = [
        {"task": "cities", "id": "fr", "input": "France", "expected": "Paris", "old": 1}
    ]
    single = Mock(return_value=result)
    grade = module.candidate(single, score_key="exact")
    report = run(previous, grade, mode="paired", drop=1)
    assert report["decision"] == "FAIL" and report["regressions"] == ["cities"]
    assert report["input_tokens"] == 2 and report["new_requests"] == 1
    assert "old" not in single.call_args.args[0]
    with pytest.raises(ValueError, match="id changed"):
        grade(dict(previous[0], id="wrong"))
    report = run([dict(previous[0], input="changed")], grade, mode="paired")
    assert report["decision"] == "INCONCLUSIVE" and report["regressions"] is None


def test_jsonl_roundtrip(tmp_path):
    path = tmp_path / "example.jsonl"
    rows = [braintrust_event(), braintrust_event(key="be")]
    braintrust.export(rows, path, score_key="exact")
    assert braintrust.load(path, score_key="exact") == braintrust.from_results(rows)


def test_reject_arbitrary_published_text(tmp_path):
    report = {
        "decision": "PASS",
        "complete": True,
        "regressions": [],
        "rule": "private text",
        "calls": 0,
        "rounds": 0,
    }
    client = Mock()
    with pytest.raises(ValueError):
        langsmith.publish(report, project="test", run_name="run", client=client)
    client.read_project.assert_not_called()
    report.update(rule="exact", decision="INCONCLUSIVE", regressions=None)
    with pytest.raises(ValueError):
        inspect_ai.publish(report, project=tmp_path, run_name="run")
