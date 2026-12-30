"""LangSmith ExperimentResults, experiment feedback and offline JSON."""

import asyncio
from datetime import datetime

from ._platform import (
    bind,
    field,
    grades,
    measurements,
    name,
    read,
    records,
    rows,
    summary,
    write,
)


def _time(value):
    return (
        datetime.fromisoformat(value.replace("Z", "+00:00"))
        if isinstance(value, str)
        else value
    )


def _items(results):
    for row in results:
        run = field(row, "run")
        example = field(row, "example")
        if field(run, "error") or field(row, "error"):
            raise ValueError("LangSmith run failed")
        if example is None:
            raise ValueError("missing LangSmith dataset example")
        evaluations = field(field(row, "evaluation_results"), "results")
        if not isinstance(evaluations, (list, tuple)):
            raise ValueError("missing LangSmith evaluation_results.results")
        scores = {}
        for result in evaluations:
            key = name(field(result, "key"), "feedback key")
            if key in scores or field(result, "error"):
                raise ValueError(f"duplicate or failed feedback {key!r}")
            scores[key] = field(result, "score")
        cost = field(run, "total_cost")
        usage = {
            "input_tokens": field(run, "prompt_tokens"),
            "output_tokens": field(run, "completion_tokens"),
            "cost": None if cost is None else float(cost),
            "latency_ms": field(run, "latency_ms"),
        }
        start, end = field(run, "start_time"), field(run, "end_time")
        if start is not None and end is not None:
            usage["latency_ms"] = (_time(end) - _time(start)).total_seconds() * 1000
        yield (
            field(field(example, "metadata"), "task", "default"),
            field(example, "id"),
            field(example, "inputs"),
            field(example, "outputs"),
            scores,
            usage,
        )


def from_results(results, *, score_key=None, task=None):
    """Convert the iterable returned by langsmith.evaluate without running it again."""
    return records(_items(results), task=task, score_key=score_key)


def candidate(evaluate_one, *, score_key=None, task=None):
    """Adapt a one-example SDK evaluation callback to fewerevals.run."""
    return bind(evaluate_one, from_results, score_key, task)


def load(path, *, score_key=None, task=None):
    return from_results(rows(read(path), "results"), score_key=score_key, task=task)


def export(results, path, *, score_key=None, task=None):
    """Save selected grades and their reference data without model traces."""
    data = from_results(results, score_key=score_key, task=task)
    write(
        [
            {
                "example": {
                    "id": r["id"],
                    "inputs": r["input"],
                    "outputs": r["expected"],
                    "metadata": {"task": r["task"]},
                },
                "run": {
                    {
                        "input_tokens": "prompt_tokens",
                        "output_tokens": "completion_tokens",
                        "cost": "total_cost",
                    }.get(k, k): v
                    for k, v in measurements(r).items()
                },
                "evaluation_results": {
                    "results": [{"key": score_key or "score", "score": r["score"]}]
                },
            }
            for r in data
        ],
        path,
    )


def _client(client):
    if client is not None:
        return client
    try:
        from langsmith import Client
    except ImportError as exc:
        raise ImportError("install the langsmith extra for hosted experiments") from exc
    return Client(auto_batch_tracing=False)


def fetch(project, *, score_key, task=None, client=None):
    """Read one hosted experiment. Use await afetch() in async applications."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(
            afetch(project, score_key=score_key, task=task, client=client)
        )
    raise RuntimeError("an event loop is active, use await afetch()")


async def afetch(project, *, score_key, task=None, client=None):
    """Use the SDK's async cursor for examples and raw feedback for each run."""
    name(score_key, "feedback key")
    name(project, "experiment name")
    client = _client(client)
    experiment = await asyncio.to_thread(client.read_project, project_name=project)
    dataset = experiment.reference_dataset_id
    if not dataset:
        raise ValueError("expected a LangSmith experiment with a reference dataset")
    examples = client.datasets.experiment_runs.query(
        dataset_id=str(dataset),
        experiment_ids=[str(experiment.id)],
        selects=[
            "ID",
            "ERROR",
            "START_TIME",
            "END_TIME",
            "PROMPT_TOKENS",
            "COMPLETION_TOKENS",
            "TOTAL_COST",
        ],
    )
    pending = {}
    async for example in examples:
        if not example.runs or len(example.runs) != 1:
            raise ValueError("expected exactly one LangSmith run per example")
        run = example.runs[0]
        if not run.id or not run.end_time or run.error or str(run.id) in pending:
            raise ValueError("unfinished, failed or duplicate LangSmith run")
        pending[str(run.id)] = {
            "example": example,
            "run": run,
            "evaluation_results": {"results": []},
        }

    def feedback(ids):
        return list(client.list_feedback(run_ids=ids, feedback_key=[score_key]))

    ids = list(pending)
    for start in range(0, len(ids), 50):
        batch = ids[start : start + 50]
        for item in await asyncio.to_thread(feedback, batch):
            run_id = str(item.run_id)
            if run_id not in batch:
                raise ValueError("feedback references an unexpected run")
            pending[run_id]["evaluation_results"]["results"].append(item)
    return from_results(pending.values(), score_key=score_key, task=task)


def publish(report, *, project: str, run_name: str, client=None):
    """Explicitly create one piece of project-level feedback on an existing project."""
    data = summary(report, run_name)
    project = name(project, "project")
    client = _client(client)
    target = client.read_project(project_name=project)
    result = client.create_feedback(
        project_id=target.id,
        key="fewerevals_pass",
        score=grades(data).get("fewerevals_pass"),
        value=data,
    )
    return {"project": project, "feedback_id": str(result.id)}
