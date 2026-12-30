"""Braintrust Eval results and experiment events. Hosted operations are opt-in."""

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


def _items(results):
    for event in results:
        # Experiment exports include descendants without case-level scores.
        root = field(event, "root_span_id")
        if root and field(event, "span_id") and field(event, "span_id") != root:
            continue
        if field(event, "error") or field(event, "exc_info"):
            raise ValueError("Braintrust evaluation failed")
        metadata = field(event, "metadata")
        identifier = field(metadata, "case_id")
        if identifier is None:
            identifier = field(event, "dataset_record_id") or field(
                field(event, "origin"), "id"
            )
        if identifier is None:
            identifier = field(event, "id")
        metrics = field(event, "metrics") or {}
        usage = {
            "input_tokens": field(metrics, "prompt_tokens"),
            "output_tokens": field(metrics, "completion_tokens"),
            "cost": field(metrics, "cost"),
            "latency_ms": field(metrics, "latency_ms"),
        }
        if field(metrics, "end") is not None and field(metrics, "start") is not None:
            usage["latency_ms"] = 1000 * (
                field(metrics, "end") - field(metrics, "start")
            )
        yield (
            field(metadata, "task", "default"),
            identifier,
            field(event, "input"),
            field(event, "expected"),
            field(event, "scores"),
            usage,
        )


def from_results(results, *, score_key=None, task=None):
    """Accept braintrust.Eval's result, its .results, or experiment.fetch() rows."""
    return records(
        _items(field(results, "results", results)), task=task, score_key=score_key
    )


def candidate(evaluate_one, *, score_key=None, task=None):
    """Adapt a one-example SDK evaluation callback to fewerevals.run."""
    return bind(evaluate_one, from_results, score_key, task)


def load(path, *, score_key=None, task=None):
    data = read(path)
    return from_results(
        rows(
            data, "events" if isinstance(data, dict) and "events" in data else "results"
        ),
        score_key=score_key,
        task=task,
    )


def export(results, path, *, score_key=None, task=None):
    """Save selected grades and reference data without traces or candidate text."""
    data = from_results(results, score_key=score_key, task=task)
    write(
        [
            {
                "input": r["input"],
                "expected": r["expected"],
                "metadata": {"task": r["task"], "case_id": r["id"]},
                "metrics": {
                    {
                        "input_tokens": "prompt_tokens",
                        "output_tokens": "completion_tokens",
                    }.get(k, k): v
                    for k, v in measurements(r).items()
                },
                "scores": {score_key or "score": r["score"]},
            }
            for r in data
        ],
        path,
    )


def _experiment(project, run_name, *, readonly):
    try:
        import braintrust
        from braintrust.git_fields import GitMetadataSettings
    except ImportError as exc:
        raise ImportError(
            "install the braintrust extra for hosted experiments"
        ) from exc
    return braintrust.init(
        project=name(project, "project"),
        experiment=name(run_name, "experiment name"),
        open=readonly,
        set_current=False,
        is_public=False,
        git_metadata_settings=GitMetadataSettings(collect="none"),
    )


def fetch(project, run_name, *, score_key=None, task=None):
    """Explicitly open a hosted experiment in read-only mode and fetch its rows."""
    experiment = _experiment(project, run_name, readonly=True)
    return from_results(experiment.fetch(), score_key=score_key, task=task)


def publish(report, *, project: str, run_name: str, experiment=None):
    """Explicitly log and flush one aggregate to a private or user-supplied experiment."""
    data = summary(report, run_name)
    project = name(project, "project")
    if experiment is None:
        experiment = _experiment(project, run_name, readonly=False)
    event = experiment.log(
        input={"audit": "fewerevals"}, output=data, scores=grades(data)
    )
    experiment.flush()
    return {"project": project, "experiment": experiment.name, "event_id": str(event)}
