"""Inspect AI EvalLog conversion. File operations always target local paths."""

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from ._platform import bind, field, grades, name, read, records, summary, write


def _usage(sample):
    metrics = {}
    if field(sample, "total_time") is not None:
        metrics["latency_ms"] = field(sample, "total_time") * 1000
    models = field(sample, "model_usage") or {}
    for key in ("input_tokens", "output_tokens", "total_cost"):
        values = [field(model, key) for model in models.values()]
        if not values or None in values:
            continue
        total = sum(values)
        if key == "input_tokens":
            for model in models.values():
                total += field(model, "input_tokens_cache_read") or 0
                total += field(model, "input_tokens_cache_write") or 0
        metrics["cost" if key == "total_cost" else key] = total
    return metrics


def _items(samples, task):
    for sample in samples:
        if (
            field(sample, "error")
            or field(sample, "invalidation")
            or field(sample, "limit")
        ):
            raise ValueError("errored, invalidated or limited Inspect sample")
        if field(sample, "epoch", 1) != 1:
            raise ValueError("expected one Inspect epoch, preserve repeats separately")
        scores = field(sample, "scores")
        if not isinstance(scores, dict):
            raise ValueError("missing Inspect scores")
        values = {}
        for key, score in scores.items():
            value = field(score, "value", score)
            values[key] = (
                {"C": 1, "I": 0}.get(value, value) if isinstance(value, str) else value
            )
        prompt = field(sample, "input")
        if isinstance(prompt, list):
            prompt = [
                message.model_dump(mode="json")
                if hasattr(message, "model_dump")
                else message
                for message in prompt
            ]
        if field(sample, "choices") is not None and prompt is not None:
            prompt = {"input": prompt, "choices": field(sample, "choices")}
        yield (
            field(field(sample, "metadata"), "task", task),
            field(sample, "id"),
            prompt,
            field(sample, "target"),
            values,
            _usage(sample),
        )


def from_log(log, *, score_key=None, task=None):
    """Convert one completed Inspect EvalLog or a JSON representation."""
    if (
        field(log, "status") != "success"
        or field(log, "error")
        or field(log, "invalidated")
    ):
        raise ValueError("expected a successful, valid Inspect log")
    samples = field(log, "samples")
    if not isinstance(samples, list):
        raise ValueError("expected an Inspect log with samples")
    for key in ("total_samples", "completed_samples", "logged_samples"):
        count = field(field(log, "results"), key)
        if count is not None and count != len(samples):
            raise ValueError(f"incomplete Inspect samples ({key})")
    group = field(field(log, "eval"), "task", "default")
    return records(_items(samples, group), task=task, score_key=score_key)


def candidate(evaluate_one, *, score_key=None, task=None):
    """Adapt a one-example SDK evaluation callback to fewerevals.run."""
    return bind(evaluate_one, from_log, score_key, task)


def load(path, *, score_key=None, task=None):
    """JSON uses only the standard library. Binary .eval logs use Inspect."""
    source = Path(path).resolve(strict=True)
    if source.suffix.lower() == ".eval":
        try:
            from inspect_ai.log import read_eval_log
        except ImportError as exc:
            raise ImportError("install the inspect extra to load .eval files") from exc
        log = read_eval_log(source, resolve_attachments=True)
    else:
        log = read(source)
    return from_log(log, score_key=score_key, task=task)


def export(log, path):
    """Copy a whole EvalLog to a fresh JSON file. It may contain private traces."""
    if hasattr(log, "model_dump"):
        log = log.model_dump(mode="json", exclude_none=True)
    if Path(path).suffix.lower() != ".json":
        raise ValueError("export writes Inspect JSON, use a .json filename")
    if not isinstance(log, dict) or "eval" not in log or "samples" not in log:
        raise ValueError("expected a full Inspect EvalLog")
    write(log, path)


def publish(report, *, project: str, run_name: str):
    """Create one local Inspect JSON log recording the aggregate audit outcome."""
    data = summary(report, run_name)
    if run_name in (".", "..") or "/" in run_name or "\\" in run_name:
        raise ValueError("run_name must be a single filename component")
    directory = (
        project if isinstance(project, Path) else Path(name(project, "directory"))
    )
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{run_name}.json"
    created = datetime.now(timezone.utc).isoformat()
    scores = grades(data)
    metrics = [
        {
            "name": key,
            "scorer": key,
            "scored_samples": 1,
            "metrics": {"mean": {"name": "mean", "value": value}},
        }
        for key, value in scores.items()
    ]
    log = {
        "version": 2,
        "status": "success",
        "eval": {
            "created": created,
            "task": "fewerevals",
            "task_id": uuid4().hex,
            "run_id": uuid4().hex,
            "task_display_name": run_name,
            "dataset": {"name": "audit summary", "samples": 1},
            "model": "fewerevals/report",
            "config": {},
            "metadata": data,
        },
        "plan": {},
        "results": {"total_samples": 1, "completed_samples": 1, "scores": metrics},
        "stats": {},
        "samples": [
            {
                "id": "summary",
                "epoch": 1,
                "input": "fewerevals",
                "target": "PASS",
                "metadata": data,
                "scores": {k: {"value": v} for k, v in scores.items()},
            }
        ],
    }
    write(log, path)
    return {"path": str(path)}
