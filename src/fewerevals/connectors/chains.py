"""Grade a configured synchronous chain, query engine or Python callable."""

from collections.abc import Mapping
from inspect import isasyncgenfunction, isawaitable, iscoroutine, iscoroutinefunction

from ..evaluate import score
from ._platform import measurements


def _sync(fn):
    if not callable(fn) or iscoroutinefunction(fn) or isasyncgenfunction(fn):
        raise TypeError("expected a synchronous callable")
    return fn


def _completed(value):
    if isawaitable(value):
        if iscoroutine(value):
            value.close()
        raise TypeError("an asynchronous result requires a synchronous wrapper")
    if value is None:
        raise ValueError("the candidate returned no answer")
    return value


def _answer(result, grader):
    """Read final answer fields only. Never grade an object's diagnostic repr."""
    if hasattr(result, "content"):
        if getattr(result, "tool_calls", None) or getattr(
            result, "invalid_tool_calls", None
        ):
            raise ValueError("expected a final message after tool calls")
        metadata = getattr(result, "response_metadata", None) or {}
        extras = getattr(result, "additional_kwargs", None) or {}
        reason = metadata.get("finish_reason") or metadata.get("stop_reason")
        if extras.get("refusal") or str(reason).lower() in (
            "length",
            "max_tokens",
            "content_filter",
            "tool_calls",
            "tool_use",
            "safety",
        ):
            raise ValueError("the message is incomplete or refused")
        result = _completed(result.content)
        if isinstance(result, list):
            parts = []
            for block in result:
                if isinstance(block, str):
                    parts.append(block)
                elif (
                    isinstance(block, Mapping)
                    and block.get("type") == "text"
                    and isinstance(block.get("text"), str)
                ):
                    parts.append(block["text"])
                else:
                    raise ValueError("use extract for mixed message content")
            if not parts:
                raise ValueError("empty message content")
            result = "".join(parts)
    elif hasattr(result, "response"):
        result = _completed(result.response)
    if grader == "json":
        if hasattr(result, "model_dump"):
            result = result.model_dump(mode="json")
        if isinstance(result, (dict, list)):
            return result
    if isinstance(result, (str, bool, int, float)):
        return result
    raise TypeError("use output_key or extract to select a final answer")


def candidate(target, *, grader="exact", output_key=None, extract=None):
    """Build a callback for run(cases, candidate=...). Only case['input'] is sent.

    Prefer target.invoke, then target.query, then target itself. To override this
    choice pass a bound method. Use output_key for a mapping or extract(result)
    for a custom result type. The adapter never creates or configures a client.
    """
    if grader not in ("exact", "contains", "json"):
        raise ValueError("use exact, contains or json")
    if output_key is not None:
        if not isinstance(output_key, str) or not output_key or extract is not None:
            raise ValueError("specify one nonempty output_key or an extract callback")
    if extract is not None:
        _sync(extract)
    fn = getattr(target, "invoke", None)
    if not callable(fn):
        fn = getattr(target, "query", None)
    fn = _sync(fn if callable(fn) else target)

    def grade(case):
        if case.get("input") is None or case.get("expected") is None:
            raise ValueError("each case requires input and expected")
        expected = case["expected"]
        # Validate the reference before invoking an application that may incur costs.
        if grader != "exact":
            score(expected, expected, grader)
        raw = _completed(fn(case["input"]))
        selected = raw
        if output_key is not None:
            if not isinstance(raw, Mapping) or output_key not in raw:
                raise ValueError("missing output_key in candidate result")
            selected = _completed(raw[output_key])
        elif extract is not None:
            selected = _completed(extract(raw))
        answer = _answer(selected, grader)
        usage = getattr(selected, "usage_metadata", None) or getattr(
            raw, "usage_metadata", None
        )
        tokens = {k: v for k, v in measurements(usage).items() if k.endswith("_tokens")}
        return {"score": score(answer, expected, grader), **tokens}

    return grade
