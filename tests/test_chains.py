"""Integration with existing synchronous applications. No provider credentials needed."""

from importlib.util import find_spec
import os
from pathlib import Path
import subprocess
import sys
import textwrap
from types import SimpleNamespace

import pytest

from fewerevals import run
from fewerevals.connectors.chains import candidate

CASE = {"task": "cities", "id": "fr", "input": "France", "expected": "Paris", "old": 1}


def test_only_input_sent_and_audit_controls_calls():
    seen = []

    def answer(value):
        seen.append(value)
        return "Rome"

    grade = candidate(answer)
    assert seen == []
    cases = [CASE, dict(CASE, id="it", input="Italy", expected="Rome", old=0)]
    report = run(cases, candidate=grade, mode="paired", drop=1)
    assert seen == ["France"]
    assert report["regressions"] == ["cities"] and report["new_requests"] == 1
    assert report["input_tokens"] is None
    blocked = run(cases, candidate=grade, mode="paired", max_calls=0)
    assert blocked["decision"] == "INCONCLUSIVE" and seen == ["France"]


def test_chain_query_and_message_extractors():
    class Both:
        def invoke(self, prompt):
            assert prompt == {"question": "France"}
            return {
                "answer": SimpleNamespace(
                    content=["Pa", {"type": "text", "text": "ris"}],
                    usage_metadata={
                        "input_tokens": 2,
                        "output_tokens": 1,
                        "total_tokens": 3,
                    },
                )
            }

        def query(self, query):
            return SimpleNamespace(
                response="Capital is PARIS." if query == "France" else "Rome"
            )

        def __call__(self, value):
            raise AssertionError("invoke has precedence")

    chain = Both()
    grade = candidate(chain, output_key="answer")
    assert grade(dict(CASE, input={"question": "France"})) == {
        "score": 1,
        "input_tokens": 2,
        "output_tokens": 1,
    }
    assert candidate(chain.query, grader="contains")(CASE) == {"score": 1}
    assert (
        candidate(SimpleNamespace(query=chain.query), grader="contains")(CASE)["score"]
        == 1
    )


def test_json_and_custom_extraction():
    case = dict(CASE, expected={"population_rank": 1, "capital": True})

    def output(value):
        return {"capital": True, "population_rank": 1}

    assert candidate(output, grader="json")(case)["score"] == 1
    assert (
        candidate(output, grader="json")(
            dict(case, expected={"population_rank": 1, "capital": 1})
        )["score"]
        == 0
    )
    assert candidate(lambda value: "{", grader="json")(case)["score"] == 0
    grade = candidate(
        lambda value: {"values": ["Paris"]}, extract=lambda obj: obj["values"][0]
    )
    assert grade(CASE) == {"score": 1}


@pytest.mark.parametrize(
    "response",
    [
        None,
        SimpleNamespace(response=None),
        {"source": "Paris"},
        object(),
        SimpleNamespace(content="Paris", tool_calls=[{"name": "lookup"}]),
        SimpleNamespace(content=[{"type": "reasoning", "text": "Paris"}]),
        SimpleNamespace(content="Paris", usage_metadata={"input_tokens": -1}),
        SimpleNamespace(content="Paris", response_metadata={"finish_reason": "length"}),
        SimpleNamespace(content="Paris", additional_kwargs={"refusal": "declined"}),
    ],
)
def test_unresolved_outputs_do_not_pass(response):
    report = run(
        [CASE], candidate(lambda value: response, grader="contains"), mode="paired"
    )
    assert report["decision"] == "INCONCLUSIVE" and report["regressions"] is None


def test_invalid_configuration_precedes_calls():
    def forbidden(value):
        pytest.fail("invalid inputs should not invoke the target")

    with pytest.raises(ValueError):
        candidate(forbidden, grader="maybe")
    with pytest.raises(ValueError):
        candidate(forbidden, extract=str, output_key="a")
    with pytest.raises(TypeError):
        candidate(object())
    with pytest.raises(ValueError):
        candidate(forbidden, grader="contains")(dict(CASE, expected=" "))
    with pytest.raises(ValueError):
        candidate(forbidden, grader="json")(dict(CASE, expected='{"x":0,"x":1}'))
    with pytest.raises(ValueError):
        candidate(forbidden)({"input": "France"})


def test_async_requires_explicit_wrapper():
    async def predict(text):
        return text

    with pytest.raises(TypeError):
        candidate(predict)
    with pytest.raises(TypeError):
        candidate(lambda text: predict(text))(CASE)


def _offline(module, body, tmp_path):
    if find_spec(module) is None:
        pytest.skip(f"optional {module} SDK")
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "LANGSMITH_TRACING": "false",
        "OTEL_SDK_DISABLED": "true",
    }
    script = """
import sys
blocked = []
def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        blocked.append(event)
        raise RuntimeError("offline test")
sys.addaudithook(offline)
from fewerevals.connectors.chains import candidate
from fewerevals import run
cases = [{"task": "cities", "id": "fr", "input": "France", "expected": "Paris", "old": 1}]
"""
    script += textwrap.dedent(body) + "\nassert not blocked, blocked\n"
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        check=True,
        timeout=120,
        env=env,
    )


def test_langchain_sdk(tmp_path):
    _offline(
        "langchain_core",
        """
        from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
        from langchain_core.messages import AIMessage
        from langchain_core.runnables import RunnableLambda
        message = AIMessage(content="Paris",
            usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3})
        chain = RunnableLambda(lambda text: text) | FakeMessagesListChatModel(responses=[message])
        report = run(cases, candidate(chain), mode="paired")
        assert report["decision"] == "PASS"
        assert report["input_tokens"] == 1 and report["output_tokens"] == 2
    """,
        tmp_path,
    )


def test_llamaindex_sdk(tmp_path):
    _offline(
        "llama_index",
        """
        from llama_index.core.query_engine import CustomQueryEngine
        from llama_index.core.llms.mock import MockLLM
        model = MockLLM()
        class LocalEngine(CustomQueryEngine):
            def custom_query(self, query_str):
                assert query_str == "France"
                return model.complete(query_str).text
        report = run(cases, candidate(LocalEngine()), mode="paired")
        assert report["decision"] == "FAIL" and report["regressions"] == ["cities"]
    """,
        tmp_path,
    )
