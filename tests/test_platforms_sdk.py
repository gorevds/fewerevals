"""Optional SDK integration tests. Child processes reject outbound Python sockets."""

import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import textwrap

import pytest

OFFLINE = """
import sys
blocked = []
def offline(event, args):
    if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto"}:
        blocked.append(event)
        raise RuntimeError("offline test")
sys.addaudithook(offline)
"""


def check(sdk, program, tmp_path):
    if importlib.util.find_spec(sdk) is None:
        pytest.skip(f"optional {sdk} SDK")
    env = {
        "HOME": str(tmp_path),
        "PATH": os.environ["PATH"],
        "PYTHONPATH": str(Path(__file__).resolve().parents[1] / "src"),
        "LANGSMITH_TRACING": "false",
    }
    script = OFFLINE + textwrap.dedent(program) + "\nassert not blocked, blocked\n"
    subprocess.run(
        [sys.executable, "-B", "-c", script],
        cwd=tmp_path,
        check=True,
        timeout=150,
        env=env,
    )


def test_langsmith_offline(tmp_path):
    check(
        "langsmith",
        """
        from uuid import UUID
        from langsmith import evaluate
        from langsmith.run_trees import get_cached_client
        from langsmith.schemas import Example, LangSmithInfo
        from fewerevals.connectors import langsmith
        client = get_cached_client(auto_batch_tracing=False, info=LangSmithInfo(version="0.16.0"),
                                   api_url="http://127.0.0.1:1")
        pages = client.datasets.experiment_runs.query(
            dataset_id=str(UUID(int=2)), experiment_ids=[str(UUID(int=3))],
            selects=["ID", "ERROR", "START_TIME", "END_TIME", "PROMPT_TOKENS",
                     "COMPLETION_TOKENS", "TOTAL_COST"])
        assert hasattr(pages, "__aiter__")
        item = Example(id=UUID(int=1), inputs={"q": "France"}, outputs={"a": "Paris"})
        def correct(outputs, reference_outputs):
            return {"key": "correct", "score": int(outputs == reference_outputs)}
        result = evaluate(lambda inputs: {"a": "Paris"}, data=[item], evaluators=[correct],
                          upload_runs=False, disable_evaluator_tracing=True,
                          max_concurrency=0, client=client)
        langsmith.export(result, "ls.json", score_key="correct")
        row, = langsmith.load("ls.json", score_key="correct")
        assert row["score"] == 1 and row["id"] == str(item.id)
    """,
        tmp_path,
    )


def test_braintrust_offline(tmp_path):
    check(
        "braintrust",
        """
        from braintrust import Eval
        from fewerevals.connectors import braintrust
        def exact(output, expected):
            return int(output == expected)
        result = Eval("cities", data=[{"input": "France", "expected": "Paris",
                                       "metadata": {"case_id": "fr"}}],
                      task=lambda input: "Rome", scores=[exact], no_send_logs=True,
                      enable_cache=False)
        braintrust.export(result, "bt.json", score_key="exact")
        row, = braintrust.load("bt.json", score_key="exact")
        assert row["score"] == 0 and row["id"] == "fr"
    """,
        tmp_path,
    )


def test_inspect_offline(tmp_path):
    check(
        "inspect_ai",
        """
        from inspect_ai import Task, eval
        from inspect_ai.dataset import Sample
        from inspect_ai.log import read_eval_log
        from inspect_ai.model import ModelOutput, ModelUsage, get_model
        from inspect_ai.scorer import match
        from inspect_ai.solver import generate
        from fewerevals.connectors import inspect_ai
        task = Task(name="cities", dataset=[Sample(id=1, input="France", target="Paris")],
                    solver=generate(), scorer=match())
        answer = ModelOutput.from_content(model="mockllm", content="Rome")
        answer.usage = ModelUsage(input_tokens=2, output_tokens=1, total_tokens=3)
        model = get_model("mockllm/model", custom_outputs=[answer])
        log, = eval(task, model=model, display="none", log_dir="logs")
        row, = inspect_ai.load(log.location)
        assert row["id"] == "1" and row["task"] == "cities" and row["score"] == 0
        inspect_ai.export(log, "inspect.json")
        assert inspect_ai.load("inspect.json") == [row]
        report = {"decision": "FAIL", "regressions": ["cities"], "rule": "exact",
                  "calls": 1, "rounds": 1}
        result = inspect_ai.publish(report, project="reports", run_name="run")
        review = read_eval_log(result["path"])
        assert review.samples[0].scores["fewerevals_pass"].value == 0
        assert review.eval.metadata["decision"] == "FAIL"
    """,
        tmp_path,
    )
