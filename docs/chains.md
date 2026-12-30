# Connect a running application

Use `chains.candidate` to grade an existing synchronous application as FewerEvals requests cases. The adapter requires no framework installation of its own.

```python
from fewerevals import run
from fewerevals.connectors import chains

cases = [
    {"task": "cities", "id": "fr", "input": "France", "expected": "Paris", "old": 1},
    {"task": "cities", "id": "it", "input": "Italy", "expected": "Rome", "old": 0},
]

def app(country):
    return {"answer": "Rome"}

report = run(cases, candidate=chains.candidate(app, output_key="answer"), mode="paired")
assert report["regressions"] == ["cities"] and report["new_requests"] == 1
```

With a threshold of one loss in paired mode, the audit only needs the previously correct French case here. The application receives `"France"`. The expected answer and old grade stay with the evaluator.

## Choose a one-line adapter

Use one of these callbacks in `run(cases, candidate=..., mode="paired", max_calls=20)` with your own case bank.

| Application | Callback |
|---|---|
| A [LangChain runnable](https://reference.langchain.com/python/langchain-core/runnables/base/Runnable/invoke) returning text or an AI message | `chains.candidate(chain)` |
| A runnable returning an answer alongside retrieved sources | `chains.candidate(chain, output_key="answer")` |
| A [LlamaIndex query engine](https://developers.llamaindex.ai/python/framework/module_guides/deploying/query_engine/) returning a response | `chains.candidate(query_engine)` |
| A function returning structured predictions | `chains.candidate(predict, grader="json")` |
| A nested result with a final answer | `chains.candidate(app, extract=lambda result: result["data"]["answer"])` |

The adapter looks for `invoke`, then `query`, then a callable. To choose another method directly, pass the bound method. Inputs pass through unchanged, so put the input object your chain expects in each case. For a chain that expects a question dictionary and a bank of text prompts, use `chains.candidate(lambda text: chain.invoke({"question": text}))`.

The default `exact` grader compares stripped text. `contains` searches for a nonempty reference without case sensitivity. `json` compares structured values with sorted keys. A malformed JSON answer earns zero. An invalid reference stops evaluation before the corresponding application call.

The default reader takes a message's text content or a query result's response. It rejects missing answers, unfinished tool calls, explicit truncation and mixed message blocks. Choose a single `output_key` or `extract` callback for custom results. With a custom extractor, check completeness before returning the final answer. Any exception during grading leaves the audit inconclusive. Use a synchronous application that returns a complete answer.

## Costs and privacy

Constructing a callback makes no inference requests. Running it can incur the configured application's provider, retrieval and tracing costs. The adapter neither configures the application nor changes its logging settings. `max_calls` limits case evaluations. One case can use several internal services. [LangChain message usage](https://reference.langchain.com/python/langchain-core/messages/ai/AIMessage) supplies token counts when available. They may cover only the final message. Missing counts remain unknown. Reconcile invoices and retries separately.

Freeze the application, retrieval corpus and grader before comparing versions. Isolate chat history and tool state per case. Use multiple workers only when the application can safely serve concurrent requests. For an existing pair of scored exports see [platform integrations](platforms.md).

## Offline SDK checks

The optional checks use Python 3.12 with `langchain-core==1.9.8` and `llama-index-core==0.14.26`. Both versions require Python 3.11 or newer. From the package root in an isolated environment, run

```sh
python -m pip install pytest langchain-core==1.9.8 llama-index-core==0.14.26
python -m pytest -q tests/test_chains.py
```

The two SDK tests use LangChain's fake chat model and LlamaIndex's mock LLM with outbound Python sockets blocked. Tests for absent SDKs are skipped. The ordinary callable tests need only pytest and FewerEvals.
