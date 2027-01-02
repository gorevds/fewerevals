# Connecting a model or Promptfoo

The Python adapters use the standard library. Reading exports is offline. Generation and model grading send data to the selected service. Use an endpoint, model, input set and budget approved for the data.

## Start with an existing test bank

This example expects a local vLLM chat server. Replace the model name with the deployed name. The callback sends one request for each selected case and compares the stripped text to the reference locally.

```python
from fewerevals import run
from fewerevals.evaluate import model_callback

bank = [
    {"task": "addition", "id": "a", "input": "Return only 2+3.", "expected": "5", "old": 1},
    {"task": "addition", "id": "b", "input": "Return only 1+1.", "expected": "2", "old": 1},
]
model = dict(provider="vllm", model="my-local-model", max_tokens=64, timeout=30)
evaluate = model_callback(model, grader="exact")
report = run(bank, candidate=evaluate, mode="paired", rule="adaptive",
             drop=1, orders=2, max_calls=2)
print(report["decision"], report["regressions"], report["input_tokens"])
```

With paired mode and a drop of one, a task is flagged as soon as a previously correct case fails. For local grading, choose `exact`, `contains` or `json`. A separate judge can replace the local assertion.

```python
judge = dict(provider="ollama", model="my-local-judge", temperature=0)
evaluate = model_callback(model, judge=judge)
```

A judged case makes two requests, one for the answer and one for the verdict. The judge receives the question, answer and reference. `max_calls` counts case evaluations. Allow for both services and any server-side retries when setting a budget. A judge can be wrong or influenced by the input. Check it against a known sample and freeze its version and rubric before comparing runs.

## Direct text API

```python
from fewerevals.connectors import models

answer = models.generate("What is 2 + 3?", **model)
verdict = models.grade("What is 2 + 3?", output=answer["text"], expected="5", **judge)
```

`generate` returns `text`, `input_tokens` and `output_tokens`. `grade` additionally returns integer `score` and accepts only a stripped verdict of `0` or `1`. Its token counts refer to the grading request alone.

| `provider` | Default `base_url` | Default key variable | API |
|---|---|---|---|
| `openai` | `https://api.openai.com/v1` | `OPENAI_API_KEY` | [Chat Completions](https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create/) |
| `openai-compatible` | Supply a base URL including the API prefix | None | Chat Completions with `max_tokens` |
| `vllm` | `http://127.0.0.1:8000/v1` | None | [vLLM chat](https://docs.vllm.ai/en/stable/serving/online_serving/) |
| `ollama` | `http://127.0.0.1:11434` | None | [Ollama /api/chat](https://docs.ollama.com/api/chat) |
| `anthropic` | `https://api.anthropic.com/v1` | `ANTHROPIC_API_KEY` | [Messages](https://platform.claude.com/docs/en/api/messages/create), [version 2023-06-01](https://platform.claude.com/docs/en/api/versioning) |
| `gemini` | `https://generativelanguage.googleapis.com/v1beta` | `GEMINI_API_KEY` | [generateContent](https://ai.google.dev/api/generate-content) |

Use trusted operator settings. Supply `api_key_env="TEAM_MODEL_KEY"` to read a credential from that variable. A custom base URL receives no implicit cloud key. Supply a base URL without the final operation path, credentials, query string or fragment. HTTPS uses default certificate verification. HTTP is limited to loopback. The adapter opens a direct connection, ignores proxy environment variables, refuses redirects and makes no automatic retries by default. With `retries=5` in the model settings, a request declined with HTTP 429 or 529 is repeated up to five times. The adapter waits as long as `Retry-After` says, or 1, 2, 4 and up to 60 seconds without it. It stops if the service asks for more than two minutes. The pause is part of `latency_ms`. Other errors are never repeated, because the request may have been processed and billed.

The default socket timeout is 60 seconds per blocking operation. The default `max_tokens` is 1,024. Reasoning tokens usually count toward it, so raise it for models that reason before they answer. Choose a cap supported by the model. `temperature` and `system` are omitted unless supplied. Recent models may reject `temperature` with HTTP 400. This adapter supports single-turn text. Malformed usage, ambiguous grades, HTTP errors and responses above 8 MiB raise exceptions. With `run`, they leave the decision inconclusive. See [Interruptions and recovery](operations.md#interruptions-and-recovery).

### Refused and truncated answers

A new model may refuse a question, run into `max_tokens` or return no text. By default this stops the audit, and the report says which of the three happened. Sending the same request again usually gives the same result. If such an answer is a failure for your product, decide so before the audit:

```python
evaluate = model_callback(model, grader="exact", unfinished="fail")
```

In a JSON configuration for `fewerevals run --live`, set `"unfinished": "fail"`. The answer then gets the grade 0 and its tokens are counted. Responses with an unknown stop reason, HTTP errors and unfinished verdicts of a judge still stop the audit. Grade the old model by the same convention.

Missing usage stays unknown. The callback adds generation and judge token totals when both are available. Counts include Anthropic cache reads and writes in input and Gemini thought tokens in output when separately reported. `run(..., input_price=1, output_price=2)` illustrates rates per million tokens. A single pair of rates only estimates costs when services share those rates. Reconcile separate tariffs, caching discounts and failed calls against the provider bills.

## Pair two completed Promptfoo runs

Export one prompt and provider per run in the [Promptfoo JSON or JSONL format](https://www.promptfoo.dev/docs/configuration/outputs/). Keep the original ordered roster, inputs, assertions and model versions. FewerEvals compares the selected grades without issuing new requests. A replay saves no calls on work already done.

```python
from fewerevals import load, pair, run

old = load("old.json", "promptfoo")
new = load("new.jsonl", "promptfoo")
paired = pair(old, new)
report = run(paired, mode="paired", rule="adaptive", orders=3)
```

- JSON accepts `results.results`, a single `results` array or a bare array. JSONL and NDJSON contain one result per nonempty line.
- Use `vars.task`, `vars.id`, `vars.input` and `vars.expected`. The loader also accepts `testCase.vars` and task, ID or reference from `testCase.metadata`. A supplied `task=` overrides the task. Its final fallback is `promptfoo`. Without a case ID, the loader uses `testIdx`. This is safe only when the ordered test definitions were frozen. The result UUID can change on each run.
- Other input variables become a dictionary. With no input variables the loader uses `prompt.raw`. Missing reference data stays `None`. Check assertions and roster completeness independently because two exports can share an omission or hide grader drift.
- By default a Boolean `success` must agree with `gradingResult.pass`. To select a binary numeric score use `score_key="score"` or a key in `namedScores`. Missing grades, ungraded runs, duplicate identities, mixed columns, unsupported failure reasons and provider errors are rejected. Promptfoo 0.128.0 includes a top-level error message for an ordinary assertion failure with `failureReason=1`. An explicit failed verdict is required for this case.
- Reported provider cost, latency and prompt and completion tokens accompany the grades when present. Validate these fields against your own exporter before using them to plan spending.

## Evaluate selected cases through the Promptfoo CLI

Install and pin a trusted Promptfoo CLI separately. Save this template as `echo.json`. Its [Echo provider](https://www.promptfoo.dev/docs/providers/echo/) returns its input and the assertion compares it with the expected text. This example needs no model.

```json
{
  "providers": ["echo"],
  "prompts": ["{{input}}"],
  "defaultTest": {"assert": [{"type": "equals", "value": "{{expected}}"}]}
}
```

```python
from fewerevals import run
from fewerevals.connectors import promptfoo

callback = promptfoo.runner("echo.json", with_metrics=True)
bank = [
    {"task": "echo", "id": "01", "input": "one", "expected": "one", "old": 1},
    {"task": "echo", "id": "02", "input": "two", "expected": "wrong", "old": 1},
]
result = run(bank, candidate=callback, mode="paired", rule="adaptive", orders=2)
assert result["decision"] == "FAIL"
```

The runner accepts one prompt, one provider and a nonempty `defaultTest.assert` list. An optional description is allowed. Omit the tests. Each callback builds one test from `task`, `id`, `input` and `expected`. Non-string values are encoded as JSON strings. Template delimiters and file or web URL references in case data are rejected. The callback returns an integer by default. With `with_metrics=True` it returns a score and the available usage fields.

Each [CLI invocation](https://www.promptfoo.dev/docs/usage/command-line/) uses a private temporary directory, disabled cache and persistence, a default timeout of 120 seconds and suppressed stdout and stderr. It verifies the returned case and status 0 or 100. A fresh process per selected case can be expensive. Include that overhead before choosing this path.

Only use trusted templates, installed programs and inputs. Promptfoo can execute code and make its own network requests, including grader calls and retries. Use absolute paths for external resources. Choose the executable via `executable=` and explicitly pass required environment names, for example `env_names=("OPENAI_API_KEY",)`. No cloud API keys are inherited by default. The runner requests disabled [telemetry and updates](https://www.promptfoo.dev/docs/configuration/telemetry/). For offline use, enforce network isolation externally, since [Promptfoo documents an opt-out request](https://www.promptfoo.dev/docs/faq/).

## Verification

Run `python -m pytest -q tests/test_providers*.py` from the source tree with the test dependencies installed. Set `FEWEREVALS_PROMPTFOO` to an absolute path to the CLI or an offline wrapper to enable the real Echo test. Checks used Promptfoo 0.128.0 and Node 24.19.0 for Echo. The model protocols were tested with loopback fixtures, without paid endpoints. Verify your specific service and model before relying on live behavior.
