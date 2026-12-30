# Compare evaluation runs

## Try a local comparison

The following example works with the base installation. It compares two Braintrust-shaped records, detects one lost case, and writes a local Inspect report. Run it in a fresh directory. The report writer refuses to overwrite an existing file.

```python
from fewerevals import pair, run
from fewerevals.connectors import braintrust, inspect_ai, langsmith

def experiment(grade):
    return [{"metadata": {"task": "cities", "case_id": "fr"},
             "input": "France", "expected": "Paris", "scores": {"exact": grade}}]

before = braintrust.from_results(experiment(1), score_key="exact")
after = braintrust.from_results(experiment(0), score_key="exact")
report = run(pair(before, after), mode="paired", drop=1, rule="full")
assert report["regressions"] == ["cities"]
print(inspect_ai.publish(report, project="reports", run_name="comparison"))
```

For two completed files replace the calls to `from_results` with `braintrust.load("before.json", score_key="exact")` and `braintrust.load("after.json", score_key="exact")`. The two sides can come from different connectors if every task, ID, input, reference and grading convention matches. Use `mode="paired"` to count losses on previously successful examples. Use `mode="repeated"` for a net decline in successes across an equal number of trials. The threshold is an absolute count per task. Completed experiments have already incurred their evaluation costs.

### Run from the terminal

With two Braintrust JSON exports and the same metric in both, run these commands separately.

```sh
fewerevals run before.json --new after.json --format braintrust --score-key exact --mode paired --drop 1 --rule full -o audit.json
fewerevals publish inspect audit.json --project reports --run-name local-audit
```

The first command returns exit code 1 if it finds a regression. The second command writes `reports/local-audit.json`. Use `--format langsmith` or `--format inspect` for the other file types. Hosted CLI publishing requires `--upload` and an explicit destination. Only publish trusted reports.

## Choose a source

All three connectors accept local JSON with no SDK installed. Run `python -m pip install '.[platforms]'` from the package root on Python 3.11+ for all SDKs, or select an individual extra below.

| Extra | Python entry point | Local source | Stable item key |
|---|---|---|---|
| `langsmith` | `langsmith.from_results(results, score_key="correct")` | SDK evaluation rows in a JSON array, a `results` array, or JSON Lines | `example.id` |
| `braintrust` | `braintrust.from_results(result, score_key="exact")` | Experiment events or evaluation rows in an array, `events`, `results`, or JSON Lines | Prefer `metadata.case_id`, then `dataset_record_id`, `origin.id`, finally `id` |
| `inspect` | `inspect_ai.from_log(log, score_key="match")` | One successful EvalLog in JSON or a native `.eval` file with the SDK installed | `sample.id` in one epoch |

Pass the same explicit `score_key` to both loads. Omitting it requires a single consistent metric within each file. The connectors accept numeric 0 or 1 and booleans. Inspect also accepts `C` and `I`. An ungraded, partial or failed item needs resolution before comparison. Multiple trials need separate stable slot IDs. Automatic row numbers and per-experiment event IDs are unreliable across shuffles or reruns.

- **LangSmith** uses the dataset sample's `inputs`, reference `outputs`, `metadata.task` and the selected entry in `evaluation_results.results`. Keep the same example UUID across runs. Use the iterable returned by [evaluate](https://reference.langchain.com/python/langsmith/client/Client/evaluate). A project-wide average cannot reconstruct case grades.
- **Braintrust** reads `input`, `expected`, `metadata.task` and `scores`. It skips child spans with a different `root_span_id`. Set `metadata.case_id` on each input to [Eval](https://docs.braintrust.dev/evaluate/run-evaluations) when the dataset has no persistent IDs.
- **Inspect** reads sample inputs, choices, targets and scorer values from [evaluation logs](https://inspect.aisi.org.uk/eval-logs.html). Use a complete single-epoch log. Sample `metadata.task` overrides the log task. Invalidated samples, resource limits and count mismatches stop import. For attachment-heavy logs, use the SDK and resolve attachments consistently on both sides.

Without task metadata, LangSmith and Braintrust group cases as `default`. The optional `task="cities"` argument forces one common group. Compare the imported roster with an independent manifest. Pairing alone cannot detect an item missing on both sides.

Each connector preserves supplied token counts, elapsed milliseconds and cost when available. LangSmith uses run fields and Braintrust uses root event metrics. Inspect sums per-model usage, includes cache reads and writes in input tokens, and reports total cost only when all models supply a cost. Provider accounting conventions can differ. Check the original bill before combining costs.

Save a selected metric with `langsmith.export(results, "old.json", score_key="correct")` or `braintrust.export(result, "new.jsonl", score_key="exact")`. These files include inputs and reference answers. Without an explicit key, the exported metric is named `score`. The call `inspect_ai.export(log, "complete.json")` copies the whole log, including any private traces. Keep these files local unless sharing is authorized.

## Evaluate only requested items

Each connector offers `candidate(evaluate_one, score_key=...)`. The callback receives a case and returns a one-example SDK result, or one Inspect log with a single sample. The adapter checks identity, input and expected answer before passing the grade to the audit. Here is a local example using Braintrust with a deterministic candidate.

```python
from braintrust import Eval
from fewerevals import run
from fewerevals.connectors import braintrust

cases = [{"task": "cities", "id": "fr", "input": "France", "expected": "Paris", "old": 1}]

def exact(output, expected):
    return int(output == expected)

def evaluate_one(case):
    item = {"input": case["input"], "expected": case["expected"],
            "metadata": {"case_id": case["id"], "task": case["task"]}}
    return Eval("cities", data=[item], task=lambda input: "Rome",
                scores=[exact], no_send_logs=True, enable_cache=False)

grade = braintrust.candidate(evaluate_one, score_key="exact")
report = run(cases, candidate=grade, mode="paired", drop=1)
assert report["decision"] == "FAIL"
```

For LangSmith, return a one-example `evaluate(..., upload_runs=False, disable_evaluator_tracing=True)` result. For Inspect, return the single log from `inspect_ai.eval` in your SDK code. The adapter never enables tracing. Your own model, callback, SDK configuration and instrumentation control their network use and charges. Freeze the model, per-item randomness and grader before starting. Check a deferred batch against provider records before resubmitting.

## Hosted access requires an explicit call

Configure credentials through each SDK's own environment. The following calls contact services. Pick the operation and destination you intend. Keep credentials and sensitive text out of project and run names.

| Operation | Python call |
|---|---|
| Read a LangSmith experiment | `langsmith.fetch("experiment-name", score_key="correct")` |
| Read from an active async loop | `await langsmith.afetch("experiment-name", score_key="correct")` |
| Read a Braintrust experiment | `braintrust.fetch("project", "experiment-name", score_key="exact")` |
| Add one LangSmith feedback record | `langsmith.publish(report, project="existing-project", run_name="audit-1")` |
| Write one private Braintrust experiment | `braintrust.publish(report, project="project", run_name="audit-1")` |

LangSmith reads the [dataset experiment cursor](https://docs.langchain.com/langsmith/smithdb-sdk-migration-experiments) and requires one completed run and one selected feedback value per example. Hosted reporting uses [project feedback](https://reference.langchain.com/python/langsmith/client/Client/create_feedback). Braintrust opens [existing experiments in read-only mode](https://docs.braintrust.dev/kb/large-experiment-downloads-timeout-in-ui) for imports. Its publisher disables Git metadata collection and flushes one aggregate event. Creation may also create a project. Check the returned destination before repeating a write.

The publishers send a run label, rule, completion state, decision, final regression count when known, calls and rounds. They omit task names, prompts and answers. The score `fewerevals_pass` equals 1 for PASS and 0 for FAIL. INCONCLUSIVE has no numeric score. Check `complete` before using any count. The local Inspect file describes one aggregate audit. Its log status indicates successful file generation. Read the audit decision in the metadata.

## Reproduce the checks

From the package root, run `python -m pip install '.[test,platforms]'` and `python -m pytest -q tests/test_platforms*.py`. The SDK tests use isolated subprocesses with a guard against outbound Python sockets. They cover LangSmith 0.18.4, Braintrust 0.59.0 and Inspect AI 0.3.299 on Python 3.12. Hosted reads and writes use test doubles. Live authentication, server permissions, persistence and billing remain untested.
