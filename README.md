# FewerEvals 2.0.0rc5

Check a model, prompt or agent update against a frozen bank. Identify affected tasks, put a ceiling on new evaluations and stop once the selected decision is known. This release candidate includes a local interface, Python API, command line, tests and reproducible comparisons. It is free for any use under [MIT-0](LICENSE), with no attribution required.

[English demo](https://fewerevals.gorev.space/?lang=en) · [Russian demo](https://fewerevals.gorev.space/?lang=ru) · [Paper and verification](docs/paper-checks.md) · [Evaluation rules](docs/statistics.md) · [Reproducible comparisons](docs/comparison.md)

Dmitrii Gorev’s *Least-cost certificates for AI regression audits* studies when partial results determine a fixed list of regressions. The library adds application adapters, a local dashboard and release checks. Its example banks are synthetic. Run `python3 -B demo/generate.py` to rebuild both the website data and the self-contained [Demo.html](Demo.html). Both include 10 rules, 5 loss thresholds and 4 discounts. The language switch keeps the selected rule, task and settings.

## Try it with Python 3.10+

Install the tagged release candidate in a virtual environment and run the synthetic example. The example makes no model calls.

```sh
python3 -m pip install https://github.com/gorevds/fewerevals/archive/refs/tags/v2.0.0rc5.zip
fewerevals demo --paper --html comparison.html
```

The command compares the rules on 42 tasks with 50 attempts each. Two tasks got worse.

```
rule          decision  grades  orders  flat cost  missed
full          FAIL       2,100       1    1,050.0       0
exact         FAIL       1,660       8    1,345.0       0
minimax       FAIL       1,828       5    1,135.0       0
static        FAIL       1,709       5      953.0       0
adaptive      FAIL       1,666       5      910.0       0
one-look      FAIL       1,347       5      864.0       0
fixed         FAIL       1,266       8      951.0       0
hochberg      FAIL       1,108      11      835.0       0
closed        FAIL       1,108      11      835.0       0
cal-hochberg  FAIL       1,087      11      835.0       0
pooled        FAIL       1,087      11      835.0       0
cal-pooled    FAIL       1,087      11      835.0       0
```

Without early stopping the check needs all 2,100 grades. The default rule `adaptive` needed 1,666 and is exact, like the four rules above it. The rules below it need fewer grades but can omit real losses, so choose them only if you accept that risk. The flat cost counts one unit per grade and half a unit in the first order.

Open `comparison.html` for the same table in a browser. To work from source, [download the repository](https://github.com/gorevds/fewerevals/archive/refs/heads/main.zip) or clone it with `git clone https://github.com/gorevds/fewerevals.git`.

## First run

1. Clone the repository and open [Demo.html](Demo.html) locally for an interactive example without installing anything.
2. With Python 3.10+ installed, open **Start.cmd** on Windows or **Start.command** on macOS. On Linux, or if your system blocks launchers, run `python3 start.py` in this folder. The panel runs on a private loopback URL until you stop the terminal. The core needs no external packages.
3. The demo deliberately fails on **case-41** and **case-42**. Choose CSV and select [cases.csv](examples/quickstart/cases.csv). Set **Loss count** to 2 and run. The decision is PASS. Change the count to 1 and run again. A previously correct answer now fails, so the decision is FAIL.
4. Save JSON or use the CLI to produce HTML and JUnit. The [report reference](docs/reports.md) explains every field and exit status. The dashboard can repeat an evaluation on 20 different orders of the same observations. Rerunning archived grades never changes what was already billed.

Run the first two commands from the repository root with Python 3.10 or later. Use a virtual environment and substitute its Python command if needed. The first two commands work offline. For the optional installation and CI example, build the wheel from this checkout. Building may download packaging tools.

```sh
python3 start.py doctor
python3 start.py run --config examples/quickstart/fewerevals.json -o result.json --html result.html --junit result.xml
python3 -m pip wheel --no-deps . -w dist
python3 -m pip install --no-index --no-deps dist/fewerevals-2.0.0rc5-py3-none-any.whl
fewerevals init evals --ci
fewerevals run --config evals/fewerevals.json
```

To add the check to another repository after building the wheel, run `python3 /path/to/fewerevals/start.py init evals --ci` **from its root**. This creates a workflow, a vendored wheel, sample data and local settings. Replace sample data before relying on the check. Generation creates files locally. The workflow runs only if you choose to add it to your repository and trigger it. Its example uses archived grades. The workflow uploads task-level artifacts to the repository's Actions storage. Review access and retention before enabling it. For another CI system use `fewerevals run` and collect its JUnit report. Exit codes are 0 for PASS, 1 for FAIL, 2 for an inconclusive result, invalid input or infrastructure error. Diagnostic reports without a decision use 0 for successful execution.

## Plan before paying

With old results alone, `fewerevals plan old.csv --drop 9` forecasts the grades and orders each rule would need. It also shows how often chance would list a task if no success rate changed. Use it to choose `--drop`. See [the planning guide](docs/planning.md).

## Existing evaluations

Combined CSV, JSON arrays and JSON Lines use `task,id,old,candidate`. Use unique, stable string IDs per task and integer grades 0 or 1. Optional columns include `input`, `expected`, `cost`, `latency_ms`, `input_tokens` and `output_tokens`. Leave an unknown measurement blank in CSV. Two exports can instead each contain a `score`. Matching uses task and ID, verifies available inputs and references and refuses missing or duplicate matches. Check the original roster and grader version separately. Two incomplete exports may share an omission.

| Question | Rule | Output |
|---|---|---|
| Did a task lose at least d successes? | `adaptive` by default | Exact list on this bank. Up to three orders by default. |
| Which previously perfect tasks suffered even one failure? | `dual` | The threshold list and the consistency list, with their union as the blocking decision. |
| Is either condition true? | `guard` | Only the union. A first failure resolves a formerly perfect task. |
| Can we plan without a distributional forecast? | `minimax` | Exact list. The calendar limits worst excess cost against resolution depth. |
| Can we precommit all order sizes? | `static` | Exact list using a forecast fixed before reading grades. |
| Can we request again as often as needed? | `exact` | Exact list using the required row prefixes. No order cap. |
| What if we read everything? | `full` | One order across the chosen roster. |
| Is a statistical exclusion acceptable? | `one-look`, `fixed`, `hochberg`, `closed`, `pooled`, `cal-pooled`, `cal-hochberg` | Specify `--beta` explicitly. Only physically verified losses enter the list. Excluded rows can hide real losses. |
| Does the sample support a change in rates? | `compare`, `sprt`, `paired`, `precision` | [Different sampling questions](docs/statistics.md). A monitor may end inconclusive. |

`--mode repeated` counts the **net** drop in successes on equal-sized rows. `--mode paired` counts newly failed items among previous successes only. Even `full` only checks old wins in that mode. `--drop` is an absolute count per task. The `paired` sequential **rule** is a separate test on matched trials run with `--mode repeated`. An empty roster or no eligible threshold task stops the run. Dynamic planning is limited to 200 trials per eligible task and 20 orders. At 200 trials the slowest rules take up to about a second per distinct old score. Use `exact` or `minimax` on larger rows.

```sh
fewerevals run old.json --new new.json --format braintrust --score-key exact --mode paired --drop 1
fewerevals run grades.csv --rule dual --drop 15 --orders 3 --first-rate 0.5
fewerevals compare grades.csv -k 3
fewerevals sensitivity grades.csv --rule guard --drop 15 --repeats 20
fewerevals benchmark grades.csv --paper --drop 15 --orders 3 --first-rate 0.5 --html prices.html
fewerevals run grades.csv --rule pooled --drop 15 --beta 1/2000 --dependence marginal
fewerevals sensitivity grades.csv --rule pooled --drop 15 --beta 1/2000 --repeats 20
```

`benchmark` uses one matched replay order to compare nine threshold rules by default. Add `--paper` for twelve, including closed Simes and exact prefix, which are absent from the ten-rule public demo. `sensitivity` varies the order for the selected rule and reports the number of losses, task replays and omissions at each severity. The order counts describe this bank only. Choose the decision, thresholds, model, intended roster, grader, order budget and risk allowance before testing new data.

## Connect an existing application

```python
from fewerevals import load, run
from fewerevals.connectors import chains

def check(my_chain):
    return run(load("examples/quickstart/cases.csv"),
               candidate=chains.candidate(my_chain, grader="exact"),
               mode="paired", drop=1, rule="adaptive", orders=3,
               workers=1, max_calls=10)
```

A callback sees the case without the grades. Return an integer 0 or 1 or a dictionary with `score` and optionally measurements. Avoid sharing state across trials. Use the same frozen grader for the baseline and the candidate. A callback can have external effects.

| Integration | First step |
|---|---|
| LangChain, LlamaIndex, Python callable | Supply an existing [synchronous chain](docs/chains.md) or function. |
| LangSmith, Braintrust, Inspect AI | [Read exports, fetch experiments or publish counts](docs/platforms.md). Optional SDKs for remote actions and native Inspect logs. |
| Promptfoo | [Import graded JSON or run an assertion template](docs/providers.md). Install its CLI separately for active evaluation. |
| OpenAI, OpenAI-compatible endpoints, vLLM, Ollama, Anthropic, Gemini | [Text generation and grading](docs/providers.md) with explicit operator settings. |
| AgentAssay, Reliagate, Pinbench, OptStop | [Optional native comparisons](docs/rivals.md) with different output contracts. |
| External evaluation queue | `fewerevals-csv` stages requests and reconciles responses. See [operations](docs/operations.md). |

## Request only needed grades

```sh
fewerevals init pilot --provider vllm --model my-deployed-name
fewerevals ui --config pilot/fewerevals.json
```

This replays the saved data locally. For live evaluation, stop the panel and edit `pilot/provider.json`. Check the version, endpoint, data, grader, risk policy and case limit. Then run `fewerevals ui --config pilot/provider.json --live` and review the settings before pressing **Run live project**. Restart the panel after each configuration change. `fewerevals run --config pilot/provider.json --live` does the same without a browser, and its checkpoint keeps every received grade if the run is interrupted. Select `ollama` for an existing local model, or use one of the configured HTTP providers. Keys belong in environment variables. A configured browser action requires confirmation and is limited to one live submission per server start. Cloud accounts, models and optional SDKs are separate. See [operations](docs/operations.md) for checkpoints, pricing and error handling.

## What has been tested

The [package comparison](docs/comparison.md) and [follow-up analysis](docs/improvements.md) provide scripts, synthetic inputs, decisions, prices and order sensitivity. Read [verification](docs/verification.md) for checked versions, remaining gaps and reproduction. An adaptive forecast can lose to a simple discounted full order. Evaluate actual provider bills and overhead on held-out releases before changing a production gate. This research release candidate has not been validated in production.

The [offline checker](docs/paper-checks.md) compares the product against the paper's serial code. The paper’s optional product comparison pins [v2.0.0rc3](https://github.com/gorevds/fewerevals/tree/v2.0.0rc3).

## New in this candidate

The library now has an open license. `fewerevals plan` forecasts grades and false alarms from old results only. A live run keeps every received grade after an error or an interruption and continues with `--resend`. `run`, `compare`, `demo`, `benchmark` and `sensitivity` print a short summary or a table on standard error, while standard output remains JSON. An invalid option is named in the error message. Continuous integration runs the tests on Linux, Windows and macOS. The calendars, forecast plans and first looks are tested against direct enumeration on short rows, and the local panel is tested over HTTP. Rows of 100 to 200 trials are planned two to four times as fast. No decision rule changed since rc4. See the [change log](CHANGELOG.md).

## License and citation

FewerEvals is released under the [MIT No Attribution license](LICENSE). Use, change, sell and redistribute it without asking and without keeping a notice. Optional third-party packages keep their own terms. If the library or the paper helps your work, a citation is welcome. See [CITATION.cff](CITATION.cff).
