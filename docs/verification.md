# Checks for 2.0.0rc5

The Python core runs without network access or mandatory third-party packages. Continuous integration runs the tests on Linux with Python 3.10 to 3.14 and on Windows and macOS with Python 3.12. The local browser checks used Chromium. Windows and macOS launchers are provided but have not been executed on those systems. The demo uses a synthetic bank. An optional check constructs trial orders from published study counts. No real candidate prompts, credentials or client evaluation data are included.

| Component | Check | Limit |
|---|---|---|
| Core, runtime and CLI | All tests passed in the base environment. The 11 optional tests were skipped there. Continuous integration runs all of them except the Promptfoo evaluation with the real packages on Python 3.12. | Finite checks, without a new proof of statistical validity |
| Calendars, forecast plans and first looks | Direct enumeration of every calendar for rows of up to 8 grades and every adaptive or static plan for rows of up to 5 grades. The faster planner matched the rc4 planner on 1.45 million batch choices. The faster score, boundary and first-look code matched the previous version on 771,710 scores, 2,050 boundary distributions and 3,559 cost tables. | Short rows and a few prices only |
| Local panel | HTTP requests for the token, host, origin, content type, size and single live submission rules | Headless Chromium opened the demo on a desktop and a phone viewport and ran the panel without script errors or external requests. This is not part of continuous integration. |
| [Paper v13.0](paper-checks.md) | 39,696 batch replays against the serial reference, including three banks, with list, prefix, effective level, request and certificate checks | Generated orders from archived totals differ from the original response sequences. |
| `fixed`, `hochberg`, `pooled`, `cal-hochberg` and `cal-pooled` | 87,060 audits of random small banks returned the lists and per-task counts of a [second implementation](https://github.com/dolonet/dng_math/blob/e7b766ec4455c8dce8391e29a1b6d05716a3811e/papers/ai-regression-audit/reviews/independent_v13.py) written from the paper's statements, at widths 1, 2 and unlimited | One-time check on two or three tasks of at most six grades |
| Finite prefix engine | 2,368 labelled banks per rule for exact, fixed, Hochberg and closed Simes, including width and replay checks | Small banks only |
| LangChain 1.9.8 core and LlamaIndex 0.14.26 core | 16 adapter tests with synchronous local models and callables | No production agent, async or streaming path |
| LangSmith 0.18.4, Braintrust 0.59.0 and Inspect AI 0.3.299 | 26 tests including native SDK values and local logs | Remote reads and aggregate publishing exercised using doubles. No hosted account contacted. |
| Model adapters and Promptfoo 0.128.0 | 76 tests with local fixtures and a real Promptfoo Echo evaluation | No cloud completion, live GPU server or paid judge |
| AgentAssay 0.2.3 and Reliagate 0.2.0 | Native integration tests and 105 synthetic scenario and order combinations | [Different gates and boundaries](comparison.md) |
| Pinbench 0.1.0 and OptStop 0.5.0 | Earlier rc2 checks on 240 paired trials | See [scope and sampling warnings](rivals.md) |
| Price-aware schedules | Small exact price oracles and direct shuffled-order replays | A fitted forecast can lose to a simple baseline. |

The groups overlap. Do not add the test counts. The local CI check executes the generated installation and gate commands. The generated workflow has not been run on a hosted runner.

## Reproduce

From the unpacked kit, install the test extra in a fresh environment with `python -m pip install '.[test]'`. The first command below runs without pytest. With optional dependencies unavailable, the corresponding integration checks are skipped. To exercise the real Promptfoo test set `FEWEREVALS_PROMPTFOO` to an approved CLI path. The default echo test uses local input and output.

```sh
python -B benchmarks/verify_exact.py
python -B -m pytest -q
python -B benchmarks/improvements.py --check
```

Run the additional checks using [the comparison instructions](comparison.md) in isolated environments. The tested SDK extras are `.[platforms]`, `.[chains]` and `.[comparison]`. Use Python 3.12 for these. They install optional third-party packages under their own terms. The [Pinbench source revision](https://github.com/digitalinnovator/pinbench/tree/3906ed87e06f86a26f4f171198f46fb7abf59f8c) and [OptStop source revision](https://github.com/UKGovernmentBEIS/optstop/tree/1fa679ea82081a26c790c9e59f7e1365f8e34c4a) identify the versions used for the extra checks.

For field acceptance, start with an independent roster, frozen grader and completed historical grades. Verify IDs and both loss definitions. Replay across orders and prices. Then shadow a held-out release with explicit limits and reconcile the provider's actual bill, delays, controller overhead and remaining losses before enabling a blocking policy. Historical replay alone cannot establish future savings.
