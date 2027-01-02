# Changes

## 2.0.0rc5

- Release the library under MIT No Attribution (MIT-0). Add package metadata and a citation file.
- Add `fewerevals plan` and `fewerevals.plan`. They forecast grades, orders and price from old results only, and show how often chance alone would list a task at the chosen `--drop`. The summary of a failed audit on repeated trials mentions this chance if it exceeds 5%.
- Print a short summary or a comparison table on standard error, also for `sensitivity`. Standard output remains JSON.
- Name the invalid option in error messages, for example `orders must be an integer of at least 1`. Name a missing optional package in `fewerevals rival`.
- Require `input_price` and `output_price` together and say so.
- Test minimax calendars, adaptive and static forecast plans and first looks against direct enumeration on short rows. Test the local panel over HTTP, including the token, host, origin, size and single live submission checks.
- Run the tests on Linux, Windows and macOS with GitHub Actions.
- Test the LangSmith, Braintrust, Inspect, LangChain, LlamaIndex, AgentAssay and Reliagate adapters with the real packages in continuous integration, offline.
- Show every rule in the comparison table of the panel and of HTML reports. Rows beyond the tenth were hidden in a scrolling area without a hint. The task table names its size. Long task names wrap, so they no longer push the other columns off a narrow screen.
- Show a saved `compare` report as a table with accuracies, losses, gains and adjusted p-values. It was raw JSON. The summary of `compare` now gives both mean accuracies.
- Add `compare --bootstrap DRAWS`. The `--seed` option of this command had no effect without it.
- Say where an input file is wrong, by CSV line or by task and id. `fewerevals-csv` names the line of an unfilled or damaged answer and counts missing records. A malformed CSV file used to stop with the single word `Error`. Two exports that do not match now report how many cases each side lacks and name the first one. Errors in JSON Lines give the line and column of the file.
- Show real output at the top of the README.
- Explain every command and option in `--help`. `run` and `compare` were missing from the list.
- Describe every report field, task status and exit status in `docs/reports.md`. A test keeps the description complete.
- Handle rows of 100 to 200 trials faster and with less memory. The pooled and calibrated rules are about four times as fast, adaptive planning twice. `one-look` no longer runs for minutes. Every score, cutoff and order is identical.
- Skip blank lines in `fewerevals-csv` answers, which Python writes on Windows when a CSV file is opened without `newline=""`. Missing or duplicate records are still rejected.
- Keep the grades already received when an order of a live run fails or is interrupted. One failed request used to discard the whole order, and the run could not continue. The report now names the cause, for example HTTP 429. `run --resend` sends only the requests without a grade, and `resent_requests` counts them. A termination signal stops a live run as cleanly as Ctrl-C.
- Tell refused, truncated and empty answers from failed requests. `unfinished="fail"` counts them as failures, so that one refusal no longer blocks a live audit. The default still stops the run.
- Add `retries` to the settings of a model or judge. It repeats only requests that the service declined with HTTP 429 or 529, and honors `Retry-After`. The default is 0.
- Show the progress of a live run on standard error. `run(progress=...)` passes the order, received and requested grades to a function of your own.
- Let the browser see why the local panel refused a request. On Windows the connection could be reset first.
- Accept the ancillary files of manuscript version 13.0 in `benchmarks/verify_paper.py`. Appendix references follow that version.

No decision rule or stopping calculation changed. Reports gain the field `resent_requests`. Checkpoints of uninterrupted runs keep their format. Earlier versions reject a checkpoint that holds part of an order.

## 2.0.0rc4

- Retain fractional thresholds through fixed-sample comparisons.
- Treat empty CSV measurements as unknown and reject invalid archives before dispatch.
- Explain when to reconcile earlier requests after a checkpoint error. Require a single regular ledger file.

## 2.0.0rc3

- The edition pinned by the optional product comparison of the paper.
