# Reading a report

`fewerevals run` prints one JSON object and can save it with `-o`. `fewerevals.run` returns the same object as a dictionary. Its `schema` is `fewerevals/v2`.

```sh
fewerevals run --config evals/fewerevals.json -o result.json
```

## Use the decision in a script

| `decision` | Exit status | Meaning |
| --- | ---: | --- |
| `PASS` | 0 | No task is listed as a regression under the selected rule |
| `FAIL` | 1 | At least one task is listed |
| `INCONCLUSIVE` | 2 | The run stopped early or a monitor reached no decision |

Invalid input also gives exit status 2, with a message on standard error and no report. Treat any nonzero status as a blocked release.

A statistical rule can return `PASS` even though a task would fail on the full bank. `allowance` limits the chance of this under the assumptions in [the guide to rules](statistics.md). With an exact rule `PASS` means that no task reaches its threshold on the complete bank.

## Decision fields

| Field | Content |
| --- | --- |
| `regressions` | Final list of failing tasks. It is `null` after an interruption |
| `verified_so_far` | Tasks already shown to fail, also available after an interruption |
| `complete` | `true` if every task has a decision |
| `reason` | Why the run stopped early, or an empty string |
| `rule`, `mode`, `drop` | The selected settings. Monitors have no `drop` |
| `target` | `finite-list` for exact threshold rules, `guard` or `dual` for the rules with that name, `statistical-list` for rules that may exclude a task, `monitor` for sequential monitors |
| `allowance` | The error allowance `beta`, or `null` for exact rules |
| `threshold_regressions`, `consistency_losses` | The two lists of the `dual` rule. The second contains previously perfect tasks with any failure |
| `dependence`, `effective_allowance`, `raw_cutoff` | Order assumption, allowance after its adjustment and common cutoff of the rank rules. A rule without a common cutoff reports `null` and gives a cutoff for each task |

## Work and price

| Field | Content |
| --- | --- |
| `enrolled` | All attempts in the bank |
| `eligible` | Attempts in tasks that could still reach the threshold |
| `calls` | Candidate grades read, including archived ones |
| `new_requests` | Evaluations started by this process. It is 0 for a replay |
| `resent_requests` | Unconfirmed requests sent with `--resend` since the checkpoint was created. Each one may have been billed twice |
| `rounds`, `waves` | Number of orders and the size of each one |
| `first_rate` | Price of one grade in the first order. Later grades cost 1 |
| `flat_units` | Price of the grades read at these rates |
| `flat_census` | Price of every relevant grade in one first order. Compare it with `flat_units` |
| `cost` | Total from supplied costs or token prices. It is `null` after an interruption or if any value is missing |
| `input_tokens`, `output_tokens`, `latency_sum_ms` | Sums over the grades read, or `null` if any value is missing |
| `elapsed_ms` | Duration of this process |

In `paired` mode only previous successes are relevant. `flat_census` therefore excludes attempts that failed before.

## Each task

`tasks` maps a task name to its evidence.

| Field | Content |
| --- | --- |
| `status` | One of the values below |
| `n`, `old` | Attempts in the bank and previous successes among them |
| `observed`, `successes`, `failures` | Candidate grades read and their split |
| `threshold` | Failures needed for a regression |
| `raw_p`, `raw_cutoff` | Exact probability and cutoff of a rank rule, as fractions |
| `monitor` | Settings and state of a sequential monitor |

| `status` | Meaning |
| --- | --- |
| `VERIFIED` | The failures read reach the threshold |
| `REFUTED` | The successes read make the threshold impossible |
| `INELIGIBLE` | The task has too few relevant attempts to reach the threshold |
| `EXCLUDED` | A statistical rule stopped before the outcome was certain |
| `CONSISTENCY_LOSS` | A previously perfect task failed at least once but stayed below the threshold (`dual` only) |
| `UNRESOLVED` | The run was interrupted before a decision |
| `PASS`, `FAIL`, `INCONCLUSIVE` | Decision of a sequential monitor |

## Identify the run

`enrollment` is a fingerprint of the bank and the settings. A checkpoint can be resumed only with the same fingerprint. `replay` tells whether grades came from saved data. `order` is `random` for a fresh random order and `replay` if a seed was supplied. A replay with a seed can be repeated exactly.
