# Operating a release check

## Scope and escalation

Start with the exact finite-list policy. Decide which item IDs, grades, prompt, version, trial seeds and grading convention define the check. For critical rows use an exact policy and an explicit threshold. A complete exact decision certifies the decision on that fixed bank under that grader. A model change, a bad reference or an unrepresentative roster can still make the deployment worse.

A statistical rule may drop a task that would have failed on the complete bank. The allowance concerns omitted tasks under the rule's randomization conditions. The high-level statistical runner requires `beta` explicitly. Freeze the bank independently of sampling order, use fresh independent uniform row permutations and allocate risk across all audits in the campaign. For example, 20 checks at 0.0005 each give an overall union bound of 0.01. The `fixed` and `one-look` exclusions use a Bonferroni allocation. If uniform orders can be dependent, review the [corrections and restrictions](statistics.md#finite-bank-audits) before selecting a prefix rule. `--dependence` selects a correction. It cannot verify the order law or correct for an adaptive grader. A supplied seed selects a replay and carries no prospective claim. The low-level `audit` and `replay` entry points retain the historical default of Hochberg at 0.01. Prefer `run` for an exact default.

For live models, a finite-bank statement requires outcomes tied to trials independently of request order. Shared agent state, batching, cache interactions, a changing backend and nondeterministic judges can break that condition. The [sampling monitors](statistics.md) use different assumptions. A FAIL with incomplete monitors is evidence of at least one failure. Inspect `complete` before treating a list as exhaustive.

## Costs

`orders` bounds logical waves for minimax, adaptive, static, guard, dual and one-look. For the other rules, a width controls prefix requests where applicable. A wave is a set of requested grades. The built-in HTTP adapter calls the synchronous text endpoint per selected grade, optionally in parallel. There is no automatic cloud Batch API submission or discount. `first_rate` is a price scenario for the first wave, default 1.0, followed by full price. An operator must check actual tariffs and scheduling constraints.

Reports separate archived grades read (`calls`), newly scheduled evaluations (`new_requests`), rounds and token counts. A partial failed wave may have been billed. Its scheduled count can exceed the number actually dispatched, and missing cost is left unknown. `flat_units` and `flat_census` compare a hypothetical uniform price with one initial order. `cost` uses supplied per-case costs without discounts already applied, or input and output prices per million tokens. A judge adds a second request per case. Provide a combined cost through a custom callback if judge and candidate rates differ. Summed request duration differs from wall time. Check integration overhead, historical grades, queue delays and the cost of a missed loss separately.

An adaptive forecast uses historical counts for planning only. The default Beta forecast for the failure rate starts with parameters 1 + old failures and 1 + old successes. The plugin alternative uses the corresponding fixed mean. The joint `dual` planner keeps a previously perfect task unresolved while no failure has appeared and any slot remains. Its forecast cost concerns identifying both lists separately. For the union alone, `guard` sets the threshold to one on formerly perfect rows. Neither forecast guarantees the cheapest bill on every order. The order sensitivity report should be used for diagnostics, with a separate held-out bank for choosing a policy.

## Interruptions and recovery

Set `max_calls` before any live run. This bounds case evaluations, including those accepted earlier in the same checkpoint. It cannot bound the number of backend retries, judge requests or dollars. Each wave is checked in full against the remaining allowance. If it does not fit, the run returns INCONCLUSIVE. A provider exception or invalid grade also blocks a pass. Inspect `verified_so_far` and the per-task evidence. A resource interruption with `regressions=null` has no final list.

Supply `checkpoint` and a frozen `version` for a resumable live run. Successful waves are written atomically. Use a private local filesystem. The ledger contains identifiers, order, binary grades, measurements and an enrollment fingerprint. Protect it like evaluation data. It omits prompts, answers and API keys. Treat checksums as corruption checks only. The same file with a raised case cap reuses accepted grades. Do not retry an uncertain submission automatically. If a lock directory or pending wave survives a crash, reconcile provider records and charges, preserve the original ledger and use a separate run only after accounting for the outstanding work.

## External CSV queue

The separate `fewerevals-csv` workflow uses a percentage threshold and its own schema. Old paired rows use `row,item,old`. Repeated rows use `row,item,trial,old`. It produces request files that must be filled with binary `new` grades and returned with matching identifiers and request tokens. Keep the answer outside the run directory and leave the original request in place.

```sh
fewerevals-csv init paired history.csv private-run --percent 10 --rule exact
fewerevals-csv advance private-run answer.csv
fewerevals-csv verify private-run
```

Repeat advance for each newly issued wave. An interruption while files are being written leaves an incomplete folder, and later commands stop. After an interrupted `init`, remove the new folder and start again. After an interrupted `advance`, copy the folder, remove only the files that this advance added and repeat it with the same answer. For the first answer these are `answer-0001.csv`, `seal-0001.sha256` and `request-0002.csv` or `report.json`. Verification replays the saved responses. The queue is file-based and leaves actual provider dispatch to the operator. Keep these files private and avoid treating untrusted identifiers as spreadsheet formulas.
