# Comparing decisions on the same trials

A single new failure on each of eight perfect tasks changes the fraction of tasks solved every time. A large drop on two already imperfect tasks can leave that fraction unchanged. The two examples below show why the release criterion matters as much as the number of grades.

## Reproduce the comparison

Use an isolated Python environment containing the distributions `agentassay==0.2.3` and `reliagate==0.2.0`. These optional adapters invoke the installed libraries locally. The replay makes no model requests and needs no credentials.

```sh
PYTHONPATH=src python -B benchmarks/competitors.py > comparison.json
PYTHONPATH=src python -B benchmarks/competitors.py --order-check 20 > orders.json
PYTHONPATH=src python -B -m unittest discover -s tests -p 'test_rivals.py'
```

The first command emits one JSON report using seed 20261230. Use `--seed` to change it. The second also runs seeds 0 through 19. The reported versions come from installed distribution metadata. In the environment used here, AgentAssay's distribution reported 0.2.3 and its module variable `__version__` reported 0.1.2. The distribution lists AGPL-3.0-or-later and Reliagate lists MIT. Neither library is bundled with the core package.

The benchmark includes complete synthetic grades. Each of 12 tasks has 50 paired attempts. Baseline tasks T01 to T08 have 50 successes and T09 to T12 have 45. Each scenario flips the first specified successes to failures before a reproducible within-task shuffle. Baseline grades and all other slots stay fixed. All methods see the same candidate grades in the same order within each task where order affects the method.

| Scenario | New losses | Accuracy change in percentage points | Tasks losing all-attempt consistency | Tasks losing at least 15 successes |
|---|---|---:|---:|---:|
| Control | None | 0.00 | 0 | 0 |
| Small | 1 each on T01 and T02 | −0.33 | 2 | 0 |
| Widespread | 1 each on T01 to T08 | −1.33 | 8 | 0 |
| Large | 18 each on T01 to T08 | −24.00 | 8 | 8 |
| Localized | 18 each on T09 and T10 | −6.00 | 0 | 2 |

## Fixed samples

Both complete-table methods consume 600 candidate grades per scenario. The script checks agreement to absolute tolerance 1e−14 on both versions' average pass@3 and pass^3. Each task carries the same weight. The baseline values are 0.999830 and 0.907993 respectively.

| Scenario | Candidate pass@3 | Candidate pass^3 | Reliagate gate | Native McNemar p | FewerEvals fixed gate |
|---|---:|---:|---|---:|---|
| Control | 0.999830 | 0.907993 | PASS | 1 | INCONCLUSIVE |
| Small | 0.999830 | 0.897993 | INCONCLUSIVE | 0.5 | INCONCLUSIVE |
| Widespread | 0.999830 | 0.867993 | FAIL | 0.0078125 | INCONCLUSIVE |
| Large | 0.972075 | 0.410034 | FAIL | 0.0078125 | FAIL on 8 tasks |
| Localized | 0.984855 | 0.812202 | PASS | 1 | FAIL on 2 tasks |

Reliagate's native `gate` compares the fraction of tasks successful on all 50 attempts. It permits a drop of 0.05, uses alpha 0.05 and selected exact McNemar on the paired task indicators in all five cases. Applying FewerEvals's standalone McNemar test to those same task indicators reproduces all five native p-values. One trial can switch a perfect task's indicator. Further failures on an imperfect task preserve its indicator. The Localized result concerns this gate alone. The broader library also offers other statistics.

FewerEvals's fixed gate tests the direction of change **within each task** on paired trials. It adjusts both directions over 12 tasks using Holm at 0.05. PASS requires confirmed gains everywhere, so even Control is inconclusive. An inconclusive gate is a reason to review evidence. Its absence of confirmed losses cannot establish equivalence.

## Stopping rules

Each entry gives the suite decision and **candidate grades consumed**. An F means at least one task failed, P means every task passed and I means inconclusive. A suite can fail while some tasks remain unresolved. The JSON includes their IDs.

| Scenario | AgentAssay SPRT | FewerEvals SPRT | FewerEvals paired | FewerEvals precision |
|---|---:|---:|---:|---:|
| Control | P 356 | P 356 | I 600 | I 536 |
| Small | P 362 | P 362 | I 600 | I 544 |
| Widespread | P 368 | P 368 | I 600 | I 568 |
| Large | F 340 | F 340 | F 553 | I 600 |
| Localized | F 310 | F 310 | F 587 | I 536 |

The two candidate-only SPRTs use design points 0.70 and 0.90. Each directional allowance is 0.05/12 per task. The AgentAssay adapter calls `agentassay.statistics.sprt.SPRTRunner` once per task. The adapter maps native `accept_h0` to PASS, `accept_h1` to FAIL, and an unfinished stream at the cap to INCONCLUSIVE. Suite aggregation and risk allocation are performed by the adapter. The benchmark uses no other AgentAssay deployment logic.

The SPRTs agree here despite different boundaries. At equal per-direction level a, AgentAssay's Wald threshold for the favored likelihood ratio is (1−a)/a. FewerEvals uses 1/a. For a=0.1 and design points 0.30 and 0.93, two straight successes give a likelihood ratio 9.61. The native runner accepts the good-rate hypothesis, while FewerEvals remains inconclusive at a two-trial cap. The integration tests check that distinction.

The paired e-process uses zero margin and bet 0.5. With no discordances it accumulates no directional evidence. In Large it identifies eight failures and leaves four rows inconclusive. In Localized it identifies two failures and leaves ten inconclusive. Precision stopping asks for a candidate success interval of half-width 0.1 or less against a target of 0.8. A cap of 50 per task often leaves the requested precision unattained. Each method gets its own comparison at suite level 0.05. See [the sampling assumptions](statistics.md).

## Finite list

For the fixed bank, list every task with a net loss of at least 15 successes out of 50. Each entry gives candidate grades and submission rounds. The adaptive planner gets at most three rounds. Exact can use more rounds. The script checks every returned list against direct subtraction on the complete bank.

| Scenario | Full | Exact | Adaptive | Listed IDs |
|---|---:|---:|---:|---|
| Control | 600 / 1 | 428 / 4 | 440 / 1 | None |
| Small | 600 / 1 | 429 / 4 | 440 / 1 | None |
| Widespread | 600 / 1 | 430 / 4 | 440 / 1 | None |
| Large | 600 / 1 | 466 / 9 | 503 / 2 | T01 to T08 |
| Localized | 600 / 1 | 447 / 6 | 463 / 2 | T09 and T10 |

Exact and Adaptive can trade extra submissions for fewer grades. In Localized, Exact consumes 153 fewer candidate grades than Full and needs five extra rounds. Adaptive consumes 137 fewer and needs one extra round. The planner uses its beta forecast with `first_rate=0.5` for the first order. The table counts physical grades without weighting or applying a monetary tariff.

## Order sensitivity

In the additional 20 orders, every suite-level decision matched the corresponding decision above. The table gives minimum, median and maximum candidate grades in that order. The SPRT columns had the same three summaries. The complete JSON also records the other methods.

| Scenario | Each SPRT | Exact | Adaptive |
|---|---:|---:|---:|
| Control | 319 / 346 / 372 | 421 / 426 / 430 | 440 / 440 / 440 |
| Small | 325 / 352 / 384 | 423 / 427 / 431 | 440 / 440 / 440 |
| Widespread | 341 / 370 / 402 | 427 / 432 / 435 | 440 / 440 / 440 |
| Large | 297 / 343 / 400 | 446 / 460.5 / 480 | 468 / 494 / 511 |
| Localized | 250 / 292 / 307 | 430 / 440.5 / 450 | 447 / 459 / 464 |

These are permutations of the same hand-constructed rows. The order check measures sensitivity of this replay. It provides no power estimate, field error rate, latency or invoice. All attempts have already been generated. Here `calls` counts candidate grades a policy consumed, excluding old grades, in-memory validation and optional package initialization. The decisions answer different questions, so a lower count alone cannot rank methods. If a full scoreboard is required, all 600 candidate grades are needed.

## Use the adapters

```python
from fewerevals.connectors import agentassay, reliagate

cases = [
    {"task": "lookup", "id": str(i), "old": 1, "candidate": 0}
    for i in range(10)
]
a = agentassay.evaluate(cases, p_good=0.9, p_bad=0.7, max_pairs=10)
r = reliagate.evaluate(cases, k=3, max_regression=0.05)
assert a["tasks"]["lookup"]["native"]["decision"] == "accept_h1"
assert r["native"]["exit_code"] == 4
```

Both adapters accept complete case records with unique task and attempt IDs. The AgentAssay adapter consumes candidate grades in the supplied order within each task. Its `alpha` controls the nominal false-failure direction and `beta` the false-pass direction, following the native convention. The direct FewerEvals `decide("sprt", ...)` interface uses the reverse parameter names for those two directions. Match the directions explicitly for asymmetric allowances.

The Reliagate adapter assigns shared zero-based integer attempts to the two versions in encounter order and returns the original gate report under `native`. To import separate Reliagate JSONL exports, use `fewerevals.load(path, format="reliagate")` for each version and join them with `fewerevals.pair`. The bridge requires decided binary grades. Resolve abstentions and infrastructure errors before running these matched comparisons.
