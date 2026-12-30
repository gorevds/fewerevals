# Detecting the first miss and pricing the first order

A task can go from 50 successes to 49 and stay well above a 15-loss threshold. The `dual` rule reports this first miss and every task crossing the original threshold. The extra check has a cost. On the Widespread example it finds eight additional tasks and raises the reference bill from 220 to 272 units at a half-price first order.

**Planning the two checks together can help or hurt.** In that same example the joint plan saves 26 units against a simple follow-up on the reference order. Over all uniformly shuffled orders it costs 24.96 units more on average. The difference comes from where the eight new failures land.

## Reproduce the results

Run from the software root using Python 3.10 or later. The script uses the standard library, the local package and the synthetic fixtures in [competitors.py](../benchmarks/competitors.py). No provider, external package or network request is needed.

```sh
PYTHONPATH=src python3 -B benchmarks/improvements.py --check
PYTHONPATH=src python3 -B benchmarks/improvements.py
```

The first command verifies the [saved results](../benchmarks/results/improvements.json). The second prints a fresh JSON report. The [benchmark source](../benchmarks/improvements.py) contains the pricing rules, prefix checks, small exhaustive test and order counts.

## What each audit returns

Each of 12 tasks has 50 paired attempts. Baseline tasks T01 to T08 are perfect. T09 to T12 have 45 successes each. All new losses flip old successes. The other grades stay unchanged. These are the [same five scenarios](comparison.md) used for the package comparison.

* `adaptive` returns the tasks with at least 15 fewer successes on the fixed table.
* A **follow-up** starts with that threshold plan. For any formerly perfect task that stops with no failure, buy every unread grade for the task in the next order. The first failure settles loss of perfection. Ruling out any failure requires every grade.
* `dual` chooses order sizes for both checks together. It returns `threshold_regressions`, `consistency_losses` and their union in `regressions`. Overlap counts once. A task in either list makes the completed decision FAIL.

The follow-up and joint policies must recover the same two lists. The threshold-only policy answers a narrower question. The consistency list names each formerly perfect task with a new failure. A suite-wide significance test on the fraction of perfect tasks is a separate decision.

| Scenario | New losses | Threshold list | Consistency list | Distinct alerts |
|---|---|---|---|---:|
| Control | None | None | None | 0 |
| Small | 1 each on T01 and T02 | None | T01 and T02 | 2 |
| Widespread | 1 each on T01 to T08 | None | T01 to T08 | 8 |
| Large | 18 each on T01 to T08 | T01 to T08 | T01 to T08 | 8 |
| Localized | 18 each on T09 and T10 | T09 and T10 | None | 2 |

## Cost of a second list

Use `drop=15`, `orders=3`, `mode="repeated"`, `forecast="beta"`, `first_rate=0.5` and seed 20261230. Every schedule receives the same order within each task. The first order costs 0.5 units per candidate grade. Later grades cost one unit each. A full table bought at once uses 600 candidate grades and costs 300 units.

Each cell gives **grades / bill**. The last column subtracts the joint bill from the follow-up bill. Both retrieve the same alerts.

| Scenario | Adaptive | Follow-up | Dual | Saved units |
|---|---:|---:|---:|---:|
| Control | 440 / 220 | 544 / 324 | 544 / 272 | 52 |
| Small | 440 / 220 | 531 / 311 | 544 / 272 | 39 |
| Widespread | 440 / 220 | 518 / 298 | 544 / 272 | 26 |
| Large | 503 / 283 | 503 / 283 | 544 / 272 | 11 |
| Localized | 463 / 243 | 567 / 347 | 567 / 295 | 52 |

On Control, the threshold plan initially buys 37 grades on each perfect task and 36 on each imperfect task. The follow-up buys 8 × 13 = 104 additional grades at full price. Dual buys those 104 grades in its first order and saves 52 units. On Localized both plans consume 567 grades. Their order sizes are 440 then 127 for the follow-up and 544 then 23 for Dual. Buying all 600 grades at once would cost less than the follow-up here.

### Does the saving survive a different order?

The next table compares the follow-up with Dual. Positive savings favor Dual. The sample counts cover seeds 0 through 19 and exclude the reference seed. The conditional means cover **every** arrangement of the observed failures under independent uniform permutations within tasks. The last column repeats the comparison with both policies designed and billed at full price.

| Scenario | Half-price sample wins / ties / losses for Dual | Mean half-price saving | Chance Dual costs more at half price | Mean flat-price saving |
|---|---:|---:|---:|---:|
| Control | 20 / 0 / 0 | 52.00 | 0% | 0.00 |
| Small | 20 / 0 / 0 | 32.76 | 0% | 2.20 |
| Widespread | 0 / 1 / 19 | −24.96 | 87.19% | 8.80 |
| Large | 12 / 0 / 8 | −0.46 | 49.17% | 3.69 |
| Localized | 20 / 0 / 0 | 52.00 | 0% | 0.00 |

Widespread admits a direct check. On each formerly perfect task the first 37 grades always settle the threshold. A follow-up costs 13 units only if the task's one failure lies among the last 13 positions. Let X count the tasks with such late failures. Under independent uniform ordering X is binomial with 8 trials and probability 13/50. The follow-up bill is 220 + 13X. The joint bill is 272. The saving is 13X − 52, with mean −24.96. In the reference order six failures arrive late, which gives the observed saving of 26. The script checks the mean and all three sign probabilities independently with this formula.

## Scheduling for an undiscounted first order

Suppose every grade actually costs one unit. Compare a schedule planned at 0.5 and subsequently charged one unit per grade with a schedule planned at 1.0 from the start. Both schedules pay the same tariff. The design changes only the requested batches. Each comparison holds the output requirement fixed.

The two reference columns give **repriced / directly planned** costs. The mean savings are repriced cost minus directly planned cost over all uniform orders. The sample ranges give the minimum and maximum savings across the 20 extra seeds.

| Scenario | Adaptive reference | Adaptive mean | Adaptive sample range | Dual reference | Dual mean | Dual sample range |
|---|---:|---:|---:|---:|---:|---:|
| Control | 440 / 431 | 11.31 | 7 to 16 | 544 / 543 | 3.31 | −1 to 8 |
| Small | 440 / 432 | 9.87 | 6 to 14 | 544 / 523 | 24.23 | 9 to 34 |
| Widespread | 440 / 433 | 5.55 | 1 to 11 | 544 / 496 | 86.99 | 72 to 110 |
| Large | 503 / 502 | −0.38 | −15 to 12 | 544 / 502 | 55.77 | 36 to 79 |
| Localized | 463 / 455 | 9.09 | 2 to 14 | 567 / 567 | 1.09 | −6 to 6 |

In Large, directly planning the adaptive rule at unit price saves 12 grades on seed 1 and costs 15 additional grades on seed 12. It costs more on 46.57% of all uniform orders. The forecast used to plan batches can differ from the actual failure pattern. Price-aware planning offers no per-order saving guarantee.

## When the union alone is sufficient

The optional `guard` rule returns the same union as Dual. On a formerly perfect task, a single observed miss puts the task in the union. Guard can then stop without determining whether the loss also reached 15. On other tasks it checks the original threshold.

| Reference order at full price | Guard grades | Dual grades | Grades saved by asking only for the union |
|---|---:|---:|---:|
| Control | 543 | 543 | 0 |
| Small | 522 | 523 | 1 |
| Widespread | 485 | 496 | 11 |
| Large | 247 | 502 | 255 |
| Localized | 567 | 567 | 0 |

In Large, both return eight task IDs. Dual additionally establishes that all eight lost at least 15 successes. With a half-price first order the two plans have the same bill on all five reference fixtures. This supplementary comparison uses seed 20261230 only.

## What the checks establish

The program compares the returned lists with direct full-table counts. It reconstructs the purchased prefixes and checks whether any completion could change a decision. A formerly perfect task needs an observed failure or all 50 successes to settle consistency. Each bill is recomputed from its order sizes. The reconstructed follow-up schedule also matched all 210 order-size and bill records captured from the earlier implementation across five fixtures, 21 seeds and two prices.

For the all-orders calculations, two policies advance together through the same stream. At the earlier of their next checkpoints, a block of length d with x failures represents C(d,x) binary arrangements. Only the policies reaching that checkpoint choose a new batch. After both stop, the counter includes every arrangement of the remaining failures in the unread suffix. Each row's counts must sum to C(n,f) for n attempts and f fixed failures. Convolving independent row counts gives the distribution of the suite bill difference. The JSON preserves exact integer weights and rational means.

A separate check runs every length-eight binary candidate row for old scores 7 and 8, with a two-success loss threshold. The 512 direct examples reproduce all 108 histograms across the six cost comparisons, two old scores and nine possible failure counts. This checks the counting procedure against the runtime on those cases. The counter uses the runtime's batch choices, so it cannot independently certify forecast optimality.

All results concern synthetic fixed tables. The order probabilities condition on the complete grades and describe shuffle sensitivity. They do not predict future failure rates. The cost unit excludes historical grades, per-order overhead, latency and infrastructure charges. No live bill was incurred.
