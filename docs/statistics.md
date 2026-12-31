# Choosing an evaluation rule

Use the finite-list rules when the question is which rows on a frozen bank crossed a count threshold. Use the sampling methods below for claims about fresh trials. Every supporting probability statement requires its own sampling model. Replaying a known table demonstrates the calculations only.

| Question | Entry point | What a failure means |
|---|---|---|
| Did any task get worse on repeated matched trials? | `compare(old, new)` | At least one task shows a directional regression after family adjustment. |
| Does the candidate behave more like a poor or a good success rate? | `decide("sprt", [], new)` | Evidence against the good-rate hypothesis. |
| Is the candidate below the tolerated difference from baseline? | `decide("paired", old, new)` | Evidence that the mean change is below the chosen boundary. |
| Can we locate a candidate success rate precisely enough to check a target? | `decide("precision", [], new)` | The requested precision was reached and the interval lies below the target. |

## Finite bank audits

The [v12.1 paper](https://github.com/dolonet/dng_math/blob/e0c160c853fdaf5af374292c3578db236d7c7444/papers/ai-regression-audit/src/ARTICLE.md) asks how many grades determine a fixed list. For a row with n attempts, let h be the number of failures required to establish a loss. In repeated mode h is the historical failure count plus the requested drop. In paired mode only previous wins enter the row, and h is the requested number of lost wins. A row with h greater than n is ineligible.

Choose `exact` for the whole loss list without a wave cap, or an exact batch policy such as `adaptive` for a fixed number of waves. Statistical prefix rules can omit losses. They report a task only after observing h failures. Their level limits the probability of at least one omission in one audit under the stated order model. Freeze the grader and trials, then allocate that risk across releases before reading grades.

| Prefix rule | How it decides whether to buy more observations |
|---|---|
| `fixed` | Divide the allowance across the original eligible roster. |
| `hochberg` | Tighten the cutoff after each physical verification. A paused task can resume. |
| `closed` | Apply closed Simes testing to scores, including those frozen at verification. |
| `cal-hochberg` | Apply Hochberg to scores transformed by their own exact boundary distribution. |
| `pooled` | At this task's raw score, add the boundary probabilities from this task and every verified task. Continue if their sum exceeds the level. |
| `cal-pooled` | Use the pooled gate on transformed scores, evaluating every distribution on that same transformed scale. |

The boundary distribution uses uniform orders with exactly h failures. For different designs, sorting raw scores and stopping after the first unsuccessful addition can miss tasks. The implementation rechecks paused tasks whenever more tasks verify. It groups equal designs and inverts each gate on attainable scores using rational arithmetic. The certificate verifier evaluates the forward gate and reconstructs the batches from the original observations. It shares the boundary distribution code with the planner. [Separate checks](paper-checks.md) compare both with the serial implementation.

### Choose the order assumption

* `independent` assumes independent uniform permutations of the rows. The default `run` without a seed draws these orders. The guarantee requires a frozen table, even when grades are produced on demand. A shared cache, changing model or response that depends on the batch can violate that model.
* `marginal` allows dependence between uniform permutations. It uses Appendix L.7 for both Hochberg and pooled variants. Fixed Bonferroni keeps its level. Closed Simes uses the harmonic divisor for arbitrary dependence.
* `marginal-grid` uses Appendix L.8 for Hochberg and pooled variants when **every eligible row has the same (n,h)**. The adjustment is selected before any grades are requested. For `closed` select `marginal` instead. A grid benchmark labels the closed Simes row with its fallback `marginal` setting. The other rows show their own correction.

This setting only selects the correction. To supply an existing order use `replay`. A fixed replay or a seeded run alone cannot establish randomization. Use `width` to cap the grades per wave for prefix rules. The high-level `orders` setting caps waves for batch policies only.

```python
from fractions import Fraction
from fewerevals import Row, effective_level, replay
from fewerevals.certificate import verify

beta = Fraction(1, 100)
rows = {name: Row(tuple(map(str, range(18))), 5) for name in "ABC"}
def read(keys):
    return {key: int(key[0] != "C") for key in keys}

for assumption, expected in [("independent", 27), ("marginal", 29),
                              ("marginal-grid", 27)]:
    options = dict(rule="hochberg", beta=beta, dependence=assumption)
    level = effective_level([(18, 5)] * 3, **options)
    result = replay(rows, read, **options)
    assert result.effective_beta == level and result.submitted == expected
    assert result.listed == ("C",) and verify(result, rows, **options)
```

In the example, the effective levels are 1/100, 1/175 and 5/534. In a high-level report, `allowance` and `effective_allowance` record the requested and applied levels. A completed prefix report records `raw_p` for each task. Look for `raw_cutoff` at report level for shared thresholds and in the task records for discrete rules. A verified task or an ineligible task needs no local cutoff. The discrete cutoffs are on the raw score scale, even for calibrated gates.

The discrete gates and finite grid support at most 200 trials per eligible task. The grid calculation supports up to 2,000 eligible tasks and 250,000 candidate breakpoints when a search is necessary. A new boundary table is computed per distinct design. Large heterogeneous rosters can take appreciable CPU time. Use ordinary `hochberg` with `marginal` or `fixed` for larger designs when omissions are allowed.

### Read the cost comparison

With independent uniform orders at a common nominal level, `pooled` buys no more grades per task than `hochberg` or `fixed` on the same input. Actual omission probabilities can differ. The result concerns grade counts. For example, on the synthetic demo at drop 15 and a 50% first-wave discount, pooling reads 1,087 grades and Hochberg reads 1,108. Both cost 835 modeled units. Compare prices, delays and acceptable losses before adopting a rule.

`sensitivity` reports `missed_orders` for audits with any omission and `missed_total` for individual omitted tasks across those audits. In `loss_profile`, each observed loss size has a count of tasks flagged by the full check, the number of task replays and the observed misses. These are counts on one bank. They provide no guarantee for a future release.

## Fixed samples

Enroll the tasks, attempts, matching keys and sample sizes before observing outcomes. Use integer success bits, with 1 for success and 0 for failure. Align versions by task and attempt ID, for example with `fewerevals.pair`. List positions below must refer to the same experimental unit in both versions. Resolve missing evidence before computing a decision. The API can check lengths and grades but cannot detect two equally long lists in the wrong order or a task missing from both.

```python
from fewerevals import compare
from fewerevals.metrics import resource_ratio

old = {"checkout": [1] * 8, "returns": [0] * 8}
new = {"checkout": [0] * 8, "returns": [1] * 8}
report = compare(old, new, k=2, alpha=0.05, bootstrap=2000, seed=7)
assert report["delta"] == 0
assert report["regressions"] == ["checkout"]
assert report["decision"] == "FAIL"
assert report["tasks"]["checkout"]["holm_regression"] == 0.015625
assert resource_ratio([1, 3], [0, 1])["ratio"] == 0.25
```

All changes are candidate minus baseline. The top-level accuracy and both reliability metrics average tasks equally. `micro_accuracy` pools individual attempts. For a task with n attempts, c successes and 1 ≤ k ≤ n, the fractions of k-subsets with at least one success and with all successes are

* `pass_at_k(n, c, k)` = 1 − C(n−c, k) / C(n, k).
* `pass_power_k(n, c, k)` = C(c, k) / C(n, k).

These estimate pass@k and pass^k without bias for independent, identically distributed attempts with a fixed success probability per task. The numerical summaries also describe any complete table. `wilson(c, n, alpha)` gives a two-sided approximate score interval at confidence 1−alpha for one Bernoulli probability. A Wilson interval is marginal and intended for one look.

For each task, `mcnemar(old, new)` counts old-only successes as losses L and new-only successes as gains G. Under independent, identically distributed matched pairs with equal marginal success probabilities, L conditional on L+G is binomial with probability 1/2. For the composite null of no decline, the conditional loss probability is at most 1/2. The inclusive upper tail at 1/2 is thus conservative. Reverse the roles for gains. Ties contribute to the observed difference (G−L)/n through n, and zero discordances give p=1. The two-sided p-value doubles the smaller tail and caps at 1.

`compare` applies Holm's step-down adjustment jointly to the two directional tails for every task. For m tasks the family contains 2m hypotheses. Holm permits dependence across tasks given valid marginal tests. Exact rational tails determine the gate before float output. A positive p-value below floating-point range displays as the smallest positive float. The separate `holm(mapping)` helper accepts any declared family of valid p-values.

* **FAIL** if any adjusted regression p-value is at most alpha.
* **PASS** only when every task shows a confirmed gain.
* **INCONCLUSIVE** otherwise, including a complete tie.

The gate is deliberately stringent. It tests direction at zero change, independently of k. Use an explicit paired margin below to study tolerated losses. Do not repeatedly inspect the fixed-sample gate, feed it adaptively stopped rows, select only formerly successful trials or choose a direction after seeing the results. Repeated attempts sharing one unmodeled source of variation may invalidate the sign model.

`bootstrap=B` enables an optional approximate percentile interval for the mean paired accuracy change. It draws B samples of whole tasks with replacement using the supplied integer seed. It assumes tasks are independent draws from a relevant population, preserves pairing and gives equal weight to each sampled task. It does not simulate fresh attempts within a task. At least two tasks are required. Small panels can yield poor or degenerate intervals. Use thousands of draws and examine stability before interpreting the endpoints. This interval never decides the gate.

`resource_ratio` compares totals from matched records in one nonnegative unit. The ratio is new/old, or null when the old total is zero. Summing per-request durations measures work, which can differ from elapsed time for parallel calls. No inferential test is attached.

## Sequential observation

Predeclare one method, risk allocation, parameters and hard cap per stream. Never retry a stopped stream to get a more favorable result.

```python
from fewerevals.sequential import Monitor, decide

replay = decide("paired", [1] * 40, [0] * 40, alpha=0.05, max_pairs=40)
assert replay["decision"] == "FAIL" and replay["pairs"] == 10
assert replay["unused"] == 30

monitor = Monitor("precision", target=0.8, precision=0.1, max_pairs=100)
for grade in [1] * 100:
    result = monitor.add(None, grade)
    if result["stop"]:
        break
assert result["pairs"] == 29 and result["decision"] == "PASS"
```

`decide(method, old, new, alpha=0.05, max_pairs=1000, **options)` replays the first stop. `unused` counts observations beyond that stop. It validates even the unused suffix. The cap counts single candidate trials in candidate-only methods and complete pairs for the paired method. An empty stream or an unfinished prefix returns INCONCLUSIVE with `stop=False`. Reaching the cap without a decision returns INCONCLUSIVE with `stop=True`. A boundary reached on the last allowed observation takes precedence. For live use, read `Monitor.report()` or append one observation with `Monitor.add(old, new)`. It rejects updates after stopping. Missing, invalid or misaligned grades raise errors.

### SPRT

Use independent candidate Bernoulli trials with a stable success probability p. Defaults are p_bad=0.7, p_good=0.9 and beta=0.05, with 0 < p_bad < p_good < 1 and both error levels in (0,1). The likelihood ratio is the probability of the observed sequence under p_good divided by its probability under p_bad.

* PASS if the ratio reaches 1/alpha. For p ≤ p_bad the chance of such a false pass is at most alpha.
* FAIL if the ratio falls to beta. For p ≥ p_good the chance of such a false failure is at most beta.

The ratio under the first null and its reciprocal under the second are nonnegative supermartingales starting at one, so Ville's inequality covers repeated looks. The interval between the two design points is an indifference region. Crossing a boundary rejects one side and does not establish that the other design point is the true rate. This test uses no historical grades.

### Paired e-process

For each matched pair let D be the candidate bit minus the baseline bit. Set 0 ≤ margin < 1 in probability units and 0 < bet < 1, defaulting to 0 and 0.5. The boundary is **−margin**. A margin of 0.02 tolerates a decline of two percentage points.

Form X = (D + margin)/(1 + margin). The two products start at one and multiply by 1 + bet·X and 1 − bet·X respectively. Each factor is nonnegative. Under a conditional mean of D at or below −margin given the past, the first product is a supermartingale. Under a conditional mean at or above −margin, the second is one. Independent matched pairs with a common mean meet the corresponding condition. PASS on the first product reaching 2/alpha, FAIL on the second. Ville's inequality and a union bound allocate alpha/2 to each direction. With zero margin, ties leave both products unchanged. A fixed bet can have low power for small changes.

Use fresh pairs or a predeclared representative sample of pairs. Filtering old grades by success, adapting the roster to observed results or conditioning on a convenient frozen historical realization can invalidate the paired model. Sampling a fixed bank without replacement need not satisfy the conditional expectation bounds.

### Precision stopping

Assume independent candidate Bernoulli trials with constant p. With s successes after n trials, the uniform beta mixture likelihood ratio at a proposed p is

    M_n(p) = 1 / [(n+1) C(n,s) p^s (1-p)^(n-s)].

Under that p this is a nonnegative test martingale for interior p, with the corresponding supermartingale bound at the endpoints. Inverting M_n(p) ≤ 1/alpha gives an anytime confidence sequence. Endpoints are found by numerical bisection with conservative outer rounding. Stop when half the interval width reaches `precision` or less, with 0 < precision < 0.5, default 0.1. The error radius is around the interval midpoint. Near 0 or 1 the sample proportion can differ from that midpoint.

When precision is reached, PASS for a lower endpoint at least `target`, FAIL for an upper endpoint strictly below target, otherwise stop INCONCLUSIVE. The default target is 0.8 and must be strictly between zero and one. The interval, midpoint and half-width remain available at the cap.

## More than one task

For `fewerevals.run` choose `mode="repeated"`, set `rule` to a monitor name, and supply the overall risk allowance as `beta`. The runner divides the allowance equally across enrolled tasks. For SPRT it uses that per-task allowance on both error directions. Each row's enrollment fixes its cap. Method-specific options go in `sequential`, for example `{"margin": 0.02, "bet": 0.2}`. A resource interruption still requires review. A failed candidate-only monitor in the runner's `regressions` field identifies failure against its rate criterion, which does not by itself establish a loss against the old model.

When using individual monitors directly, allocate each error budget across tasks yourself. For repeated releases or several designs on the same data, allocate risk across the entire family before starting. Neither the sequential monitors nor the fixed-sample gate can authorize deployment.
