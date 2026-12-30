# Which comparison answers the release question?

| Need | Existing tool used in the replay | FewerEvals option | What remains separate |
|---|---|---|---|
| A task's rate against two design points | [AgentAssay](https://github.com/qualixar/agentassay) SPRTRunner | `sprt`, optional direct runner, perturbations and trace summaries | Full agent instrumentation, environment simulation and long-running experiment storage |
| Consistency over repeated attempts | [Reliagate](https://pypi.org/project/reliagate/) gate, pass@k and pass^k | `compare`, `guard`, `dual`, direct native gate | A population change in the share of perfect tasks and the list of individual losses are different decisions |
| Early aggregate signal on paired tasks | [Pinbench](https://github.com/digitalinnovator/pinbench) sequential paired statistic | Native adapter or per-task `paired` monitor | Native pooling and grouping, beta allocation and stopping rules differ |
| Estimate model performance under a fitted model | [OptStop](https://github.com/UKGovernmentBEIS/optstop) post-hoc pruning | Optional native adapter, precision monitor and exact count policies | A Bayesian posterior and an exact list of threshold crossings answer different questions |
| Store, review and publish experiments | LangSmith, Braintrust, Inspect AI | Read or convert local runs, fetch supported experiments, send aggregate summaries explicitly | Continue using the platform for hosting, collaboration, permissions and traces |
| Run a provider with assertions | Promptfoo | Import a completed column or request a grade as needed | Promptfoo manages provider semantics, assertion plugins and their billing |

## Running the native comparisons

Use a separate environment for each dependency family. From the extracted kit `python -m pip install '.[comparison]'` installs the AgentAssay and Reliagate extras. Install the upstream Pinbench and OptStop versions independently from the recorded revisions if needed. The core imports each only when requested. All native comparisons require complete grades. The command accepts a combined JSON, JSONL or CSV and an optional trusted JSON settings file with arguments for the selected wrapper.

```sh
fewerevals rival reliagate grades.csv
fewerevals rival agentassay grades.csv
fewerevals rival pinbench grades.csv
fewerevals rival optstop grades.csv --settings optstop-settings.json
```

An example settings file for the limited OptStop integration check follows.

```json
{"params": {"draws": 100, "tune": 100}, "processing_order": "epoch_interleaved", "reanalysis_interval": 120}
```

The first two commands use 0/1/2 for PASS/FAIL/INCONCLUSIVE. Pinbench and OptStop here produce diagnostics. Their exit code 0 only records successful command execution. Pinbench requires the same attempt IDs across tasks. Arrange those waves in fixed insertion order. OptStop uses one group and balanced per-task counts. Within each task the input sequence sets the epochs. OptStop can use substantial local CPU and memory. Inspect diagnostics before interpreting inference.

## What was observed

[Matched experiments](comparison.md) used the same five synthetic scenarios and 20 further permutations each. The two SPRT implementations agreed on the reference paths. Their boundaries can differ. The pass metrics and McNemar p-values agreed for identical task indicators. A Reliagate PASS on the localized example coexisted with two large within-task declines. In the widespread example, eight perfect tasks each lost one success, triggering Reliagate but falling below the 15-loss threshold. [Guard and Dual](improvements.md) implement both criteria individually. Those are deterministic operational checks, without a population significance claim.

The separate [small adapter check](../benchmarks/optional.py) contains 12 synthetic tasks of 20 attempts. Run `python benchmarks/optional.py pinbench` or `python benchmarks/optional.py optstop` with FewerEvals installed. The [native Pinbench signal](../benchmarks/results/pinbench.json) occurred at 36 paired observations with a peak e-value of 31.875. Adaptive exact classification of five tasks with a drop of at least six took 183 candidate grades out of 240 at a half-price first wave. The [short OptStop run](../benchmarks/results/optstop.json) returned 240 observations. Several parameters had low effective sample size, so this run verifies interoperability only. The three outputs have different objectives. None of these experiments estimates a production saving.

For model or prompt perturbations use `fewerevals.evaluate.variants(cases, candidate, {"caps": str.upper}, max_calls=100)` only where the transformation should preserve the reference. For tool sequences supply ordered dictionaries such as `[{"tool":"search"},{"tool":"read","error":True}]` to `trace_profile` using Python booleans. It summarizes steps, tool counts, errors, transitions and immediately repeated tools.
