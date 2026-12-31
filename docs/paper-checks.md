# Compare the batch engine with the v12.1 serial audit

The [optional checker](../benchmarks/verify_paper.py) uses a local copy of
[Least-cost certificates for AI regression audits, v12.1](https://github.com/dolonet/dng_math/tree/e0c160c853fdaf5af374292c3578db236d7c7444/papers/ai-regression-audit).
Access to the draft is required. From the FewerEvals source root, point
`PAPER` at the trusted paper directory containing `checks/online.py`.

```sh
PAPER=/path/to/dng_math/papers/ai-regression-audit
python3 -IB benchmarks/verify_paper.py "$PAPER"
python3 -IB benchmarks/verify_paper.py "$PAPER" --banks --certificates
```

The script runs offline with the Python standard library. It checks SHA-256
digests after normalizing CRLF to LF before executing the serial audit or
reading the optional bank counts. It imports the product from this checkout.

Each comparison runs `core.replay` and checks the reported list, every row's
prefix length and the effective level against the serial implementation.
It also checks actual requests for skipped or duplicate slots and enforces
the batch width in grades. The optional `--certificates` flag runs the
product's certificate verifier against the recorded callback responses
and original audit settings for every report. It works with or without
`--banks`. The six shared rules are `exact`, `fixed`,
`hochberg`, `cal-hochberg`, `pooled` and `cal-pooled`. The last four also
exercise `marginal` and, on common designs, `marginal-grid`.

| Cases | Batch replays |
|---|---:|
| All binary outcomes and thresholds for lengths 2 and 3, at three levels | 17,280 |
| Two identical designs of length 3, all outcomes and common thresholds | 8,064 |
| Four endings from Table 1 | 168 |
| Section 4.2 in both row orders, at 0.1 and ±10⁻³⁰ around it | 180 |
| All 40 coupled failure ranks in Appendix J.6 | 1,680 |
| All 2,048 outcomes for designs (3,1), (4,2) and (4,3) | 12,288 |
| **Default total** | **39,660** |
| **Total with the three optional banks** | **39,696** |

The first five groups use widths 1, 3 and unlimited. The three-row exhaustive
case uses independent mode with unlimited width. In the coupled example
at a 5% nominal level, each of the four adaptive rules omits at least one loss in
3 of 40 orders when assuming independence and 0 of 40 with the marginal
correction. This is a counterexample to ignoring dependence.

`--banks` builds one synthetic order per bank from the counts in
`reproduction/groups.csv` using seed 712. The three banks have 607, 607 and
627 rows of 50 trials. Each runs in independent mode at 0.05% with widths
64 and unlimited. These finite checks establish agreement on the tested
inputs. They do not reconstruct historical orders, estimate deployment
savings or prove risk control for a live system.
