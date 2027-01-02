# Least-cost certificates for AI regression audits

Dmitrii Gorev’s paper studies how many evaluations an auditor must buy to reproduce a given list of regressions. Reproducing a statistical decision exactly can still miss a real loss. See [the decision rules](statistics.md#finite-bank-audits) and the [interactive example](https://fewerevals.gorev.space/?lang=en).

## Run the synthetic example

From a FewerEvals checkout, run `python3 start.py demo --paper --html comparison.html`. This example needs neither the paper files nor a provider account.

## Compare the batch engine with the serial audit

The [optional checker](../benchmarks/verify_paper.py) uses the paper’s ancillary files. Set `PAPER` to the extracted `anc` directory containing `checks/online.py` and `reproduction/groups.csv`. The checker accepts manuscript versions 12.2, 12.3 and 13.0. The calculations are identical. Version 13.0 renames Appendices J and L to A and B, which changed four comments in `online.py`.

```sh
PAPER=/path/to/anc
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
| All 40 coupled failure ranks in Appendix A.6 | 1,680 |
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

## Reproduce the paper’s pinned comparison

The additional script in the paper’s ancillary files targets [v2.0.0rc3](https://github.com/gorevds/fewerevals/tree/77c28def5b401708ba0e869965a6542084d8ca93). Keep that checkout separate from the current library. With `PAPER` set as above, run these commands from a directory where `fewerevals-rc3` does not yet exist.

```sh
git clone --branch v2.0.0rc3 --depth 1 https://github.com/gorevds/fewerevals.git fewerevals-rc3
python3 -IB "$PAPER/reproduction/compare_product.py" "$PWD/fewerevals-rc3"
```
