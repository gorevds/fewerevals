# Plan an audit before paying for it

`fewerevals plan` reads old results only. It answers two questions before the first new grade is bought.

- How many grades, orders and how much money would each rule need?
- How often would the chosen `--drop` list a task although nothing changed?

```sh
fewerevals plan old.csv --drop 9 --first-rate 0.5
```

The file needs `task`, `id` and `old`. New grades in the file are ignored. No model is called.

## Example

This bank has 20 tasks with 50 attempts each. The tasks failed 0 to 4 times before.

```python
import csv

with open("old.csv", "w", newline="") as file:
    out = csv.writer(file)
    out.writerow(["task", "id", "old"])
    for t in range(20):
        for i in range(50):
            out.writerow([f"task-{t + 1:02d}", i + 1, int(i >= t % 5)])
```

```
20 tasks, 1,000 eligible grades. Forecast for unchanged success rates:
rule      grades    range  price saved  orders  may miss a loss
exact        848  835-864         -48%     8.1               no
adaptive     871  862-883          11%     2.5               no
one-look     759  734-788          20%     2.6              yes
hochberg     542  472-643          14%     8.2              yes
pooled       524  423-632          17%     8.2              yes
At drop 9 chance alone lists a task in 13.3% of audits.
Drop 11 is the smallest that keeps this within 5%.
```

Here the first order costs half price. `exact` reads few grades but sends most of them later at full price, so it costs more than reading everything in one discounted order. Without a discount the table shows the share of grades saved.

## Choose the drop

A count can fall by chance. In this example some task loses at least five successes in 78% of audits with unchanged rates, and at least one in practically all of them. An exact rule reports such a loss correctly, since it describes the grades on the bank. It does not show that the model became worse. `fewerevals run` adds this chance to the summary of a failed audit if it exceeds 5%. The JSON report lists the chance for each drop up to the first one within `--target`.

With `--rule guard` or `--rule dual` the chance also covers a first failure of a previously perfect task. No drop can lower that part, so the forecast may name no suitable drop.

A larger drop gives fewer false alarms and overlooks larger real losses. Decide which loss matters before reading new grades. More attempts per task reduce chance variation relative to the number of attempts.

## What is assumed

- Every task keeps its failure rate. The rate is unknown, so it has a uniform prior updated on the old results. This is also the default forecast of the `adaptive` planner.
- Attempts are independent given the rate. Shared causes, such as an outage, make simultaneous losses more likely than the forecast says.
- In `paired` mode only previous successes count. The forecast then starts from no failures among them, so even a perfect task has a noticeable chance of a new failure.
- The chance of a false alarm is calculated exactly for reading every eligible grade. Grades, orders and prices are averages over `--repeats` simulated audits. Their range shows the lowest and highest simulated count.

A real loss usually resolves earlier or later than the forecast. Use `--max-calls` to bound a live run.

Calculating plans for many different tasks of 100 to 200 attempts can take a few minutes. Choose fewer rules with `--rule` to shorten it. Further simulated audits add little time. For tasks of more than 200 attempts the default rules are `exact`, `minimax` and `hochberg`.

From Python call `fewerevals.plan(cases, drop=9)`. It returns the same report as a dictionary.
