# Who to call next

**Built by Fahmy Waleed** · [LinkedIn](https://www.linkedin.com/in/fahmy-waleed/) · [GitHub](https://github.com/Fahm12)

A call centre has 500 calls today and a list of thousands of clients. This ranks the list so that the 500 calls land on the people most likely to say yes, and measures what the ranking is worth against the two things a team would otherwise do: call in whatever order the list already has, and call the people who said yes last time.

The data is real: **41,188 phone contacts** from a Portuguese bank between May 2008 and November 2010, published by the UCI Machine Learning Repository as [Bank Marketing](https://archive.ics.uci.edu/dataset/222/bank+marketing). 11.3% of the contacts ended in a term deposit.

## The number

On the last fifth of the contacts, limited to clients the bank had **never spoken to before** (4,888 people, 25.1% of whom said yes):

| strategy | half the conversions need | 80% of the conversions need | ROC AUC |
| --- | --- | --- | --- |
| call in list order | 48% of the calls | 80% | 0.512 |
| call the ones who said yes last time | 70% | 88% | 0.500 |
| **this model** | **31% of the calls** | **54%** | **0.701** |

Read it as: to get half of the sales that were available in that period, the model needs 31 of every 100 calls instead of 48. Roughly a third fewer calls for the same result. `python -m src.pipeline` reproduces the table.

On the whole last fifth, including people the bank had contacted before, the model gets half the conversions in **27%** of the calls against **49%** for calling in list order (AUC 0.748).

And on a random fifth of the data, which is the split most portfolios would use, it gets half the conversions in **12%** of the calls (AUC 0.785). That number is real and it is also flattering, because a random split lets the model learn from contacts that happened after the ones it is scored on. It is in the repo so the difference between the two splits is visible instead of hidden.

## Two traps in this dataset

**1. The `duration` column.** It is the length of the call, so it is known only after the call, and it nearly determines the outcome. Keep it and the same model goes from AUC 0.797 to **0.952** on a random split, and from 0.601 to 0.787 on the time split. Every headline number here is without it. This is the single most common way a model like this gets published with a number nobody can use.

**2. There is no date column.** Only a month name, but the file is ordered by contact date, so the holdout is the last fifth in file order. That holdout turns out to be a different world: the share of clients the bank had contacted before goes from 7% to 41%, and the three-month interest rate falls from 5.0% to 0.6%. Which produces a third finding:

**A gradient-boosted model collapses out of regime, a logistic regression does not.** On the same time split, boosting scores AUC 0.601 (0.494 on the cold list, which is a coin flip), while logistic holds at 0.748 (0.701 cold). Trees split on absolute thresholds like the interest rate and the employment index; when those move, the splits point at the wrong people. The linear model carries a direction rather than a threshold, so it degrades gracefully. Both are in the repo, and the weaker one is the more interesting result.

## What this is and what it is not

It is **response targeting**: rank by the probability of saying yes, then take the top N. It is not uplift modelling, which needs a randomized treatment arm, some clients called and some deliberately not, to separate "would have bought anyway" from "bought because we called". This dataset has no control group: every row is someone the bank called. Calling it uplift would be the kind of claim that sounds better and means less.

Two more limits worth stating: one bank, one country, 2008 to 2010, so the numbers describe that period and not the reader's; and the campaign has no cost data, so the result is expressed in calls saved rather than money, which is the one unit that needs no assumption.

## Reproduce

```bash
pip install pandas scikit-learn
python -m src.fetch      # downloads the data (not redistributed here)
python -m src.pipeline   # writes reports/metrics.json and docs/data.json
python -m pytest -q
```

The dataset is public under CC BY 4.0 and is not copied into this repo; `src/fetch.py` downloads it from UCI and checks its SHA-256 against the value recorded in `data/manifest.json`.

Demo: https://fahm12.github.io/bank-call-list/ — the capture curves for the three views, with a slider for the number of calls.
