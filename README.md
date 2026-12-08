# radstack

**In plain terms:** radstack watches a dataset for signs that the data itself has gone wrong — a column quietly changing units, values swapped between groups, a slice of the data drifting away from how it used to behave, duplicates creeping in. What makes it different from most data-quality tools is that it is built around a *budget for false alarms*: it is calibrated so that clean data stays quiet at a rate you choose in advance, instead of crying wolf until people stop listening.

It uses classical statistics only — deterministic rule gates plus split-conformal slice monitoring with rolling calibration. There are no machine-learning models inside: no training, no embeddings, no black box. Every alert can be traced to a named check, a measured value, and a threshold or a p-value.

Among open-source data-quality libraries, radstack is — to our knowledge — the first to pair zero-ML, reference-window classical statistics and slice-and-column fault attribution with explicit, publicly benchmarked false-alarm rates (including documented failure modes) on held-out datasets.

## Install

Requires Python 3.10+ and depends only on `numpy` and `pandas`.

```bash
git clone https://github.com/ksaiharshavinay/radstack.git
cd radstack
pip install .
```

For development (adds `pytest`):

```bash
pip install -e ".[dev]"
python -m pytest
```

## Quickstart

You give radstack a reference dataset (data you trust), tell it which column splits the data into slices and which column to watch, then score new data against it:

```python
import pandas as pd
from radstack import LayeredDetector

reference = pd.read_csv("reference.csv")   # data you trust
new_batch = pd.read_csv("new_batch.csv")   # data you want checked

detector = LayeredDetector(partition_col="region", target_col="amount")
detector.fit(reference)

report = detector.score(new_batch)
print(report.any_flag)          # True if anything fired
print(report.flagged_slices)    # which slices were flagged
for finding in report.findings:
    if finding.flagged:
        print(finding.layer, finding.statistic, finding.slice,
              finding.column, finding.value, finding.p_value)
```

`fit()` calibrates both layers on the reference. `score()` returns a `ScoreReport` whose `findings` list carries one entry per check: which layer fired (`"gates"` or `"statistical"`), which statistic (`duplicate_rate`, `psi`, `slice_median`, `slice_mean`, `slice_volume`), the slice and column it concerns, the measured value, and — for the statistical layer — a max-T adjusted p-value.

There is also a batch-replay mode for time-ordered data, exposed both as a library API (`radstack.backtest.replay`) and as a command line tool:

```bash
python -m radstack.cli backtest history.csv --partition-col region --target-col amount
```

See `SPEC-CURRENT.md` for the full design: what each layer guarantees, how the alert budget is calibrated, and the reasoning behind the defaults.

## What it does

- **Layer 1 — deterministic gates.** Rule-style checks with explicit thresholds: distribution shift (PSI), slice median shifts, and duplicate-rate excess, including constant-column behaviour. These carry no statistical guarantee; they are priced into the overall alert budget.
- **Layer 2 — statistical monitoring.** Split-conformal slice monitoring over slice means and slice volumes, with rolling calibration and family-wise (max-T) adjusted p-values. This is the layer with the alpha guarantee, and the reason the clean-alert rate can be budgeted in advance.
- **Temporal mode.** When the reference carries a batch (time) column, Layer 2 can monitor a stream batch by batch, with admission screening so that anomalous batches do not silently become the new baseline.
- **Localisation.** Findings name the slice and column responsible, and swap-pair annotations can identify two slices whose values appear to have been exchanged.

## What it does not do

- It does not prove data is correct. A quiet report means "nothing measured deviated beyond the calibrated budget", not "this data is right".
- It does not reconcile two copies of the same data (that is what balancing/reconciliation controls are for — a different, complementary layer).
- It cannot see defects that leave every monitored distribution unchanged, and slices smaller than the minimum support sizes (by default 50–100 rows, depending on the check) cannot carry slice-level findings.
- It does not fix data. It reports; remediation is your pipeline's job.

## What the clean-alert budget is measured over

The budget is a **per-batch** rate (per scored frame, in single-dataset mode): a batch counts as one clean alert if *any* finding from either layer fires on it. It is not a per-check or per-slice rate, so running more checks does not silently multiply the false-alarm rate. Within a batch, the statistical layer's p-values are max-T adjusted across its whole family of slice statistics, and the gates' thresholds are calibrated at fit time so that each gate family's any-fire rate sits at its share of the budget. Every clean rate quoted below is this same quantity: the fraction of clean scored batches (or frames) on which anything fired.

## How well does it work? (honest evaluation summary)

The claims below are stated at exactly the strength of the measurements behind them. The detector's shipped defaults were frozen before each evaluation; nothing was tuned on the evaluation data.

**Single datasets (frame mode)** — evaluated on two public datasets the system had never been developed or tested on (UCI Wine Quality and UCI Dry Bean): the clean false-alarm rate was **0.000** on both (bound: 0.05), and injected standard defects (value shifts, slice swaps, unit changes, duplicates, secondary-column shifts) were caught at or near 100% — on Dry Bean, all five defect types at 1.000; on Wine Quality, all testable types at 0.935–1.000 (one swap cell was not testable: the two wine groups are too similar for that swap to change the target measurably).

**Time-ordered streams (temporal mode)** — judged under a three-window rule: a stream passes only if, across at least three independent windows, the median clean-alert rate is at most 0.10 and no single window exceeds 0.20. On the unseen UCI Appliances Energy Prediction stream, radstack **passed**: window clean rates 0.000 / 0.065 / 0.000 (one window is small, so that margin is thin).

**Known limits — please read these:**

- **Strongly seasonal streams can exceed the alert budget.** On UCI Household Electric Power Consumption, the clean-alert rate across windows ranged from **0.13 to 0.62** — well above the 0.10 budget. On the unseen UCI Metro Interstate Traffic Volume stream it **failed** the three-window rule outright, with window rates of **0.18 to 0.79**. The pattern in both cases is seasonal drift against an early reference period. The temporal claim is therefore scoped: **short-window, mildly seasonal streams**. Do not rely on the alert budget for strongly seasonal data.
- Detection evidence for the temporal mode is thinner than for frame mode: the unit-change defect was caught in every window of both unseen streams, but smaller defects are only caught when the affected slice is large enough to carry the statistic.
- These are point estimates from a small number of public datasets, not guarantees about your data. Run the backtest on your own history before trusting the budget in production.

## Licence

Apache License 2.0 — see `LICENSE`. Copyright 2026 Sai Harsha Vinay Kudikala.
