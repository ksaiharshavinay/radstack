# radstack

**Column-check tools check the column. Radstack checks whether
the column still behaves normally inside each group of rows, and
names the group and column that broke.**

Radstack is a small Python package (v2.25.0) for checking each new
batch of tabular data against clean reference data. It learns what
normal looks like for each group, then flags the group whose numbers
have moved. It uses classical statistics only, no ML model and no
labelled training data.

Author: Sai Harsha Vinay Kudikala, independent researcher.
Licence: Apache-2.0. Expect rough edges; limits are listed below.

## Try it in one minute

```bash
pip install -e .
python examples/run_sample.py
```

The sample is 22,000 invented policy rows
(`examples/sample_policies.csv`, synthetic, no real data). It fits
on 12,000 reference policies in six Area segments, scores a clean
batch of 2,500 with no flags, then feeds batches where Area E's
claim rate is doubled, with no monitored column named in advance.
The alarm names Area E and ClaimNb at shifted batch 2.
This shows the mechanics at demo scale; it is not detection-rate
evidence.

## Use it on your data

No monitored column needs to be named in advance. This is the
discovery mode: find what broke, then name that column for
sharper sustained monitoring (see the insurance numbers).

```python
from radstack import LayeredDetector

det = LayeredDetector(
    partition_col="Area",     # slice column: the group-by
    window_size=10_000,       # batch size scored at a time
)
det.fit(reference_df)         # clean reference data
report = det.score(new_df)    # one new batch

report.clean                  # True if nothing flagged
report.flagged_slices         # groups flagged by any layer
report.flagged_slice_columns  # (group, column) pairs, Layer 2
for f in report.flagged_findings():
    print(f.layer, f.statistic, f.slice, f.column,
          f.value, f.p_value, f.threshold)
```

With no monitored column named, Layer 2 watches every eligible
numeric column inside each group and tests the whole
group-by-column family together, so watching more columns does
not quietly multiply false alarms. Findings name both the group
and the column. Columns left out are named in
`det.excluded_columns_` and in score warnings: ID-like columns,
constant columns, mostly-missing columns, duplicate-key columns
and non-numeric columns. Use `monitor_cols=[...]` or
`exclude_cols=[...]` to override the choice. Leave time-ordered
columns out yourself; a clock column will look like a shift.
Thin group-column combinations with too few events are excluded
and named, not guessed at. Read related columns together: a
claim-count alert with an exposure alert usually means volume
moved, not claim rate.

Naming one column still works, and is the sharper tool when you
know what you care about:

```python
det = LayeredDetector(partition_col="Area", target_col="ClaimNb",
                      window_size=10_000)
```

Three column roles, because "column" does three jobs:

1. **Slice column** (`partition_col`, e.g. `Area`): groups the rows.
   Each group is checked against its own reference.
2. **Monitored column, optional** (`target_col`, e.g. `ClaimNb`):
   the numeric column watched inside each group. Leave it out and
   every eligible numeric column is watched. The parameter keeps
   its old name for compatibility; it is not a label to predict.
3. **Batch column** (optional, `batch_col="day"` in `fit`): which
   delivery each row arrived in. It is the time axis, not checked.
   Batch-column (temporal) mode and `admit()` need a named
   monitored column in this version.

This is **slice level**, not row level and not only column level.
No flag names an individual row; a single unusual row is evidence
inside its group, never an alert by itself. A whole-column check can
pass while one group's claim rate doubles, because the overall
average moves only a little. Honest caveat: hand-written checks for
every group can catch that too, if you know every group and
threshold in advance and maintain them. Radstack learns each
group's normal from reference rows and checks all groups together
with a measured clean flag rate.

## How it checks: two layers

**Layer 1, gates (rules, no statistical guarantee).** Duplicate
rate, column-shape shift (PSI), and slice-median shift, each
against a threshold. Defaults: `duplicate_excess=0.005`,
`psi_threshold=0.25`, `median_z_threshold=10.0`.

PSI in plain words: does this column's shape still look like the
reference shape? Near 0 means unchanged; larger means moved. The
catch: with flag budgeting on (the default), 0.25 is not the
threshold a batch is compared against. At `fit`, radstack
calibrates a threshold per column, slice and frame size so the PSI
family's clean flag rate sits near its share (0.004) of the 0.02
clean budget. Every finding reports the threshold actually used.
`psi_threshold=0.25` binds directly only with budgeting off
(`budget_layer1=False`). Per-slice PSI needs at least 200 slice
rows; below support floors the result is "no evidence", never a flag.

**Layer 2, statistical (the only layer with a guarantee).**
Per-group monitored-column means and group volume, tested
together with adjusted p-values, flagged at `alpha=0.01` by
default, under the null model in
[SPEC-CURRENT.md](SPEC-CURRENT.md). With no column named, the
family is every eligible group-by-column mean plus group volume,
calibrated jointly. Thin-slice guards refuse to judge
group-columns with too few events; they are on by default when
no column is named, and opt-in when one is. In no-column mode, count-like columns are not clipped and
other columns are clipped at reference quantiles so one
extreme value cannot dominate a mean. With a column named,
the legacy clipping rule is unchanged, so count columns
should pass `slice_mean_winsorise=False`.

## Moderate shifts: accumulate over batches (opt-in)

One batch can miss a moderate shift that persists.
`AccumulationMonitor` combines p-values over consecutive batches
and alarms from batch 2 onward when the combined p-value is at
most 0.001, over a 10-batch horizon. With a named column it
accumulates per segment; with no column named it accumulates
per (segment, column) pair and alarms naming both. Defaults and
`score()` are unchanged when it is not used.

```python
from radstack import AccumulationMonitor, LayeredDetector

det = LayeredDetector(
    partition_col="Area", target_col="ClaimNb",
    window_size=10_000,
    l2_min_cal_events=30, l2_min_frame_rows=50,
    l2_min_frame_events=25, l2_max_tail_ratio=5.0,
    slice_mean_winsorise=False,   # for count targets
).fit(reference_df)

monitor = AccumulationMonitor(det)  # threshold 0.001, horizon 10
for batch_df in deliveries[:monitor.horizon]:
    result = monitor.observe(batch_df)
    if result.alarmed:
        print(result.alarm_batch, result.first_alarmed_segments)
        break
```

## What the tests showed

Held-out data it had never seen (wine, dry beans): zero false
alarms in 200 clean tries each, and planted defects caught at
93.5% or better where measurable. A strongly seasonal traffic
stream failed the clean bound; seasonal drift is a known limit.

Insurance, one public French motor portfolio, big segments and
10,000-policy batches, fresh splits, column named: clean false
alarms 1.0%; doubling, unit break and exposure break caught
100%, naming the segment. A moderate spike in one batch was
caught only 40.3%, below the bar set in advance. A sustained
+40% claim-frequency jump with accumulation was detected in
79.6% of sequences by batch 3 and 93.0% by batch 5, median 2
batches, with 0/201 clean sequences false-alarming. Log claim
amount: clean 1.5%, gross breaks 100%, moderate spike 19.9%.

Same portfolio, no column named (seven numeric columns watched,
ID column excluded automatically), fresh splits: clean
false alarms 1.34% of batches across all layers (0.55% Layer 2
only; the named-column 1.0% above is a rolling all-layer rate,
so the two are not directly comparable), 0/201 clean accumulation
sequences alarmed, a doubled claim rate in Area E was caught in
one batch 100% of the time naming Area E and ClaimNb, and no
alarm ever named the wrong group or column first. The price of
watching everything is power on moderate shifts: a sustained
+40% jump was detected by accumulation in only 48.3% of
sequences by batch 3 and 70.2% by batch 5, below the bars set
in advance and well under the named-column numbers above. So:
use no-column mode to discover what broke, then name the column
for sharper sustained monitoring.

## Limits: do not claim these

- Swap detection between similar segments: 0% on insurance data.
- Small-segment or small-region monitoring: too few events to judge.
- Reliable duplicate detection per segment: unstable across splits.
- Moderate shifts caught reliably in a single batch.
- Exposure-adjusted frequency, large-loss severity, other
  portfolios, countries, periods, or a real-stream false-alarm rate.
  Clean tests used same-period random splits of one pool.

The honest claim is narrower: big segments, big batches, gross
breaks and doublings in one batch, moderate sustained shifts over
a few batches with the column named, with a measured clean flag
rate. No-column mode adds discovery across columns at a measured
power cost on moderate shifts.

## Learn more

- [SPEC-CURRENT.md](SPEC-CURRENT.md): current design in full.
- [examples/](examples/): sample dataset and runnable example.

## Repository layout

```
src/radstack/   package: detector, accumulation, stats, types
examples/       synthetic sample data and end-to-end example
tests/          failing-first tests
SPEC-CURRENT.md current design, start here for detail
```
