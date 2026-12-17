# radstack

**Give radstack one group column. It checks each group in a new
batch against reference data and names the group that broke.**

No monitored column needs to be named. Radstack watches the
eligible numeric columns inside each group itself, so an alert
names both the group and the number that moved, for example
Area E and ClaimNb.

Radstack is a small Python package (v2.26.0). It learns what
normal looks like for each group from clean reference data, then
flags the group whose numbers have moved in a new batch. It uses
classical statistics only, no ML model and no labelled training
data.

Author: Sai Harsha Vinay Kudikala, independent researcher.
Licence: Apache-2.0. Limits are listed below.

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
Demo scale only; not detection-rate evidence.

## Use it on your data

You give one thing: the group column, for example Area, region
or plan. This is the discovery mode: find which group broke and
which number moved, then name that number for sharper sustained
monitoring (see the insurance numbers).

```python
from radstack import LayeredDetector

det = LayeredDetector(
    partition_col="Area",     # group column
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
and named, not guessed at. A claim-count alert with an exposure alert usually means volume
moved, not claim rate.

Naming one column still works, and is the sharper tool when you
know what you care about:

```python
det = LayeredDetector(partition_col="Area", target_col="ClaimNb",
                      window_size=10_000)
```

What you give it:

- **Group column** (`partition_col`, e.g. `Area`): required. Each
  group is checked against its own reference.
- **Monitored column** (`target_col`, e.g. `ClaimNb`): optional.
  Leave it out and every eligible numeric column inside each
  group is watched. The parameter keeps its old name for
  compatibility; it is not a label to predict.
- **Batch column** (`batch_col="day"` in `fit`): optional, which
  delivery each row arrived in. Batch-column (temporal) mode and
  `admit()` need a named monitored column in this version.

Alerts are at **group level**. No flag names an individual row;
one unusual row is evidence inside its group, never an alert by
itself. One group's claim rate can double while the overall
average moves only a little, so the group is the unit that
matters. Hand-written checks for every group can catch that too,
if you know every group and threshold in advance and maintain
them; radstack learns each group's normal from reference rows
and checks all groups together with a measured clean flag rate.

## How it checks: two layers

**Layer 1, gates (rules, no statistical guarantee).** Duplicate
rate, column-shape shift (PSI), and slice-median shift, each
against a threshold. Defaults: `duplicate_excess=0.005`,
`psi_threshold=0.25`, `median_z_threshold=10.0`.

PSI in plain words: does this number's shape inside the group
still look like the reference shape? Near 0 means unchanged. The
catch: with flag budgeting on (the default), 0.25 is not the
threshold a batch is compared against. At `fit`, radstack
calibrates a threshold per column, slice and frame size so the PSI
family's clean flag rate sits near its share (0.004) of the 0.02
clean budget. Every finding reports the threshold actually used.
`psi_threshold=0.25` binds directly only with budgeting off
(`budget_layer1=False`). Per-slice PSI needs at least 200 slice
rows; below support floors the result is "no evidence", never a flag.

**Layer 2, statistical (the only layer with a guarantee).**
Each group's watched-number means and group volume, tested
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

### Problems that start in the middle: p-CUSUM (opt-in, v2.26)

Fisher accumulation mixes clean early batches with bad later
batches, so a problem that starts in the middle can be diluted.
The opt-in p-CUSUM rule gives recent batches more weight: bad
batches build evidence, clean batches let it decay. In the
tests below it caught more mid-start problems than a cumulative
Fisher rule calibrated on the same clean sequences, but the
pre-set verdict was not a blanket win: on taxi data it helped
only with no column named, and with the column named the verdict
was no help, because it was much slower when the problem was
there from batch 1. That early delay is the price, and it lasts
more than two batches: by batch 2 it trailed badly on both
datasets (taxi named 55/160 against 120/160; insurance 213/288
named and 171/288 no-column against 253/288 and 226/288), was
still behind at batch 3, and on taxi with the column named was
still behind at batch 5 (137/160 against 153/160), tying only
by batch 10. Gross breaks are unaffected: doubling was caught
by batch 2 in every sequence on both datasets. There is no
shipped threshold. You must calibrate it on clean batch
sequences from your own stream, with the same fit configuration,
batch size and group family you will monitor. Matching those is
your job; the tool does not check fit or family, and a family
change silently invalidates the threshold.

```python
from radstack import AccumulationMonitor, calibrate_cusum_threshold

# clean_p_sequences: a list of clean sequences, each exactly
# horizon batches long; each batch is a {group: p_value} dict
# (keys are (group, column) tuples with no column named) or a
# ScoreReport, from clean deliveries only.
cal = calibrate_cusum_threshold(clean_p_sequences,
                                clean_budget=0.01, horizon=10)
monitor = AccumulationMonitor(det, rule="p_cusum",
                              cusum_calibration=cal, horizon=10)
for batch_df in deliveries[:monitor.horizon]:
    result = monitor.observe(batch_df)
    if result.alarmed:
        print(result.alarm_batch, result.first_alarmed_segments)
        break
```

Calibration size, honestly: 100 sequences at the default 1%
clean budget is a code-enforced minimum, not a validated size,
and the budget is not a guaranteed false-alarm rate (the
calibration records an out-of-sample bound of about 2% at that
minimum). The passing tests below used 600 clean sequences
(insurance) and 384 (taxi), resampled across many fits; an
earlier insurance round with 200 sequences failed its clean
bar (15/288 false alarms against a 3% bar, verdict no help).
Building hundreds of clean 10-batch sequences from a real
stream may not be possible, and that case is unmeasured.
Default Fisher accumulation is unchanged when p-CUSUM is not
used. Do not copy a threshold from another dataset; a copied
threshold has no measured false-alarm rate on your stream, and
a self-calibrated one has only the bound above, not a promise.
A persistent mild shift whose typical p-value stays above
about 0.37 loses evidence each batch and may never alarm;
two-sided p-values can alarm on direction flips; a group that
goes missing and returns can alarm on stale evidence.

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

p-CUSUM, measured against a cumulative Fisher rule calibrated
on the same clean sequences (not the shipped 0.001 default;
that calibrated comparator is not part of the package, and
there is no claim about speed against the shipped default,
whose clean rate was lower: 0/288 insurance and 0/160 taxi).
Realised strictness of the two rules was not proven equal.
Sequences are clustered in a small number of fits (12
insurance, 10 taxi), so counts are not independent tries, and
clean counts are point estimates, not demonstrated rates.
Insurance portfolio as above, mid-start +40% claim-frequency
jumps starting at batch 4 or 7, caught by batch 10 naming the
right group: 570/576 with the column named and 553/576 with no
column named, against 507/576 and 429/576 for cumulative
Fisher; the gain was concentrated in the batch-7 starts.
Clean false alarms, p-CUSUM against cumulative Fisher: 2/288
against 1/288 named, 1/288 against 2/288 no-column. Sustained
+40% from batch 1 tied by batch 5 (287/288 named, 280/288
no-column; the named tie is at the ceiling), after trailing at
batches 2 and 3 as above. This round followed the failed
200-sequence round; per-mode bars were set after that round,
so only these fresh fits are confirmatory.
NYC yellow taxi data (January 2024, payment-type groups, the
largest group is about 78% of rows, 2,500-row batches), bars
fixed before the run: mid-start +6% tip-amount shifts starting
at batch 4 or 7, caught by batch 10, 283/320 named and 242/320
no-column, against 222/320 and 122/320; clean false alarms
0/160 against 0/160 named and 2/160 against 0/160 no-column
(both in one fit; cluster upper bound 3.75%, above the 3%
point-estimate bar). With the column named, p-CUSUM missed the
pre-set sustained-shift bar (137/160 by batch 5 against
153/160, tied 160/160 by batch 10), so the pre-set verdict in
that mode was no help; with no column named it passed every
bar, verdict help. Overall: helps auto (no-column) mode only
on taxi, both modes on insurance in the second round. On taxi
no-column, p-CUSUM also raised 5 wrong-group first alarms on
shifted data where the comparators raised none. Both tests
used same-period random splits and injected shifts in one big
group each; real-stream false-alarm rates are unmeasured.

## Limits: do not claim these

- Swap detection between similar segments: 0% on insurance data.
- Small-segment or small-region monitoring: too few events to judge.
- Reliable duplicate detection per segment: unstable across splits.
- Moderate shifts caught reliably in a single batch.
- Exposure-adjusted frequency, large-loss severity, other
  portfolios, countries, periods, or a real-stream false-alarm rate.
  Clean tests used same-period random splits of one pool.
- p-CUSUM beyond its measured ceiling: two datasets, one big
  injected group each, horizon 10, calibrated thresholds. Not
  small segments, swap, duplicates, severity, temporal mode,
  longer horizons, a copied threshold, or faster detection
  than the shipped Fisher default. Mild persistent shifts may
  never alarm (see above).

The honest claim is narrower: big segments, big batches, gross
breaks and doublings in one batch, moderate sustained shifts over
a few batches with the column named, with a measured clean flag
rate. No-column mode adds discovery across columns at a measured
power cost on moderate shifts. p-CUSUM adds mid-start detection
against a calibrated cumulative Fisher comparator, at an
early-batch delay cost, with calibration on your own clean
sequences required; on taxi data that trade only passed its
pre-set bars with no column named.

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
