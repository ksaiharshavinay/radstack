# radstack — layered data-quality anomaly detection

**v2.24.0.** A small Python package for monitoring incoming tabular data
deliveries ("frames") against a clean reference, built around one idea
the hard way: *every detection statistic has a defect class it is blind
to by construction, so a monitoring stack has to be layered, and each
layer has to be honest about what it promises.*

Author: Sai Harsha Vinay Kudikala, independent researcher.
License: Apache-2.0. Status: v2.24.0, published for others to use and
extend; expect rough edges (see "What still fails" in EVAL.md and its
successors through EVAL-V41.md, LOOP2-SUMMARY.md,
LOOP3-LOG.md, LOOP4-LOG.md, LOOP5-LOG.md, LOOP6-LOG.md
and LOOP7-LOG.md and LOOP8-LOG.md).
**v2.22.0: an owner decision recorded, no
code change, defaults unchanged.** The owner
disposed of the EVAL-V41 §8 proposal by
changing the bound's terms (A53): the
≤ 0.10 calendar clean-rate bound is now a
three-window rule — a stream passes only
if, across at least 3 independent windows,
the median combined clean rate is ≤ 0.10
and no single window exceeds 0.20; fewer
than 3 windows is provisional, not passed.
Power has four windows (2008: 0.1279;
2007: 0.2518, 2009: 0.6159, 2010: 0.5141,
pooled) — median ≈ 0.383, three windows
over the ceiling — so Power fails under
the new terms too and D1 stays closed as
a documented known limit, its statement
now the measured range (0.1279 on the
2008 window; 0.25–0.62 pooled held-out).
The §8 PROPOSED statement is disposed of,
not left dangling. Bike, Air and Retail
were each measured on one window, so
their clean-rate verdicts are provisional
under A53 until each has 3 windows.
**v2.21.0: probes only, no code change,
defaults unchanged.** Loop 8 (one round) took
D1 alone under A52: the Fable design call's
PROBE-ONLY verdict executed — lever L (confirm
zero-price constant-key steps before flagging)
audited clean on the development record (P-A)
and refuted on held-out Power years (P-B:
2007/2009/2010 flag 0.25–0.62 pooled without
L, 0.13–0.58 under L, against the ≤ 0.10
bound). D1 stays closed as a documented known
limit; a revised limit statement carrying the
held-out range is proposed for owner
ratification (EVAL-V41 §8). Earlier:
**v2.20.0: a measurement, no code change,
defaults unchanged.** Loop 7 (one round) took
D3 alone: a Fable design call returned a
reasoned unclosability verdict for A49's
clauses as committed, and A51 re-specified
the demo and calendar clauses around an
own-key predicate (a catch counts only on
the defect's own slice and column, against
a leave-one-out control), unscored D-A as a
documented detection limit, and added a
start-up placement clause. Measured at
COMP15 (= COMP14's configuration): the four
scoreable defects are caught warm and at
the first scored batch, the calendar
containment holds on every stream, and the
battery matches v2.19 — D3 is closed under
A51, RATIFIED by the owner 2026-12-07
(EVAL-V40.md); the record also keeps the
closure's limits (the scored clauses do
not distinguish COMP15 from COMP4, and the
predicate scores one genuinely-detected
defect unsupported). **v2.19.0: a measurement, no code change,
defaults unchanged.** Loop 6 round 2 measured
the fit-window curve — the COMP4 construction
replayed with 10, 20 and 30 fit batches on all
four calendar streams — and closed D1. Power,
the problem stream, gets monotonically worse
with a longer window (0.1279 → 0.1420 →
0.1908; on matched records its temporal-family
flags rise 1 → 14 → 20 while its gates flags
halve), and the longer windows cost catches
(Bike loses all three target-slice catches;
Retail loses D-D at 30). Under the owner's
committed rule, D1 is closed as a documented
known limit for the joint window lever
(EVAL-V39.md); the shipped default window
stays 10. **v2.18.0: a defect repair and an evaluated
candidate composition, defaults unchanged.** Loop 6
round 1 repaired the start-up buffer's in-window
clock (buffered batches were scored against the
null extrapolated to the window's first day; they
now consume their time index as they are buffered)
and evaluated COMP14 — the owner's no-judgement
candidate: COMP13's configuration with no start-up
buffer, no excision, no judgement. COMP14
reproduces COMP13 on every compared cell, but the
committed close-out criteria fail: the demo scores
2/5 under the owner's honest counting (a catch
counts only on the defect's own key; two of the
amendment's named keys do not exist — see the
erratum at SPEC A49), and Bike's D-E catch is lost
to the episode hold, a Loop 5 cost this round's
clause was the first to score. D3 stays open
(EVAL-V38.md). **v2.17.0: three
experimental switches and a threshold parameter,
defaults unchanged.** Loop 5 round 2 rebuilt the
e-detector tripwire per Fable's P2 design, in two
stages. Stage 1 (hold on silent crossings; the
Bonferroni factor dropped after the p-values were
verified max-T adjusted in code) measured worse
on the extended stream (15 alerts vs COMP8's 11;
the ablation assigns the costs). Stage 2, after
the owner's decisions landed: the episode hold
(offending keys stay out of control until
admission re-baselines them; episode durations
tracked and reported) and c = 36 at the accepted
0.05 level. At COMP12/COMP13 the extended stream
meets the committed tripwire bound for the first
time — 6 alerts of 81, the January burst counted
as one 10-day episode — and D2 is resolved there
under the approved onset counting (EVAL-V37.md).
**v2.16.0: one
experimental switch, defaults unchanged.** Loop 5
round 1 built Fable's retrospective start-up
re-anchor (live admission; one Pettitt-priced
step decision at window end) and evaluated it at
COMP10: negative as a D3 fix — it fires on the
TLC fit-window step and removes the stale-anchor
artefact (demo clean flags eliminated, extended
rate cut twentyfold), but the demo clause fails
(the "catch" it removes is the artefact probe 1
exposed) and the ramp clause fails outright.
Three probes landed with it: the demo D-A catch
is a clean-stream volume artefact; the Power
mass-split gate is a NO-GO (0 of 17 clear);
weekday-matched references ceiling at 1 of 28
findings. D3 stays open (EVAL-V36.md). **v2.15.0: one
experimental switch, defaults unchanged.** Loop 4
round 5 gated a changepoint judgement for the
start-up buffer on a no-excision control (which
proved the CUSUM excision caused the cold-start
losses), built it, and evaluated it at COMP9:
negative — the demo's catch is still lost and
the ramp cell overshoots, though Bike keeps its
catch. D3 stays open (EVAL-V35.md). **v2.14.0: a
defect fix, defaults unchanged.** Loop 4 round 4
fixed the start-up buffer's clock defect (excised
batches consumed no time index; the series clock
lagged by the excision count for the whole
stream). The fix recovered Bike's cold-start
catch, but the demo's catch is still lost and the
slow-ramp cell still inverts — D3 is not
resolved, and a changepoint judgement is round
5's build (EVAL-V34.md). **v2.13.0: one
experimental switch, defaults unchanged.** Loop 4
round 3 built the e-detector — a Shiryaev–Roberts
evidence accumulator over the temporal family's
p-values, its threshold derived from the committed
tripwire bound before measuring — and evaluated it
at COMP8: the extended rate fell 0.2469 → 0.1358
and every calendar catch was kept, but the bound
(0.0747) still fails and the demo loses its D-A.
D2 stays open; whether the bound should be
re-expressed in expected-rate terms is the user's
call (EVAL-V33.md). **v2.12.0: one
experimental switch, defaults unchanged.** Loop 4
round 2 built the season-matched Layer-1 reference
(per-weekday and weekday/weekend classes) and
evaluated it at COMP7A/COMP7B: negative at both
modes — every stream's clean rates worsened, the
measurement is confounded by the frozen-vs-trailing
reference swap, and the round's own probe had shown
weekday mismatch is not the main driver of Power's
gates excess (constant-key steps and one column's
drift are). D1 stays open; the untested variant is
a season-matched trailing window (EVAL-V32.md).
**v2.11.0: no
detector change — a diagnostics round.** Loop 4
round 1 ran the two measurements the drawbacks
research required before any new build: Power's
clean gates rate splits sharply by weekday
(Sundays 0.292 vs a 0.076 Mon–Fri rate), so the
season-matched reference is the next build; and
neither cold-start catch lost in Loop 3 sits
inside the start-up buffer's window, so the
buffer's clock defect is fixed before its
judgement is rebuilt (EVAL-V31.md).
**v2.10.0: one experimental switch,
defaults unchanged.** Loop 3 round 6 (the last)
evaluated an adaptive conformal (ACI) controller
for the temporal Layer-2 level, targeting the
layer's own nominal alpha. The extended-calendar
rate fell by more than half (0.247 → 0.111) but
still misses its bound — the alerts concentrate
in a mid-quarter burst the controller answers
only after the fact — and Bike loses its D-A
catch, so nothing became a default. Loop 3 ends
with both register items open; LOOP3-SUMMARY.md
is its closing record (EVAL-V30.md).
**v2.9.0: one experimental switch,
defaults unchanged.** Loop 3 round 5 evaluated a
start-up buffer for cold-start absorption — the
first 10 scored batches are held and judged as a
sequence against the frozen fit extrapolation, the
clean prefix admitted, the rest excised. The cold
gate and the January clause pass at the
configuration, but the judgement excises most of
every real start-up (7–9 of 10 batches) and leaves
the series clock lagging by the excision count;
the D-A catch is lost on two streams and the
slow-ramp guard-on cell inverts. Nothing became a
default and item 4 stays open (EVAL-V29.md).
**v2.8.0: two experimental switches,
defaults unchanged.** Loop 3 round 4 evaluated
between-batch pricing for Layer 1 — report findings
priced by the q95 of their value across the
calibration batches, and the admission screen's
constant-key veto priced by the key's own
calibration excursion range. The priced veto passes
the streaming kill rule on both streams for the
first time (Bike 0.832, Power 0.517), but Power
still misses the calendar budget on its report
gates (0.128) and the extended tripwire still
vetoes the configuration; the report pricing never
binds (zero scored findings between threshold and
price). Nothing became a default (EVAL-V28.md).
**v2.7.0: two experimental switches, defaults
unchanged.** Loop 3 round 3 evaluated guard
self-pricing plus a predominant shadow level: Bike
met the kill rule and the budget, Power improved
most of any round (share 0.471) but missed both,
and the tripwire vetoed the configuration; nothing
became a default (EVAL-V27.md). **v2.6.0: three experimental switches,
defaults unchanged.** Loop 3 round 2 evaluated a
composition for admission starvation — a constant-key
shadow level (`experimental_shadow_level_k`), a
trailing Layer-1 reference defined by calendar span
(`layer1_trailing_span_batches`), and guard
re-centring (`experimental_guard_recentering`) — at
the round-1 configuration. It failed the committed
criteria (Power's kill rule and budget; the extended
tripwire) and nothing became a default, but Bike
passed the kill rule and the calendar budget for the
first time, and the round's pins are precise
(EVAL-V26.md). **v2.5.0: one experimental switch,
defaults unchanged.** Loop 3 round 1 evaluated Loop 2's
stated remaining step for admission starvation (the m=2
budgeted screen at stride 11) in two guard arms; both
failed the committed criteria, nothing became a default,
and the round's value is its pin (EVAL-V25.md). The new
switch, `experimental_guard_reset_on_admission`
(default off), re-baselines the drift guard on any
admission while a trip is outstanding, instead of only
on forced admissions. **v2.4.0:
Loop 2 consolidation — no behaviour change from v2.3.0.** The
loop's summary (LOOP2-SUMMARY.md) states the per-round
outcomes, the cross-domain results, and the final claim set.
**v2.3.0: one opt-in behaviour,
defaults unchanged.** The temporal series stride
(`temporal_series_stride_batches`): the trend null's points are
spaced in batch time rather than by admission density, which
removes most of the statistical clean-rate inflation that dense
admission causes (at stride 11 with the experimental screen:
Bike statistical 0.137 -> 0.048, Power 0.210 -> 0.066) while
leaving the starved streams' series — and therefore their
numbers — exactly unchanged (EVAL-V23.md). **v2.2.0: attribution, and a
screen experiment recorded negative.** Admission rejections now
name the deciding findings in `admission_log_` (statistic, slice,
column, value, floor, budgeted threshold, the rule applied). The
budgeted admission screen it enabled (judge PSI/median findings
at max(rule floor, m x budgeted)) was evaluated at m=2 and does
not ship: it unstuck Bike's screen but not Power's, and dense
admission broke the temporal Layer-2 clean rates — the
downstream screens are coupled to admission density
(EVAL-V22.md). **v2.1.0: one opt-in behaviour,
defaults unchanged.** A trailing Layer-1 reference for temporal
mode (`layer1_trailing_batches=28`): PSI and median gates price
against the last admitted batches instead of the frozen fit
reference, and the frozen PSI is reported as a non-flagging drift
ledger. It measurably fixes the PSI-dominated calendar streams
(Bike combined clean 0.152 -> 0.046, Air 0.095 -> 0.049) and does
not fix Power or Retail — on Bike, Power and Air no batch is
screen-admitted at all (every admission is forced; see
EVAL-V21.md), so it ships opt-in and the calendar bounds below
are stated per stream. **v2.0.0: reporting only.** Every
admission rejection now names the screens that failed
(`rejection_screens` in `admission_log_`), backtest reports carry
each injection's admission outcome (admitted / forced / rejected /
excluded) beside the catch bits — a screen rejection is not a
detection event, and the report no longer lets it read as a plain
miss — and score reports warn while start-up probation is active
(SPEC.md §9-A31, EVAL-V20.md). **v1.9.0: one opt-in behaviour,
defaults unchanged.** Start-up admission probation (SPEC.md
§9-A29/A30): with `admission_probation_batches=10`, the first 10
batches after a temporal fit are kept out of calibration, so a
ramp that starts with the stream cannot be absorbed before the
screens have evidence. With admission probation enabled, a ramp
starting at the first scored batch is not absorbed (10-day cell:
-0.07 of the ramp vs 0.78 unprotected; 20-day: -0.16 vs 0.54).
Costs: January clean false-positive rate 0.143 vs the 0.10
bound, Retail calendar +0.028, and warm-start ramps +0.11
(20-day, day 21). That is why it is off by default and meant
for fit-once deployments (EVAL-V19.md). **v1.8.0: no detector behaviour
change.** It changes what the calendar backtest *reports* (SPEC.md
§9-A28): each injected defect now carries its displacement — how far
it moved its primary statistic, in units of the stream's own
clean-period noise — plus its support, the number of rows the
injection actually changed, and a classification note, so a "miss"
is recorded as what it is: sub-floor (smaller than the day-level
noise in that statistic), starved of support (the slice is below
the matched statistic's floor), a no-op injection, or a genuine
miss. On the development streams the re-accounted table has no
genuine misses — under that classification, whose starved class
includes two large D-C injections the report did not flag (they
were admission-rejected only; see LOOP2-SUMMARY.md §5); the
calendar clean-rate problem is untouched
(EVAL-V18.md). **v1.7.0: no behaviour change from
v1.6.0.** It records a negative result (SPEC.md §9-A27): an empirical
(bootstrap) centre-offset form for Layer 2's window null was built
and evaluated against the heavy-tail centre-offset residual
(Retail's Cyprus slice), did not move the measured rates on either
the synthetic or the real replay, and was reverted in full; the
residual is now characterised as a plug-in-variance limit with a
studentised-bootstrap candidate named, and its construction is
pinned as a strict xfail (EVAL-V17.md). **v1.6 changes** (SPEC.md §9-A26):
Layer 2's slice_mean is now the mean of the **reference-winsorised**
target — at `fit()`, clip bounds are taken from the reference's own
[0.001, 0.999] target quantiles and frozen, and every slice mean
(windows, temporal series, scored frames) is computed on clipped
values, so a single row the reference never contained (a £1,509
return in one Retail slice) can no longer drag a slice mean outside
its null. The price is stated in A26: a defect confined to the tail
beyond the reference's 99.9th percentile is damped, and fits with
fewer than 1,000 reference rows keep the raw mean (there the
quantiles are the sample range, not a tail estimate — winsorising
damped an ordinary shift on the 150-row Heart reference before the
gate was added). Development-set results: Retail frame clean
0.095 → 0.025 and its D-A power 0.045 → 0.150; Retail calendar
combined 0.394 → 0.296; everything else within noise of v1.5
(EVAL-V16.md). **v1.5 changes** (SPEC.md §9-A25,
answering the second held-out wave in `heldout2-2026-12-03/`, where
v1.4.0 as shipped failed the frame clean bound on SECOM at 0.240):
Layer 1's budgeted PSI thresholds now carry a
**reference-uncertainty allowance** — the calibration ladder draws
its windows from the calibration frame itself, so it prices only
within-sample fluctuation, and every PSI threshold is multiplied by
(1 + s_j/n_j) per key (s_j the key's mean scope rows at the rung,
n_j its calibration scope rows) wherever the temporal between-batch
price does not already run. The development-set frame battery's
standing clean exceptions closed with it (Bike 0.145 → 0.000, Credit
0.065 → 0.010, SECOM 0.240 → 0.000) at no measured power cost on the
original battery (all 20 cells unchanged). v1.5's numbers are in
EVAL-V15.md; the four wave-2 datasets are development-set for v1.5 —
their held-out verdict applies to v1.4.0. **v1.4 changes** (SPEC.md §9-A23/A24,
answering an external design review of v1.3): in temporal fits,
Layer 1's calibration now also prices **between-batch variation** —
every statistic is computed on each whole reference batch and priced
with the same construction as the size ladder, and the effective
threshold is the max of the two prices — and **constant-column
findings join the budget family**: a column constant within its
slice is priced on its raw median change (the reference batches' own
wander sets the price) instead of firing on any change, collapsing
back to exact-change wherever the reference never moves the median.
A24 also records a round of SPEC-vs-code alignments (documentation
direction; no behaviour change). v1.4 additionally corrects the
evidence labelling: v1.3's results on Bike/Bank/Credit/Power are
**development-set** results (A22's constants were set from those
datasets' replicates), not held-out evidence — the genuinely
held-out campaign is v1.2's, below. v1.4's numbers are in
EVAL-V14.md. **v1.3 changes** (SPEC.md §9-A22,
answering the held-out trial in `heldout-2026-12-03/`): Layer 1's
budgeted thresholds are calibrated per frame size on a ladder from 16
rows to `window_size` (temporal mode calibrates within reference
batches), so a gate's clean behaviour no longer depends on the scored
frame matching the calibration window size; the fixed PSI/median
floors are replaced in the budgeted path by per-column floors
calibrated from the reference's own statistic distribution (the
Bank development-set D-E defect, invisible under the shipped floors,
now detects at 1.000); and swap-type findings name the slice *pair*.
What v1.3 does not fix is stated in EVAL-V13.md: on calendar streams
with seasonal drift against a frozen reference the gates still fire
above budget (development-set Bike combined clean 0.152, Power 0.629), and
on stationary frames the budgeted clean rate now measures up to
0.145 on one development-set dataset (small-slice PSI tails are
underpriced by the studentised calibration) — see the evidence
section below. **v0.3 changes** (SPEC.md §9-A11):
Layer 2's decision rule is now an augmented max-T rule over
fit-anchored scales with a centre-uncertainty term, replacing
Benjamini–Hochberg, and statistics enter its family only with
fit-time support — the v0.2 any-slice clean failure (0.285 on TLC,
0.140 on NSL-KDD) measured 0.000 on all four datasets in v0.3's
evaluation (EVAL-V03.md). **v0.2 changes** (SPEC.md §9-A8/A9): Layer 1's rule
families now carry explicit clean false-fire *budgets* with thresholds
calibrated on the reference (v0.1's fixed thresholds fired on up to
30% of clean frames in aggregate); the duplicate gate's baseline is a
window median with a calibrated excess, its per-slice rate measures
duplication *within* the slice, and key-based identity
(`duplicate_keys`) is the recommended configuration wherever the data
has natural keys — on TLC it takes duplicate detection from 0.555 to
1.000.

## Why this exists — the measured blindness ladder

This design is not speculative. It is the constructive counterpart of a
series of kill-gated pilots (PART-AD P1–P3 and a four-dataset generality
pilot, 2026-11/20–12/02) that measured what standard detection levels
actually catch on NYC TLC, UCI Adult, NSL-KDD, and UCI Covertype data
with injected defects:

- **Row-level** conformal detection (ECOD / Isolation Forest scores) is
  blind to marginal-preserving swaps and duplicated rows on *all four*
  datasets (power ≈ the 1% nominal rate), and weak even against gross
  per-row corruption except on well-behaved targets.
- **Slice-level** monitoring (batch slice means) is the workhorse for
  mean-moving defects — corruption, unit changes, cross-slice swaps
  between dissimilar slices — but blind to duplicated rows and to
  shifts in non-target columns, because it monitors neither counts nor
  other columns.
- **Contrast statistics** (slice minus complement) never beat slice
  level on power in the generality battery, collapse entirely under a
  heavy-tailed complement (NSL-KDD: 0.005 on every defect), and cannot
  localise: the target and partner slices' contrasts tie at the
  conformal p-floor by construction (complement coupling).
- Fixed calibration windows go stale under drift (small slices firing
  at ~10× nominal); rolling calibration repairs most of it.

radstack keeps the rung that worked (slice-level conformal), adds the
rungs that were missing (deterministic gates for duplicates and
all-column shifts; a slice-volume statistic for counts), fixes the
drift problem (rolling calibration), and drops the rungs that measured
badly (no row-level scorer, no contrast statistic in v0.1).

## Row level, column level, or slice level?

Short answer: **slice level**. Radstack does not score
individual rows, and it does not only check whole columns.
It learns what normal looks like from reference rows, then
checks whether a monitored column still behaves normally
inside each group of rows, and names the group that broke.

A column-level check (the kind Soda and similar tools do
well) asks: is `ClaimNb` overall okay? Average, missing
share, duplicates, freshness, against thresholds you wrote.
Radstack asks a different question: is `ClaimNb` still
normal inside each segment? If one segment's claim rate
doubles while the others stay put, the whole-column average
moves only a little and a column check can pass, while the
segment check names the segment. Honest caveat: if you
hand-write a separate check for every segment with the
right threshold for each, a column-check tool can catch
that too. The difference is you must know every segment and
threshold in advance and maintain them; radstack learns
each segment's normal from reference rows, checks all
segments together with a measured clean flag rate, and
names the broken one.

Three column roles, because the word "column" does three
different jobs here:

1. **Batch column** (optional, `batch_col="day"` in `fit`):
   which delivery each row arrived in. It is the time axis,
   removed before monitoring, and is not itself checked.
   Without it, each scored frame is one batch.
2. **Slice column** (`partition_col`, for example `Area`):
   the group-by column. Rows are grouped into slices, and
   every slice is checked against its own reference. The
   slice column itself gets no PSI finding; slice sizes are
   watched by the slice-volume statistic.
3. **Target column** (`target_col`, for example `ClaimNb`):
   the one numeric column Layer 2 monitors inside each
   slice. It is mandatory and must be numeric. Layer 1
   additionally watches every monitored column's shape
   (PSI), slice medians, and duplicate rates.

What a flag names: every finding carries its layer
(`gates` or `statistical`), its statistic, the slice it is
about (`None` means the whole frame), and the column it
monitors where that applies. Layer 1 findings carry the
observed value and the threshold it crossed; Layer 2
findings carry an adjusted p-value. An accumulation alarm
names the segment(s) whose accumulated evidence crossed
the threshold, and the batch at which they first crossed.
No flag names an individual row: a single unusual row is
evidence inside its slice, never an alert by itself.

Localisation honesty: naming the right slice is the hard
part, and it is measured, not assumed. Small slices with
few events false-alarm and misname; that is why the
opt-in thin-slice guards refuse to judge segments with too
little support and report them as missing instead of
guessing. A `swap_pair` finding is a localisation
annotation on an existing detection, not proof that two
slices swapped values.

Do not claim, on current evidence: swap detection between
similar segments (0% on the insurance datasets tested),
small-segment monitoring, reliable duplicate detection at
segment level (unstable across splits), moderate shifts
caught in a single batch (a sustained +40% claim-frequency
jump needed accumulated evidence over several batches),
exposure-adjusted frequency, or detection rates on other
portfolios, countries, or time periods. The measured
insurance claim is narrower: big segments, big batches,
gross breaks and doublings in one batch, moderate sustained
shifts over a few batches, with a measured clean flag
rate. See the accumulation section for the numbers.

## The two layers — and what each one promises

### Layer 1 — deterministic gates (rules, NO statistical guarantee)

Layer 1 findings are **rules**: an effect size compared against a
threshold you set. They carry no p-value and no flag-rate guarantee.
Thresholds are constructor arguments; the defaults are starting points,
not truths.

| Gate | Statistic | Fires when | Default threshold |
|---|---|---|---|
| Duplicate | per-slice (within-slice) & global duplicate rate — key-based if `duplicate_keys` is set (recommended wherever natural keys exist), else exact-row identity | rate exceeds the reference baseline (window **median** of same-size reference windows) by more than the excess: `duplicate_excess` as a floor, raised by budget calibration to match the reference's own variability | 0.005 |
| Column shift | PSI of every column vs the reference, globally and within each slice (each slice against *its own* reference distribution). Numeric columns use reference-decile bins (collapsing to 2 bins for near-constant columns); categorical columns use the reference's top-50 categories plus one "other" bin; proportions are floored at 1e-4 inside the PSI sum | PSI value exceeds its threshold: with budgeting on (default), a per-finding, per-frame-size calibrated threshold (v1.3, SPEC §9-A22); with budgeting off, `psi_threshold` | 0.25 |
| Unit / range | per-slice × numeric-column median, in robust-scale units (`max(1.4826·MAD, IQR/1.349)`) | shift exceeds its threshold (budgeted: calibrated per finding and frame size; unbudgeted: `median_z_threshold`); if the reference scale is 0 (constant within the slice), the finding is priced on the raw change inside the same family since v1.4 — any change fires only when the reference itself never moves the median; with budgeting off, any change of the constant fires | 10.0 |

**Flag budgeting (v0.2, SPEC §9-A8).** Fixed thresholds alone do not
compose: ~130 individually-reasonable rule checks fired on up to 30%
of *clean* frames in v0.1's evaluation. With budgeting on (the
default; `budget_layer1=False` restores v0.1 behaviour), each family
gets a share of `clean_budget − alpha` (defaults: duplicate 0.003,
PSI 0.004, median 0.003 of the 0.02 clean budget) and its threshold is
calibrated at `fit` from reference windows — a studentised max
statistic per family — so the family's clean any-fire rate sits at
its allocation. The family shares are the defaults of
`clean_budget − alpha` and can be overridden per family with
`layer1_budgets`; the calibration draws `n_budget_windows` windows
per rung (default `min(n_windows, 1000)`). Since v1.3 (SPEC §9-A22) the calibration runs per
frame size, on a ladder from 16 rows to `window_size`: a scored
frame is priced against windows of its own size (in temporal mode
the windows are drawn within single reference batches, so
within-batch concentration is priced too). Since v1.4 (SPEC
§9-A23), temporal fits add a **between-batch price**: every
statistic is also computed on each whole reference batch, priced
with the same construction, and the effective threshold is the
max of the ladder price and the batch price — batch-to-batch
movement of the reference itself is part of the null. Since v1.5,
pooled fits (and temporal fits with fewer than 4 reference
batches, where the batch price does not run) additionally
multiply every PSI threshold by a reference-uncertainty
allowance, (1 + s_j/n_j) per key: the ladder's windows come
from the calibration frame itself, so without it the price
omits the reference sample's own distance to the population.
The budgeted clean
behaviour is therefore claimed **for frames at any size in
[16, `window_size`]** — and only for stationary data: on the
development-set frame battery it measured 0.000–0.025 any-flag
against the 0.05 the design targets at v1.6 (EVAL-V16.md) —
every dataset inside the bound, Retail included (0.025; at
v1.5 it was the exception at 0.095, carried by Layer 2);
at v1.3 the same battery measured 0.005–0.145,
the excess traced to the reference uncertainty the allowance
now prices (EVAL-V13.md, EVAL-V15.md).
Your thresholds are floors only outside the budgeted path: since
v1.3 a budgeted threshold is the larger of the studentised price
and a per-column floor calibrated from the reference's own window
distribution of that statistic, because the shipped fixed floors
(PSI 0.25, median-z 10) sat above a real defect's movement on a
heavy-tailed development-set column. The fixed values still bind in the
unbudgeted path and as the admission screen's rules. Budgeting is
calibration, not a guarantee — Layer 1 still promises nothing
statistical (see below). In v0.2's evaluation the Layer-1 any-fire
rate measured 0.000–0.005 on all four datasets, against the 0.01
allocated. Per-slice findings also require minimum support (PSI ≥
200 slice rows; median/duplicate ≥ 50) — below that the statistic
is noise and the finding is "no evidence", never a flag.

#### PSI in plain words: what threshold actually fires?

PSI (Population Stability Index) answers one question: does
this column's shape still look like the reference shape? The
reference values are split into bins (numeric columns: 10
bins from the reference deciles, collapsing to 2 bins for a
near-constant column; categorical columns: the reference's
top 50 categories plus one "other" bin). PSI compares the
share of rows in each bin now against the share in the
reference. Near 0 means the shape is unchanged; larger means
the shape has moved. PSI is computed for every monitored
column, once for the whole frame and once inside each slice,
where each slice is compared against its own reference shape,
not the global one. The slice (partition) column itself gets
no PSI finding; slice sizes are watched by Layer 2's
slice-volume statistic instead.

The number people usually ask for is the threshold, so here
it is exactly, including the catch. The constructor default
is `psi_threshold=0.25`, but with flag budgeting on (the
default, `budget_layer1=True`) 0.25 is **not** the threshold
a scored frame is compared against. At `fit`, radstack
calibrates a threshold for each PSI finding (column, slice,
and frame size) from reference windows, so that the PSI
family's clean flag rate sits near its share of the clean
budget: `clean_budget=0.02` in total, minus Layer 2's
`alpha=0.01`, split across the three Layer 1 families as
duplicate 0.003, PSI 0.004, median 0.003 by default. The
calibrated threshold is the larger of a studentised family
price and a per-column floor from the reference's own window
distribution. Every finding reports the threshold it was
actually compared against (`finding.threshold`), so you can
always see the operative number for your data.

`psi_threshold=0.25` binds directly in two places: when you
turn budgeting off (`budget_layer1=False`, the fixed-rule
path, where a PSI finding fires when PSI > 0.25), and in the
admission screen that decides whether a batch may enter
rolling calibration. The same pattern holds for the other
Layer 1 gates: `median_z_threshold=10.0` (slice median shift
in robust-scale units) and `duplicate_excess=0.005`
(duplicate rate above its reference baseline) are the fixed
floors, and budgeted scoring calibrates per-finding
thresholds for them too.

Support floors: a per-slice PSI finding needs at least 200
rows of that slice in the scored frame
(`psi_min_slice_rows=200`); slice-median and duplicate
findings need at least 50 (`median_min_slice_rows=50`,
`dup_min_slice_rows=50`). Below the floor the result is "no
evidence", never a flag.

What a PSI flag means: this column's shape, in this slice
(or overall), moved more than reference windows of the same
size move. What it does not prove: why it moved, whether the
move is bad, or a false-alarm probability. Layer 1 is rules
with user-set floors and calibrated thresholds; it carries
no p-value and no statistical guarantee. The guarantee
language belongs to Layer 2 only: slice-mean and
slice-volume findings flag when their max-T adjusted
p-value is at or below `alpha` (default 0.01), under the
null model stated in the Layer 2 section. To change
behaviour: set `psi_threshold`, `median_z_threshold`, or
`duplicate_excess` for the fixed floors; set `clean_budget`
or `layer1_budgets` for the budgeted clean flag rate; or
set `budget_layer1=False` if you want fixed thresholds
everywhere and accept the clean flag rate that comes with
running many checks at once.

### Layer 2 — statistical (the only layer with a guarantee)

Split-conformal monitoring of two per-slice statistics — **target mean**
and **slice volume** (share of frame rows) — against calibration
windows drawn from a rolling buffer. Since v1.6 (SPEC.md §9-A26) the
target mean is the mean of the reference-winsorised target (clip
bounds at the fit buffer's [0.001, 0.999] target quantiles, frozen at
fit, applied only when the buffer holds ≥ 1,000 finite target
values; below that the raw mean stands) — a defect that moves only
the tail beyond the reference's 99.9th percentile is damped by
construction. Since v0.3 (SPEC.md §9-A11) the
decision rule is an **augmented max-T rule**: each statistic is
studentised by a scale anchored at `fit`, window deviations are
augmented with centre-uncertainty noise (κ = 2, also fixed at `fit`),
and every reported p-value is a single-step max-T adjusted p-value
against the family-max null, flagged at level `alpha` (default 0.01).
Under the stated null model — scored frames exchangeable with
calibration windows from the same population, whose centre is known
only up to the κ centre-uncertainty term — the rule bounds
P(any Layer-2 flag on a clean frame) at α; per-slice marginal rates
are ≤ α, typically smaller. It does not claim exact finite-sample
validity under arbitrary drift or buffer selection. Statistics enter
the family only with fit-time support (≥ 100 buffer rows in the
slice, non-degenerate window distribution, positive scale);
exclusions are recorded, never silently tested. Localisation is by
per-slice test, never by contrast argmin (see above for why). One
exception since v1.3 (SPEC §9-A22): when two slices show
opposite-signed target displacements whose pooled sum cancels —
the signature of a marginal-preserving swap — a `swap_pair`
finding names the *pair* (`ScoreReport.flagged_pairs`), because
per-slice testing systematically names the more-displaced
(smaller) pool partner. Pair findings come in two tiers: tier 1
(statistical) rides on a flagged slice-mean finding and carries
its p-value; tier 2 (gates) covers the case the gates layer
detected but the statistical layer did not name, riding on the
slice's flagged target-column PSI finding with no p-value.
Either way a pair finding is a localisation annotation on an
existing detection — it never creates a flag of its own. On the
development-set frame battery, pair recovery reads
0.875–1.000 on three of four datasets where target-named power was
0.000 (the fourth, Bank, has near-identical pool-slice means and
pair recovery reads 0.090 — see EVAL-V13.md). Non-swap defects
keep per-slice naming.

**Temporal mode (v0.4, seasonal centres v0.5).** Fit with
`batch_col="day"` (one row per batch) and Layer 2 instead models
each statistic's batch series: Theil–Sen trend centres (optionally
recency-weighted, v0.6, SPEC §9-A15), MAD
residual scales, studentisation against the *predicted* centre at
the new batch's index, and a simulated multivariate-t max-T family
null. Since v0.5 (SPEC.md §9-A14) the centre adds a **seasonal
term**: per-weekday offsets (period `seasonal_period`, default 7)
estimated by DerSimonian–Laird partial pooling — phases with
little data or little signal shrink toward no offset, and each
offset's posterior variance widens the prediction factor, so an
under-determined seasonal component prices its uncertainty instead
of borrowing certainty. When the calibration window holds fewer
than `seasonal_min_cycles` (default 2) full cycles, or some phase
is unobserved, the fit is recorded as *under-determined* in
`layer2_calibration_` and every score report carries a warning
saying so. Statistics whose residual *shape* fails the trend
null's assumptions (rare-event jump series: residual sd ≫ MAD
scale) are screened out of the temporal family (v0.4, SPEC
§9-A13) — Layer 1 still watches their slices — with the exclusion
deferred per statistic, for a bounded number of refits, while the
admission drift guard (below) stands tripped on that statistic
(v1.1–v1.2, §9-A20/A21). This mode is *model-based, not conformal*: it assumes
the centre follows a linear trend plus a weekly periodic component
that is stable over the scoring horizon, with stable residual
scale and cross-statistic correlation. It does not cover changes
in the seasonal pattern itself, holiday-type exceptions, level
shifts, or trend-shape changes. **Calendar-mode scope (v1.4,
EVAL-V14.md): the calendar evidence supports radstack on
stationary or slowly-trending daily streams whose seasonal
pattern matches the calibration window. On the development-set
calendar streams the frame-size failure is fixed — Layer 1 no
longer fires on every small batch — and since v1.4 the
constant-column rule no longer fires on any one-unit change:
Power's combined clean rate fell 1.000 → 0.629 (v1.3) → 0.198
(v1.4) → 0.204 (v1.6, the shipped figure since) once the
reference batches' own wander was priced (Layer 2
alone 0.084 throughout). What remains is seasonal drift
against a frozen January reference — Bike's summer `casual`
mix (combined 0.152, unchanged: no price drawn from a January
reference covers drift beyond its span) and Power's spring
consumption shift — and neither stream meets a 0.10 combined
bound. Treat calendar mode as a trending-stream monitor
whose reference must be refreshed seasonally, not as a
set-and-forget daily alarm at the configured budget.** On the
in-sample TLC calendar replay the clean-run bound is met (0.095
≤ 0.10 at v0.5; the v1.4 regression run is identical to v1.3's
and reported in EVAL-V14.md). Set `seasonal_period=0` to reproduce the v0.4
temporal null exactly. Streaming admission is screened
(`admit()`): batches that violate a Layer-1 rule floor or
deviate beyond `admission_z` never enter calibration, and
forced admission after `admission_max_gap` consecutive
rejections keeps calibration from freezing on a trending
stream. (On Bike, Power and Air — three of the four
development calendar streams — the screen in
fact rejects every batch: the fixed rule floors sit inside
those streams' ordinary variation, so calibration there
advances only through forced admission, every 11th batch;
Retail admits normally. That is
register item 15 in EVAL-V21.md, and it qualifies everything
the calendar numbers mean.) A screened stream can still absorb a slow drift batch
by batch, so admission also runs a **drift guard** (v0.7, SPEC
§9-A16): per-statistic two-sided CUSUMs on the signed Layer-2
deviations, advanced on every scored batch; a tripped guard
rejects like any other screen, a forced admission re-baselines
the guard to the accepted level (v0.8, §9-A17) — with the
experimental `experimental_guard_reset_on_admission` switch
(v2.5, §9-A36), any admission while a trip is outstanding
re-baselines instead; three further experimental switches
(v2.6, §9-A37) change the admission side only — a
constant-key shadow level adopted after K persistent
batches (`experimental_shadow_level_k`), a trailing
Layer-1 reference windowed by calendar span instead of
count (`layer1_trailing_span_batches`), and guard
re-centring on the level a re-baseline accepted
(`experimental_guard_recentering`) — and
`experimental_drift_guard_head_start` seeds the sums at fit
from the calibration window's own trend so a drift already
under way at fit is not absorbed from a standing start (v0.9,
§9-A18). Start-up admission probation
(v1.9, §9-A29/A30, opt-in via `admission_probation_batches`)
instead keeps the first batches after a fit out of calibration
entirely; see the Status paragraph for its measured trade-off. One screen/report split to know (v1.4, §9-A23): the
admission screen applies the Layer-1 *rule floors*, not the
budgeted score thresholds — and for constant columns it keeps
the exact-change rule even though score() prices the change,
so a batch whose constant column moved at all never enters
calibration.

**Rolling calibration:** `update(accepted_frame)` appends to the buffer
(oldest rows evicted; the buffer is kept shuffled so eviction stays
slice-proportional even for slice-ordered deliveries). Layer-2
calibration is redrawn from the buffer at most every
`recalibrate_every` updates — but recalibration redraws windows and
centres only: the studentising scales and centre-uncertainty terms
stay anchored at `fit`, so a drained buffer cannot shrink the null
it is tested against (the v0.2 failure mode; see EVAL-V03.md).
**Layer 1 does not roll**: its thresholds are calibrated at `fit()`
and stay frozen for the life of the detector — `update()` has never
recalibrated it. A stream whose Layer-1 reference goes stale needs
a fresh `fit()` on a current reference; only Layer 2 adapts as
accepted frames arrive.

**One overall number?** If you report a single clean flag rate for the
stack, report it as what it is: an *empirical measurement*, decomposed
per layer. α belongs to Layer 2 alone (SPEC.md §9-A1). EVAL.md does
exactly this.

## Usage

```python
from radstack import LayeredDetector

det = LayeredDetector(
    partition_col="payment_type",   # slice column
    target_col="tip_amount",        # numeric target Layer 2 monitors
    alpha=0.01,                     # Layer 2's level (Layer 1 has none)
    window_size=10_000,             # frames are scored at this size
    psi_threshold=0.25,             # Layer 1 rule thresholds...
    duplicate_excess=0.005,
    median_z_threshold=10.0,
    duplicate_keys=None,            # or e.g. ("customer_id", "ts")
)
det.fit(reference_df)               # clean reference data
report = det.score(new_df)          # -> ScoreReport

report.clean                        # no flags anywhere
report.flagged_slices               # slices flagged by any layer
report.flagged_by("gates")          # ... by Layer 1 rules only
report.flagged_by("statistical")    # ... by Layer 2 only
for f in report.flagged_findings():
    print(f.layer, f.statistic, f.slice, f.column,
          f.value, f.p_value, f.threshold)

det.update(new_df)                  # if accepted: roll the calibration
```

### Try it on the sample dataset

`examples/sample_policies.csv` is a small synthetic dataset
(22,000 invented policy rows, Apache-2.0 like the rest of
radstack; `examples/make_sample_data.py` regenerates it
exactly). No pipeline wiring needed:

```bash
pip install -e .
python examples/run_sample.py
```

It fits on 12,000 reference policies in six Area segments,
scores one clean batch of 2,500 (no flags), then feeds three
batches where Area E's claim rate is doubled into
`AccumulationMonitor`. One batch never alarms by design; the
alarm needs accumulated evidence from batch 2 onward, and it
names Area E. Expected output:

```text
reference: 12000 policies, segments ['A', 'B', 'C', 'D', 'E', 'F']
clean batch: 2500 policies, any_flag=False, flagged slices=[]
shifted batch 1: alarmed=False, first alarmed=[], combined p for Area E=0.0005, missing segments=[]
shifted batch 2: alarmed=True, first alarmed=['E'], combined p for Area E=4.05e-06, missing segments=[]
shifted batch 3: alarmed=True, first alarmed=['E'], combined p for Area E=3.54e-08, missing segments=[]
```

Smaller demo scale, clearly labelled: 2,500-policy batches
and a 12,000-policy reference, with sample claim rates
higher than a typical motor portfolio, not the measured
insurance recipe (10,000-policy batches, 60,000-policy
reference). The example shows the mechanics and the output
shape; it is not evidence about detection rates. For the
measured numbers and their limits, see the accumulation
section below.

### Multi-batch accumulation (opt-in, v2.24)

One batch can miss a moderate shift that persists. The opt-in
`AccumulationMonitor` combines each segment's `slice_mean`
p-values over consecutive batches by Fisher's method and alarms
from batch 2 onward when a segment's combined p-value is
<= 0.001, over a 10-batch horizon (the measured defaults;
changing threshold/horizon is unmeasured unless revalidated).
Defaults and `score()` are unchanged when it is not used.

```python
from radstack import AccumulationMonitor, LayeredDetector

det = LayeredDetector(
    partition_col="Area",        # slice / segment column
    target_col="ClaimNb",        # numeric target monitored
    window_size=10_000,
    l2_min_cal_events=30, l2_min_frame_rows=50,
    l2_min_frame_events=25, l2_max_tail_ratio=5.0,
    slice_mean_winsorise=False,  # count targets
).fit(reference_df)

monitor = AccumulationMonitor(det)  # threshold=0.001, horizon=10
for batch_df in deliveries[:monitor.horizon]:
    result = monitor.observe(batch_df)
    if result.alarmed:
        print(result.alarm_batch, result.first_alarmed_segments,
              result.combined_p)
        break
monitor.reset()                     # start a new sequence
```

Measured on fresh splits of one public French motor portfolio
(big segment, 10,000-policy batches): a sustained +40%
claim-frequency jump was detected naming the right segment in
79.6% of sequences by batch 3 and 93.0% by batch 5, median
2 batches, with 0/201 clean sequences false-alarming over
10 batches. Do not claim swap, small-segment monitoring,
duplicates, exposure-adjusted frequency, other portfolios, or
horizons beyond 10 batches. Clean meant same-period random splits of one pool; false-alarm rate on a real delivery stream is unmeasured, and the threshold union bound assumed at most 6 segments. Do not promise batch-1/batch-2 reliability for moderate shifts, severity, shifts smaller than +40%, shifts starting mid-sequence, or other time periods. Frozen calibration is the default
above; calling `det.admit()`/`det.update()` between batches is
rolling calibration, and absorption beyond 25 admitted batches
(recalibration) is unmeasured. Segments excluded by the
thin-slice guards are reported in `missing_segments`, never
given invented p-values. After the horizon the monitor refuses
further batches until `reset()`.


Frames larger than `window_size` are subsampled (seeded) to
`window_size`; smaller frames are scored as-is with a warning (Layer-2
power drops; its α does not). Numeric and categorical columns are both
monitored by the PSI gate. The partition column is the slice key, not
a monitored column: no PSI finding exists for it — its distribution
is monitored as Layer 2's slice-volume statistic over the fit-time
slice labels, and slice values unseen at `fit` produce a warning on
the score report rather than a finding.

Implementation notes that matter (SPEC.md §9-A5/A7/A11): Layer-2 uses
2,000 calibration windows by default — under the max-T rule the
conformal floor 1/(W+1) is tested against α itself, not α/m, so the
window count buys resolution on the family-max null rather than
clearing a per-test floor; and calibration windows are bootstrap
draws, because without-replacement windows at a large fraction of
the buffer understate variance by the finite-population correction.
The duplicate baseline is the one exception (bootstrap resampling
manufactures duplicates).

## Evaluation

`SPEC.md` pre-commits the design, the evaluation protocol (same
datasets, splits, and defect injectors as the generality pilot), and
success criteria C1–C7 — including amendments A1–A27 recorded, with
reasons, before results were reported. `EVAL.md` reports the
head-to-head against the old three-level stack with replicate counts
and 95% Wilson intervals for every figure, the per-layer decomposition
of D-D (duplicate rule vs slice-volume statistic), and an honest list
of what still fails. `EVAL-V02.md` does the same for v0.2 (amendments
A8–A10, criteria C6′/C1′): both fixes judged, the KDD D-D regression
(0.920 → 0.800) reported with its diagnosis, and a correction to
v0.1's attribution of the clean any-flag failure. `EVAL-V03.md` does
the same for v0.3 (amendment A11, criterion C6″): the corrected
diagnosis (calibration-support collapse of rare-event statistics
under rolling recalibration), the any-slice fix measured at 0.000 on
all four datasets, and the one regression it cost (NSL-KDD D-D
0.800 → 0.765, inside the committed bound). `EVAL-V04.md` through
`EVAL-V12.md` do the same for v0.4–v1.2 — the temporal mode,
seasonal centres, recency-weighted trend, the admission drift
guard and its head start, and the A13 screen/deferral line
(amendments A12–A21) — one file per version, each against
criteria committed before its runs; `LOOP-LOG.md` and
`LOOP-SUMMARY.md` record the overnight loop that produced
v0.5–v1.2. The **held-out trial**
(`heldout-2026-12-03/REPORT-HELDOUT.md`) ran v1.2 as-is on four
datasets never used in development (UCI Bike Sharing, Bank
Marketing, Credit Card Default, Household Power): the frame
protocol generalised — clean any-flag 0.000 on all four, power
1.000 on 17 of 20 cells — and the calendar protocol did not
(Layer 1 fired on every clean batch of both streams).
`EVAL-V13.md` reports v1.3 against criteria committed in SPEC
§9-A22 before any run: Bank D-E 0.000 → 1.000 at clean 0.005;
swap pair recovery 0.875/0.090/1.000/1.000 (bike/bank/credit/
power) against target-named 0.000; calendar combined clean
1.000 → 0.152 (Bike) and 1.000 → 0.629 (Power), both still
failing the committed 0.10/0.15 bounds on traced seasonal
mechanisms; and two regression clauses failing on the
development-set frame battery's clean rates (bike 0.145, credit 0.065 against
≤ 0.05), mechanism traced in the same file. A dated correction
addendum in EVAL-V13.md relabels v1.3's four-dataset results as
development-set (A22's constants were set from those replicates);
the v1.2 trial above remains the held-out campaign.
`EVAL-V14.md` reports v1.4 against criteria C-V14-1–C-V14-4
committed in SPEC §9-A23. Reproduce with:

```bash
python -m venv .venv && .venv/bin/pip install -e . pytest pyarrow
.venv/bin/python -m pytest tests/        # failing-first unit tests
.venv/bin/python eval/run_eval.py        # v0.1 evaluation (~10 min)
.venv/bin/python eval/run_eval_v02.py    # v0.2 evaluation (~19 min)
.venv/bin/python eval/run_eval_v03.py    # v0.3 evaluation (~12 min)
.venv/bin/python eval/run_eval_v14.py tlc  # v1.4 frame battery, per dataset
.venv/bin/python eval/stitch_v14.py      # stitch + compare vs v1.3
.venv/bin/python heldout-2026-12-03/run_heldout_v14.py calendar power
.venv/bin/python eval/run_backtest_demo_v14.py  # TLC calendar demo
.venv/bin/python eval/run_eval_v15.py tlc  # v1.5 frame battery, per dataset
.venv/bin/python eval/stitch_v15.py      # stitch + compare vs v1.4
.venv/bin/python heldout2-2026-12-03/run_dev2_v15.py frame secom
.venv/bin/python eval/run_eval_v16.py tlc  # v1.6 frame battery, per dataset
.venv/bin/python eval/stitch_v16.py      # stitch + compare vs v1.5
.venv/bin/python heldout2-2026-12-03/run_dev2_v16.py frame retail
```

## Repository layout

```
SPEC.md            design + pre-committed criteria + dated amendments A1-A42
SPEC-CURRENT.md    the current-state design, consolidated (start here)
EVAL.md            v0.1 head-to-head results, criteria verdicts, failures
EVAL-V02.md        v0.2 results: budgeting + key-based duplicates, verdicts
EVAL-V03.md        v0.3 results: Layer-2 family-wise calibration, verdicts
EVAL-V04..V12.md   v0.4-v1.2 results: temporal mode, seasonal centres,
                   drift guard, A13 deferral (one file per version)
EVAL-V13.md        v1.3 results: size-aware gates, pair recovery, floors
                   (+ the F2 development-set correction addendum)
EVAL-V14.md        v1.4 results: between-batch price, constant columns
EVAL-V15.md        v1.5 results: PSI reference-uncertainty allowance
EVAL-V16.md        v1.6 results: winsorised slice_mean
EVAL-V17.md        v1.7 results: the centre-offset experiment (negative)
EVAL-V18.md        v1.8 results: calendar displacement reporting
EVAL-V19.md        v1.9 results: start-up admission probation (two
                   forms evaluated, both opt-in)
EVAL-V20.md        v2.0 results: admission attribution and report
                   surfacing (item 13 closed; batteries identical)
EVAL-V21.md        v2.1 results: trailing Layer-1 reference (opt-in);
                   item 2 closed as a claims fix; item 15 opened
EVAL-V22.md        v2.2 results: deciding-finding attribution; the
                   budgeted screen negative at m=2; item 15 re-aimed
EVAL-V23.md        v2.3 results: the temporal series stride (opt-in);
                   item 15's remaining step stated
EVAL-V24.md        v2.4 results: Loop 2 consolidation (no change)
EVAL-V25.md        v2.5 results: Loop 3 round 1 — the stated step in
                   two guard arms (negative); item 15 pinned
EVAL-V26.md        v2.6 results: Loop 3 round 2 — the composition
                   (negative); Bike's first kill-rule + budget
                   pass; the guard named Power's binding screen
EVAL-V27.md        v2.7 results: Loop 3 round 3 — self-pricing +
                   predominant shadow (negative); Bike meets the
                   kill rule and budget; Power's guard named solved,
                   its gates the residue
EVAL-V28.md        v2.8 results: Loop 3 round 4 — between-batch
                   pricing; the priced veto passes the kill rule
                   on both streams; budget + tripwire still fail
EVAL-V29.md        v2.9 results: Loop 3 round 5 — the start-up
                   buffer (negative); cold gate passes, judgement
                   over-excises, clock lags by the excision count
EVAL-V30.md        v2.10 results: Loop 3 round 6 — the ACI
                   controller (negative); extended rate halved,
                   bound still missed, Bike loses D-A
EVAL-V31.md        v2.11 results: Loop 4 round 1 — diagnostics
                   only; seasonality supported (weekend effect),
                   direct excision ruled out for the cold-start
                   catches
EVAL-V32.md        v2.12 results: Loop 4 round 2 — season-matched
                   Layer-1 references (negative, confounded);
                   D1 stays open
EVAL-V33.md        v2.13 results: Loop 4 round 3 — the e-detector
                   (extended rate 0.2469 -> 0.1358, bound 0.0747
                   still missed, demo D-A lost); D2 stays open
EVAL-V34.md        v2.14 results: Loop 4 round 4 — the start-up
                   buffer clock fix (Bike D-A recovered; demo
                   D-A and the ramp inversion remain); D3 open
EVAL-V35.md        v2.15 results: Loop 4 round 5 — the changepoint
                   judgement, gated and built (demo D-A still
                   lost, ramp overshoots); D3 stays open
EVAL-V36.md        v2.16 results: Loop 5 round 1 — the retrospective
                   start-up re-anchor (negative as a D3 fix;
                   stale-anchor artefact removed, ramp clause
                   fails) + probes 1-3 (D-A artefact; mass-split
                   NO-GO; matched-reference ceiling 1/28)
EVAL-V37.md        v2.17 results: Loop 5 round 2 — the tripwire
                   rebuild: hold + K-drop (stage 1, negative),
                   episode hold with duration reporting + c = 36
                   (stage 2; extended bound met, D2 resolved at
                   COMP12/13 under the approved onset counting)
EVAL-V38.md        v2.18 results: Loop 6 round 1 — the in-window
                   clock repair; COMP14 (the no-judgement
                   candidate) reproduces COMP13; the close-out
                   criteria fail on the honest demo counting
                   (2/5) and the Bike D-E catch; D3 stays open
EVAL-V39.md        v2.19 results: Loop 6 round 2 — the fit-window
                   curve (10/20/30 batches); Power worsens
                   monotonically; D1 closed as a documented
                   known limit for the joint window lever
LOOP6-LOG.md       the sixth improvement loop (v2.18 onward)
LOOP6-SUMMARY.md   Loop 6 (the hotfix loop): outcomes for D3 and D1
EVAL-V40.md        v2.20 results: Loop 7 round 1 — the D3
                   re-specification (A51): the own-key
                   predicate and the start-up placement;
                   D3 closed under A51, RATIFIED 2026-12-07
LOOP7-LOG.md       the seventh improvement loop (v2.20)
LOOP7-SUMMARY.md   Loop 7 (the cold-start loop): the D3 outcome
EVAL-V41.md        v2.21 results: Loop 8 round 1 — the D1
                   probes (A52): L audited in-sample (P-A),
                   refuted on held-out Power years (P-B);
                   D1 stays closed; its §8 proposal was
                   disposed of by the owner's A53 decision
                   (three-window rule; v2.22)
LOOP8-LOG.md       the eighth improvement loop (v2.21)
LOOP8-SUMMARY.md   Loop 8 (the Power loop): the D1 outcome
loop6-reviews/     loop 6's per-round Opus 5.5 + EGM reviews
LOOP2-SUMMARY.md   Loop 2 (rounds 1-10): outcomes, cross-domain
                   results, the open register, the final claims
LOOP3-LOG.md       the third improvement loop (v2.5 onward)
loop3-reviews/     loop 3's per-round Opus 5.5 + EGM reviews
LOOP-LOG.md        the overnight improvement loop, round by round
LOOP-SUMMARY.md    the loop's summary (a v1.2 snapshot)
loop-reviews/      the loop's per-round Opus 5.5 reviews
LOOP2-LOG.md       the second improvement loop (v1.5 onward)
loop2-reviews/     loop 2's per-round Opus 5.5 + EGM reviews
heldout-2026-12-03/  held-out trial (SPEC-HELDOUT, REPORT-HELDOUT, data,
                   per-version runners run_heldout_v13/v14.py)
heldout2-2026-12-03/ held-out wave 2 (SPEC-HELDOUT2, REPORT-HELDOUT2):
                   Heart, Retail, Air Quality, SECOM vs v1.4.0 as shipped;
                   development-set runners thereafter
BACKTEST.md        calendar-replay backtest vs incumbent-style baselines
dashboard-data.json      the dashboard's data (versions, heldout, limits)
dashboard-data-notes.md  extraction notes + conflicts for the data file
examples/          synthetic sample dataset + runnable end-to-end
                   example (Apache-2.0, invented data)
src/radstack/      the package (detector, accumulation, stats,
                   types, backtest, cli)
tests/             failing-first tests, one file per version line
                   (gates, statistical, v02 budgeting ... v14 between-batch)
eval/              vendored pilot loaders/injectors + evaluation runners
                   (run_eval*.py per version, stitch_*.py, backtest demo,
                   extended-Q1 and ramp runners)
```
