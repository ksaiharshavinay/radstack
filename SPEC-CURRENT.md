# SPEC-CURRENT — radstack as it stands (v2.26.0, 2026-12-16)

This file is the consolidated current-state design of radstack:
one coherent description of the system as shipped in v2.1.0
(detector defaults identical to v1.6.0 — v1.7 records the A27
negative result, v1.8 adds reporting only, v1.9 adds
opt-in start-up admission probation, §7, v2.0 adds
admission attribution and report surfacing, §6/§7, and
v2.1 adds the opt-in trailing Layer-1 reference, §7;
v2.5–v2.10 add evaluated experimental switches, §7, no
default change; v2.11 is a diagnostics-only record
release (A42); v2.12 adds the evaluated, negative
season-matched Layer-1 reference switch, §7;
v2.13 adds the evaluated e-detector switch, §7,
negative at the committed tripwire bound;
v2.14 fixes the start-up buffer's clock defect
(A45), §7; v2.15 adds the evaluated changepoint
judgement flavour (A46), negative, §7; v2.16
adds the evaluated retrospective re-anchor
flavour (A47), negative as a D3 fix, §7; v2.17
adds the evaluated tripwire hold, episode hold
and threshold parameter (A48), §7 — the
episode-hold compositions meet the committed
tripwire bound, D2 resolved there; v2.18
repairs the start-up buffer's in-window
clock and evaluates the no-judgement
candidate composition (A49), §7 — the
candidate reproduces the A48 solve, the
committed close-out criteria fail on the
honest-counting and calendar-catch
clauses, D3 stays open; v2.19 measures
the fit-window curve (A50), §7 — Power
worsens with window length and D1 is
closed as a documented known limit;
v2.20 re-specifies the D3 close-out
(A51), §7 — the own-key predicate and
the start-up placement measured, D3
closed under A51 — RATIFIED by the
owner 2026-12-07); v2.21 measures the
D1 probes (A52), §7 — lever L audited
clean in-sample, refuted on held-out
Power years; D1 stays closed, a revised
limit statement proposed for owner
ratification); v2.22 adopts the owner's
bound-terms decision (A53) — the
≤ 0.10 calendar bound re-termed as a
three-window rule, Power fails it too,
D1 stays closed with the limit restated
as the measured range, and the §8
proposal is disposed of),
sufficient for a fresh reader to paraphrase the whole system
without reading anything else. `SPEC.md` is the pre-registration
and amendment log (A1–A53) — the historical record of how each
piece got here, with criteria committed before each evaluation.
Where the two disagree, this file and the later amendments
govern; per-version evidence lives in `EVAL*.md`, and the
held-out/development-set distinction is stated in §11.

## 1. Purpose and scope

radstack monitors incoming tabular data deliveries ("frames")
against a clean reference and reports, per delivery, which
slices of the data look anomalous and why. It is built for
batch data-quality monitoring: a data team receives a frame
(a day's trips, an hour's meter readings, a file of
applications), and wants a small, honest alert bill plus
localisation when something is genuinely wrong.

Design premise, measured before the package existed (kill-gated
pilots, 2026-11-20 – 12-02): every detection statistic has a
defect class it is blind to by construction. Row-level scorers
are blind to marginal-preserving swaps and duplicated rows;
slice-mean monitors are blind to duplicates and to non-target
column shifts; contrast statistics collapse under heavy-tailed
complements and cannot localise. So the stack is layered, and
each layer is explicit about what it promises — only one layer
carries a statistical guarantee, and it is not the layer most
users will watch.

In scope: one partition column defining slices; one numeric
target column; any number of additional numeric/categorical
monitored columns; optional natural-key columns for duplicate
identity; frame-at-a-time scoring, or batch-stream (calendar)
scoring when frames arrive as dated batches.

Out of scope: row-level anomaly scoring; streaming/online
per-row detection; automatic remediation; multi-table or
relational monitoring; seasonal-pattern *changes* (the temporal
mode models a stable seasonal pattern, §6); reference refresh
 automation — Layer 1's reference is frozen at fit (§4.5).

The defect battery the evaluation (and this document's
evidence statements) refers to: **D-A** subgroup corruption
(10% of a slice's rows, target ×5); **D-B** marginal-preserving
cross-slice swap; **D-C** unit change (slice target ×100);
**D-D** duplicated rows (copies of 5% of a slice's rows
appended); **D-E** non-target-column shift (a secondary column
×2 in one slice, target untouched). Severities are the pilot
battery's, unchanged since v0.1.

## 2. Architecture at a glance

```
reference ──fit()──► baselines + calibrated thresholds (frozen)
                          │
frame ──score()──► Layer 1 gates (rules, budgeted thresholds)
               └─► Layer 2 statistical (max-T family, level α)
                          │
                     ScoreReport: findings, flagged slices,
                     flagged pairs, warnings
                          │
        update(frame)  — unconditional rolling append (window mode)
        admit(frame, report) — screened admission (temporal mode)
```

- **Layer 1 ("gates")** — deterministic rules over three
  statistic families (duplicate rate, PSI, slice median),
  compared against thresholds calibrated at `fit()` so each
  family's clean fire rate sits at a configured budget. Rules:
  no p-values, no guarantee (§4).
- **Layer 2 ("statistical")** — per-slice tests of target mean
  and slice volume against a family-wise max-T null at level
  `alpha`. The only layer with a guarantee, and only under its
  stated null model (§5, §6).
- **Admission** — the policy that decides which scored frames
  may enter calibration: unconditional-but-caller-gated
  `update()` in window mode; a screened `admit()` in temporal
  mode (§7).
- **Localisation** — findings name slices; a swap-pair
  mechanism names slice *pairs* for the one defect class
  per-slice naming systematically gets wrong (§8).

Lifecycle: `fit(reference_df, batch_col=None)` → `score(df)`
any number of times → optionally `update(df)` / `admit(df,
report)` per scored batch, in scoring order. `fit` with a
batch column (≥ `temporal_min_batches` distinct batches) puts
Layer 2 in temporal mode and Layer 1 in batch-aware
calibration; without one, everything runs in window mode.

## 3. Data model

A **frame** is a pandas DataFrame. Column roles:

- **Partition column** (`partition_col`): the slice key. Its
  distinct values at fit are the slice labels. It is *not*
  itself a monitored column: no PSI finding exists for it. Its
  distribution is monitored as Layer 2's slice-volume
  statistic over the fit-time labels; slice values unseen at
  fit produce a warning on the score report, not a finding.
- **Target column** (`target_col`, numeric): the column Layer
  2's slice-mean statistic monitors, and the anchor for swap
  localisation.
- **Secondary column**: used by the backtest harness's D-E
  injector only; the detector does not treat it specially.
- **Monitored columns**: every remaining numeric or categorical
  column. Layer 1's PSI watches all of them (globally and per
  slice); Layer 1's median rule watches the numeric ones per
  slice.
- **Key columns** (`duplicate_keys`): natural keys used *only*
  to hash row identity for the duplicate statistic (and
  excluded from monitoring when `keys_monitored=False`).
  Without keys, duplicate identity is exact-row equality over
  the monitored columns.
- **Batch column** (`batch_col`, fit/score-stream only): the
  time axis. Removed before the monitored frame is built;
  labels are kept aside for the batch series and Layer 1's
  batch-aware calibration. Date-like labels (≥ 8 chars carrying
  a `-` or `/` separator) are parsed to dates for seasonal
  phases; anything else falls back to positional phases.

**Support floors.** A statistic is computed only when its
scope has enough rows; below the floor the value is NaN —
"no evidence", never a flag. Layer 1: PSI ≥ 200 slice rows
(`psi_min_slice_rows`), median and duplicate ≥ 50
(`median_min_slice_rows`, `dup_min_slice_rows`), slice means
≥ `min_slice_rows` (10). Layer 2 window mode: ≥ 100 slice
rows at fit (`l2_min_slice_rows`) plus a non-degenerate
window distribution; Layer-2 p-values additionally require
≥ 100 finite calibration windows behind the statistic.

**Frames larger than `window_size`** are subsampled (seeded)
to `window_size` before scoring; smaller frames are scored
as-is with a warning (Layer-2 power drops; its α does not).

## 4. Layer 1 — deterministic gates

Findings are rules: an effect size vs a threshold. They carry
`value` and `threshold`, `p_value is None`, and **no
statistical guarantee attaches to them** (SPEC §9-A1). Three
families:

### 4.1 Duplicate rate

Fraction of rows whose identity hash appears ≥ 2 times —
globally and per slice (within-slice: a row counts only if
its duplicate is in the same slice). Baseline: the median
rate over same-size reference windows. A finding fires when
`rate − baseline > excess`.

### 4.2 PSI (column shift)

Population Stability Index of every monitored column against
the reference, globally and per slice (each slice against its
own reference distribution). Numeric columns: reference-decile
bins, collapsing to 2 bins for (near-)constant columns.
Categorical columns: the reference's top-50 categories plus
one "other" bin. Proportions are floored at 1e-4 inside the
PSI sum (`PSI_FLOOR`). A finding fires when the PSI value
exceeds its threshold.

### 4.3 Slice median (unit / range)

Per (slice, numeric column): the slice median, expressed in
robust-scale units — z = |median − reference median| / scale,
with scale = max(1.4826·MAD, IQR/1.349) of the reference slice
(MAD = median absolute deviation; IQR = interquartile range).
A finding fires when z exceeds its threshold. **Constant
columns** (reference scale exactly 0) are handled in §4.4.

### 4.4 Budgeted calibration (default; `budget_layer1=True`)

Fixed thresholds do not compose (≈130 checks fired on up to
30% of clean frames at fixed thresholds in v0.1's evaluation),
so with budgeting on, each family's threshold is calibrated at
`fit()` so its clean any-fire rate sits at its share of
`clean_budget − alpha` (default shares of the 0.01 remainder:
duplicate 0.3, PSI 0.4, median 0.3; overridable per family via
`layer1_budgets`). The construction, per family:

1. **Size ladder.** Calibration runs at every rung of a size
   ladder — `window_size`, then integer halving while the rung
   exceeds 32 (smallest rung in [16, 32]). A scored frame is
   priced at the largest rung ≤ its size; a frame smaller than
   the smallest rung is priced at the smallest rung (its
   thresholds are then conservative in the sampling-noise
   direction, and Layer-2 support floors will exclude most
   per-slice statistics at that size anyway). At each rung,
   `n_budget_windows` windows (default min(`n_windows`, 1000))
   are drawn from the reference: pooled bootstrap draws in
   window mode; in temporal mode, draws *within a single
   reference batch* (the scored unit is a batch). Duplicate
   windows are without-replacement draws (bootstrap resampling
   manufactures duplicates; the duplicate family's
   studentisation carries a finite-population correction,
   capped at f ≤ 0.95).
2. **Studentised family price.** Each finding's statistic is
   studentised by its own scale estimated from the same
   windows (PSI: max(median, (bins−1)/(2·n̄), 1e-4); median:
   max(1.4826·MAD, median nonzero jump, 0.02); duplicate:
   IQR/1.349 with a 0.25/scope spread floor). The family
   threshold component is the (1 − B_family) order statistic
   of the per-window family maxima of the studentised values,
   times the finding's scale.
3. **Per-column floor.** A finding's threshold is at least
   1.25 × the (1 − B_family) order statistic of its own window
   distribution — a finding must clear its own reference tail
   by that fixed quarter, not merely touch the family price.
4. **Between-batch price (temporal fits, v1.4).** With ≥ 4
   reference batches, every statistic is additionally computed
   on each *whole* reference batch and priced with the same
   construction (per-finding scales from the batch values;
   family max over batches; per-column floor at 1.25 × the
   batch order statistic; duplicate excess without FPC —
   batches are whole units). The effective threshold at every
   rung is max(ladder price, batch price). This prices
   batch-to-batch movement of the reference itself, which
   within-batch windows cannot see (duplicate pairs broken by
   subsampling; day-level median wander). With the calendar
   protocols' 10 batches, the batch order statistic at the
   budget level is essentially the reference batches' maximum
   — a coarse price, disclosed here.
5. **Constant columns are in the family (v1.4).** A (slice,
   column) with reference scale 0 contributes its *raw* median
   change |median − reference median| as its family value,
   priced like any other median finding (scale from its window
   and batch change distributions, with no positive floor
   constant). Where the reference never moves the median, the
   price collapses to exactly 0 and the old exact-change
   behaviour is recovered as a special case; where whole
   batches wander, the wander is the price.
6. **Reference-uncertainty allowance (v1.5, A25).** The
   ladder's windows are drawn from the calibration frame
   itself, so their PSI prices only within-sample
   fluctuation; a scored frame is an independent sample and
   the reference's own sampling error widens its PSI null
   by (1 + s_j/n_j) per key (s_j = the key's mean scope
   rows at the rung, n_j = its calibration scope rows).
   Every PSI threshold — the max of the studentised price
   and the per-column floor — is multiplied by that factor
   wherever the between-batch price (item 4) does not run:
   pooled fits, and temporal fits with fewer than 4
   reference batches. Where the batch price runs, it is
   that fit's reference-uncertainty mechanism and the two
   do not stack. The factor is uncapped (it exceeds 2 when
   a rung is larger than the calibration scope) and applies
   to the PSI family only. `layer1_calibration_["psi"]`
   records the form and whether it was applied. Two
   unvalidated edges are recorded in §11: few-batch
   temporal fits price n_j on pooled rows while their
   ladder windows come from single batches, and ≥ 4-batch
   fits carry no 1/n term inside the batch price.

With budgeting **off**, the v0.1 rules bind verbatim: fixed
`psi_threshold` (0.25), `median_z_threshold` (10), duplicate
p95 baseline + `duplicate_excess`, and exact-change for
constant columns.

The user thresholds are **floors only in the unbudgeted path**
(and as the admission screen's rules, §7). In the budgeted
path the calibrated per-column floor governs — the fixed
values sit above real defects on heavy-tailed columns, which
is why A22 demoted them there. `duplicate_excess` remains a
floor in both paths (the calibrated excess is
max(`duplicate_excess`, priced excess)).

### 4.5 Layer 1 does not roll

Layer-1 calibration happens at `fit()` and stays frozen.
`update()` redraws Layer-2 windows and centres only. A stream
whose Layer-1 reference goes stale (seasonal drift against a
January reference is the measured case) needs a fresh `fit()`
on a current reference — see §11. The one exception is
temporal mode's opt-in trailing reference (§7, A32): PSI and
median gates price against the last admitted batches, with
the frozen PSI reported as a drift ledger.

## 5. Layer 2, window mode — the conformal layer

Statistics: per slice, **slice_mean** and **slice_volume**
(share of frame rows). Since v1.6 (A26), slice_mean is the
mean of the **reference-winsorised** target: at `fit()`,
clip bounds are taken from the fit buffer's target values
(the [0.001, 0.999] quantiles, global across slices) and
frozen; every slice_mean — windows, temporal series,
scored frames, the anchor's centre-uncertainty variance —
is computed on values clipped to those bounds. The bounds
are computed only when the buffer holds ≥ 1,000 finite
target values (an empirical gate from the Heart failure
recorded in A26; below it, slice_mean is the raw mean).
The decision rule (v0.3) is an augmented max-T rule:

- Scales are **anchored at fit**: each statistic's window
  distribution over the fit buffer gives its studentising
  scale; scales never re-anchor on a drained rolling buffer.
- Window deviations are **augmented** with centre-uncertainty
  noise (κ = `centre_kappa` = 2, also fixed at fit): the
  centre is known only up to sampling error, and the null
  prices that. The variance in that term is the winsorised
  values' variance, matching the monitored statistic.
- Each statistic's p-value is single-step max-T adjusted
  against the family-max null over the calibration windows;
  flag at `alpha` (default 0.01). Under the null model —
  scored frames exchangeable with calibration windows from
  the same population, centre known up to the κ term — the
  rule bounds P(any Layer-2 flag on a clean frame) at α.
  Exact finite-sample validity under arbitrary drift or
  buffer selection is *not* claimed.
- Statistics enter the family only with fit-time support
  (§3); exclusions are recorded in `layer2_calibration_`,
  never silently tested. A statistic whose window distribution
  is a near-point-mass (largest atom > `l2_max_atom` = 0.90)
  is excluded: a conformal test on a discrete atom manufactures
  significance.
- Rolling recalibration (window mode): `update()` appends to
  the buffer (kept shuffled; oldest rows evicted);
  calibration windows and centres are redrawn at most every
  `recalibrate_every` updates. Scales and κ stay anchored
  (§4.5's asymmetry is deliberate).

## 6. Layer 2, temporal mode — the calendar layer

Entered when `fit()` receives a batch column with ≥
`temporal_min_batches` (8) batches. Layer 2 then models each
statistic's **batch series** (one value per batch, last
`temporal_window` = 60 batches) instead of frame windows:

- **Centre**: a Theil–Sen linear trend over batch index,
  optionally recency-weighted (v0.6: exponential weights with
  half-life `trend_half_life_frac` = 0.25 of the window; the
  effective sample size of the weighted fit is carried
  through the dof accounting), plus a **seasonal term**
  (v0.5): per-phase offsets (period `seasonal_period` = 7)
  estimated by DerSimonian–Laird partial pooling — phases
  with little data or signal shrink toward no offset, and each
  offset's posterior variance widens the prediction factor.
  If the window holds fewer than `seasonal_min_cycles` (2)
  full cycles or a phase is unobserved, the fit is recorded
  as *under-determined* and every report carries the warning.
- **Scale**: the dof-inflated MAD scale of the seasonally
  adjusted residuals (inflation from the statistic's own
  effective sample size and seasonal parameter count). If
  that scale is 0, the fit-window (A11) scale is used; if
  that is also 0 the statistic is excluded ("zero temporal
  residual scale"). There is no residual-sd rung: the shape
  screen below excludes exactly the population it would have
  served (SPEC §9-A24 item 1).
- **Shape screen** (v0.4): a statistic whose adjusted
  residuals are rare-event jumps (sd > `temporal_max_tail_ratio`
  = 5 × MAD scale, or MAD scale 0 with sd > 0) is excluded
  from the temporal family — the trend null's shape assumption
  fails for it; Layer 1 still watches its slice. Since
  v1.1/v1.2 the exclusion is **deferred** per statistic while
  that statistic's drift-guard CUSUM stands tripped: deferral
  is episode-based, capped at `a13_deferral_cap` (3) episodes
  per statistic, an episode ending after
  `a13_deferral_reset_refits` (3) consecutive clean refits;
  deferrals are counted and traceable in the calibration
  record.
- **Family null**: a simulated multivariate-t max-T null.
  Residual vectors are studentised per statistic; their
  correlation is estimated over the complete residual vectors
  in the window (independence if too few), shrunk toward the
  identity; the null's degrees of freedom are
  df = max(N_complete − 2 − ⌈max_j p_eff,j⌉, 3), where
  N_complete is the count of complete residual vectors and
  p_eff,j statistic j's effective seasonal parameter count
  (SPEC §9-A24 item 2). `temporal_sim_draws` (20,000)
  simulated maxima give each new batch's family-adjusted
  p-value against the *predicted* centre at its index.
- **Guarantee language**: this mode is *model-based, not
  conformal*. It assumes the centre follows a linear trend
  plus a stable periodic component over the scoring horizon,
  with stable residual scale and cross-statistic correlation.
  It does not cover changes in the seasonal pattern itself,
  holiday-type exceptions, level shifts, or trend-shape
  changes.

Refits: `admit()` refits eagerly after appending a batch;
`score()` refits lazily only if a mutation set the dirty
flag (SPEC §9-A24 item 6).

**Calendar replay reporting (A28, v1.8).** The backtest
harness's per-injection record (the `Catch`) carries, beside
the catch bits, the injection's *displacement*: the change
in the defect's primary statistic (target-slice target mean
for D-A/D-B/D-C; duplicate rate over the monitored keys,
group-counted as the detector counts it, for D-D;
target-slice secondary median for D-E) between the clean
and injected scored frames, in units of that statistic's
clean-period per-batch sd. The record classifies each cell
in a fixed order — no-op injection (`n_changed` = 0) →
unmeasurable → unsupported support (the slice is below the
matched statistic's floor in the detector's configuration:
slice_mean 10, per-slice median 50, per-slice duplicate
rate 50) → insufficient clean history → constant statistic
→ sub-floor (< 2.0 sd) → genuine miss — and only a plain
measurement carries a reportable `displacement_sd` and a
`sub_floor` verdict; the raw paired value is kept in
`displacement_measured_sd`. `target_slice_rows`,
`n_changed` and `frame_subsampled` make the support and
the subsampling caveat checkable per cell. The full rule
and its revision history are SPEC §9-A28; the current
accounting is EVAL-V18 §2.

**Admission surfacing (A31, v2.0).** Each `Catch` and
`BatchRecord` also carries the batch's admission outcome:
`admission` — "admitted", "forced" (the anti-freeze rule
admitted it over failing screens), "rejected" (a screen
decision under screened admission), "excluded" (kept out
by the clean_only policy; no screen ran), or None for
records a replay did not populate — and `admission_screens`,
the screens that failed for it. A screen rejection is not
a detection event; the CLI incident table appends the
outcome to its note column. The full rule is SPEC §9-A31;
the first readings are EVAL-V20 §2.

## 7. Admission — what may enter calibration

Two policies, by mode:

**Window mode — `update(frame)`.** The unconditional
low-level append: the caller decides acceptance (the
documented protocol is "update on accepted — i.e. unflagged —
frames"). Injected/defected frames must never be updated on;
the backtest harness enforces this mechanically.

**Temporal mode — `admit(frame, report)`.** Screened
admission, one call per scored batch in scoring order. A
batch is admitted iff all of:

1. **No Layer-1 rule floor is violated.** The screen applies
   the *user-set rules*, not score()'s budgeted thresholds:
   PSI > `psi_threshold`, median z > `median_z_threshold`,
   duplicate as flagged, and — the deliberate screen/report
   split (v1.4) — the **exact-change rule for constant
   columns**: a batch whose constant column moved at all is
   rejected even when the move is under the priced reporting
   threshold. Constant keys are identified from the fit-time
   robust baselines, not from finding thresholds. (The screen
   is stricter than the report because budgeted thresholds
   are a stationary-frame calibration; applying them as the
   screen starved temporal calibration on drifting streams —
   measured in v1.3's development runs. The converse is now
   also measured: on the calendar streams the fixed floors
   are themselves tighter than the budgeted prices and
   reject every batch — item 15, EVAL-V21/V22. An
   experimental multiplier,
   `experimental_screen_budget_multiplier`, relaxes a
   PSI/median finding's screen limit to max(floor,
   m x budgeted); it is off by default and was evaluated
   negatively at m=2 in EVAL-V22. A flagged swap_pair
   finding also fires this screen, via a pre-existing
   catch-all — it bypasses floors and multiplier alike.)
2. **Layer-2 deviation within bound**: the batch's largest
   studentised Layer-2 deviation ≤ `admission_z` (6.0).
3. **Drift guard not tripped** (v0.7, `drift_guard=True`):
   per-statistic two-sided cumulative-sum (CUSUM) charts (allowance
   `drift_guard_k` = 0.5, threshold `drift_guard_h` = 5.0)
   over the signed Layer-2 deviations, advanced on *every
   scored batch* (the evidence stream is scored batches, not
   admitted ones). This catches the slow-drift absorption the
   per-batch screens cannot: individually admissible batches
   that collectively walk the centre away. A forced admission
   (below) **re-baselines** the guard — the accepted level
   becomes the new baseline (v0.8; without this, one trip on
   a trending stream locked admission forever). The optional
   FIR (finite-impulse-response) head start
   (`experimental_drift_guard_head_start`,
   default off) seeds the sums at fit from the calibration
   window's own trend residuals, so a drift already under way
   at fit is not absorbed from a standing start; its measured
   trade-off (halves cold-start absorption, breaks the
   calendar bound on trending streams — EVAL-V09) is why it
   is opt-in.

**Forced admission**: after `admission_max_gap` (10)
consecutive rejections, the next batch is admitted regardless
(event logged), so calibration staleness is bounded under any
stream. Every decision is recorded in `admission_log_` with
its reasons (gates fired, max deviation, guard state).
Since v2.0 (A31) a rejection also records
`rejection_screens` — every screen that failed
("probation", "gates", "deviation", "drift_guard";
when "probation" is present it is the deciding screen
and the rest also failed) — and a forced admission
records `overridden_screens` when it overrode a
failing screen. While start-up probation is active,
score reports carry a warning naming the state, the
decisions taken and remaining, and the decisions
since the last admission. Probation and its warning
follow the `admit()` path: a caller driving the
detector through `update()` never advances the
window (and would keep seeing the warning), because
the window counts admission decisions.

**Start-up admission probation** (v1.9, SPEC §9-A29/A30;
opt-in, `admission_probation_batches` default 0): during
the first N `admit()` calls after a temporal `fit()`, a
batch is rejected whatever the screens say (the ungated
form, the default flavour) or, with
`probation_flag_gated=True`, only if its score report
carries a finding. The drift guard still advances on
probation batches; decisions are logged with
`probation: True`. In the ungated form probation
rejections leave the anti-freeze counter untouched, so
the start-up staleness bound is the window plus
`admission_max_gap` (20 batches at the committed
values), and only the window's rejections are marked
probation. In the flag-gated form the counter is live
for ordinary screen rejections inside the window, a
forced admission can fire there, and a flagged batch
arriving with the counter at the gap has its forced
admission cancelled without the counter resetting.
Probation is armed by `fit()` only — it is designed
for fit-once-then-stream use; a caller that refits
more often than the window re-arms it every time. Both
forms pass the cold-start gate (§11) and both break
the January clean bound, which is why they are opt-in
(EVAL-V19). The experimental switch
`experimental_probation_guard_advance=False` combined
with ungated probation reproduces the v1.0 freeze
baseline (the guard does not advance in-window) for
evaluation; it has no effect in the flag-gated form.

**Temporal series stride** (v2.3, SPEC §9-A34;
opt-in, `temporal_series_stride_batches` default 1):
a temporal point joins the series only when its
batch index is at least the stride after the last
appended point's — a forced admission always
appends. The stride sets the trend null's sampling
spacing in batch time rather than by admission
density: at stride 11 (= `admission_max_gap + 1`,
the starved streams' forced cadence) the starved
streams' series are unchanged, while under dense
admission it removes most of the statistical
clean-rate inflation that dense admission causes
(EVAL-V23). It ships opt-in; the joint stride/screen
decision was taken in Loop 3 round 1 (EVAL-V25):
both guard arms failed the committed criteria, so
neither the stride nor the multiplier became a
default.

**Trailing Layer-1 reference** (v2.1, SPEC §9-A32;
opt-in, `layer1_trailing_batches` default 0): in
temporal mode, PSI and slice_median gates price
against a reference pooled from the last W admitted
batches (bin counts on the fit bins; median baselines
from pooled row reservoirs), initialised from the
calibration batches and appended on screened
admissions. The frozen-reference PSI is reported on
each score report as `drift_ledger` (per-column
level at 1x/2x/4x its fit threshold; transitions in
`ledger_events_`); ledger entries never flag, and
the ledger covers global keys only. With the window
on, the admission screen's PSI/median inputs are the
report's trailing values (the duplicate gate's input
stays frozen). On streams where the screen admits
nothing (item 15), the window is fed by forced
admissions only.

**One experimental Layer-1 reference mechanism
(v2.12, §9-A43; default-off; evaluated in
EVAL-V32, negative, not a default).** (x)
*Season-matched references*
(`experimental_layer1_season_match`: 0 off,
1 per-weekday classes, 2 weekday/weekend):
temporal fits with date-parsed labels and
period 7 calibrate Layer 1 per weekday class
(pooled bin edges, class proportions, class
baselines and ladder bundles; duplicates stay
pooled), and a scored batch is priced against
its own class, taking precedence over the
trailing window. Evaluated at COMP7A/COMP7B:
every stream's clean rates worsened (Power
gates 0.128 → 0.988 / 0.349) — the measurement
is confounded (frozen fit-window references
replaced the updating trailing reference), the
probe had shown weekday mismatch is not
Power's main driver, and the committed
mechanism clause on weekend flags failed as
committed. D1 remains open; the untested
variant is a season-matched trailing window.
(Loop 6 round 2 closed D1 as a known
limit on the fit-window lever — item
(xvi); the trailing variant remains
untested.)

**One experimental start-up judgement flavour
(v2.15, §9-A46; default-off; evaluated in
EVAL-V35, negative, not a default).** (xii)
*Changepoint judgement*
(`experimental_startup_changepoint_judgement`):
the A40 buffer's judgement fits a single step
per temporal key (known-centre z-form,
T(τ) = |Σ_{i≥τ} z_i| / sqrt(W − τ), cutoff
3.5) instead of the guard CUSUM; batches
before the latest stepped key's τ are
pre-baseline (not admitted, on the time axis),
the rest are replayed as the baseline.
Evaluated at COMP9 after its gate (a
no-excision control) passed: the demo's D-A
is still lost, the ramp cell overshoots its
band, and COMP5's January gain is gone; Bike
keeps its D-A. D3 remains open.

**One experimental evidence-accumulation mechanism
(v2.13, §9-A44; default-off; evaluated in
EVAL-V33, negative at the committed bound, not
a default).** (xi) *Temporal e-detector*
(`experimental_temporal_edetector`): a
Shiryaev–Roberts accumulator over the temporal
family's p-values (Bonferroni batch p-value,
κ = 0.5 calibrator, threshold c = 1/0.0747
derived from the tripwire bound, restart after
alarm) gates statistical flagging; the ACI is
inert while it is on. Evaluated at COMP8: the
extended rate fell 0.2469 → 0.1358 (bound
0.0747; the ACI reached 0.1111) and every
calendar catch was kept, but the bound still
fails and the demo loses its D-A (silent
alarms — crossings with no finding to report —
spend the accumulated evidence). D2 remained
open at A44; it is resolved by the A48
mechanisms below, at their compositions.

**Three experimental tripwire mechanisms
(v2.17, §9-A48; default-off/unset; evaluated in
EVAL-V37, not defaults).** (xiv) *Hold, episode
hold, and the threshold parameter* (all require
`experimental_temporal_edetector`):
`experimental_edetect_hold` — a crossing on a
batch with no reportable finding (no temporal
finding flagged at the family alpha) neither
alarms nor resets; R is capped at c and the
alarm fires on the next reportable batch; and
the batch p-value drops the Bonferroni factor
(the incoming p-values are verified max-T
adjusted in code, so the factor priced the
family twice). `experimental_edetect_episode_hold`
— after an alarm, the batch's flagged keys are
out of control: the accumulator's inputs are
computed over live keys only, a batch flagging
exclusively out-of-control keys logs a
never-flagging `edetect_episode_ongoing` event
and counts no alert, and the next admitted
batch re-baselines (closing the episode on the
record with its duration in scored batches;
onset/ongoing/closed ledger events carry the
episode's keys and ongoing-day count).
`experimental_edetect_c` — a threshold override
(None keeps c = 1/0.0747). Evaluated as a
ladder on the extended stream (alerts):
hold+K-drop alone (COMP11) 15 — worse than
COMP8's 11, the ablation assigning +1/+2/+1;
+ episode hold (COMP12) **6, the committed
bound met** (the January burst is one 10-day
episode: 1 onset, 7 ongoing days); + c = 36
at the owner's accepted 0.05 level (COMP13)
6 again — the rise moved no other measured
count. Demo 5/5 at COMP11–13 under the old
any-flag counting (under the owner's honest
counting, adopted in Loop 6, the demo scores
2/5 — EVAL-V38 §4, which also supersedes
§3b's day-25 sentence; see the errata
appended to EVAL-V37); Bike improves
down the ladder; the kill rule holds. D2 is
resolved at COMP12/13 under the owner's
approved onset counting, durations reported
alongside (EVAL-V37 §3b). Two costs of the
episode hold were first scored in Loop 6:
Bike's D-E catch and Bike D-D's
target-slice flag are lost from COMP12 on
(EVAL-V38 §3).

**The in-window clock repair and the
no-judgement candidate (v2.18, §9-A49;
evaluated in EVAL-V38, not defaults).**
(xv) *In-window clock repair* (no switch):
buffered batches now consume their time
index as they are buffered, so the k-th
in-window batch is scored at t0 + k
instead of against the null extrapolated
to the frozen t0; the judgement recovers
the window start as next_t − W and
proceeds as before. The A40/A46/A47
judgements' recorded numbers were taken
with the stale clock and will not
reproduce exactly (EVAL-V38 §5). *The
candidate going forward (COMP14)* is
COMP13's configuration with no start-up
buffer, no excision and no judgement of
any flavour — the owner's Loop 6
decision; the judgement machinery stays
in the codebase as opt-in history.
Evaluated against the committed
close-out criteria (C-V38-3): COMP14
reproduces COMP13 on every compared
cell, the ramp sits at COMP4's exact
value and the kill rule holds, but the
demo scores 2/5 under the honest
counting (the committed bar was ≥ 4/5;
two of A49's named keys do not exist —
see the erratum at A49) and Bike's D-E
catch is lost to the episode hold.
Under C-V38-5 D3 stays open; the two
failing clauses are the owner's to
settle (EVAL-V38 §7).

**The fit-window curve and the D1
closure (v2.19, §9-A50; evaluated in
EVAL-V39, not defaults).** (xvi) *The
fit-window curve* (a measurement, no
switch): the COMP4 construction replayed
with `calibration_batches` ∈ {10, 20, 30}
on all four calendar streams. Power —
the D1 stream — worsens monotonically
(0.1279 → 0.1420 → 0.1908; on matched
records the combined flags rise
20 → 22 → 29, the rise in the temporal
family's flags while the gates flags
halve, 20 → 10 → 10); Bike loses all
three target-slice catches at the longer
windows and Retail loses D-D at 30;
Retail's own rate improves on matched
records (15 → 7 → 5 flags). Under the
owner's committed verdict rule, **D1 is
closed as a documented known limit** for
the joint lever at this construction,
single seed: no fit-window length at
the COMP4 construction brings Power to
its ≤ 0.10 bound, and lengthening costs
catches. Decoupling the window across
the temporal fit, the Layer-1 pool and
the simulated null was not measured and
is the first candidate if the owner
reopens D1; the season-matched trailing
variant recorded at A43 also remains
untested. The shipped default window
(10) does not change.

**The D3 re-specification and closure
(v2.20, §9-A51; evaluated in EVAL-V40,
not defaults).** (xvii) *The own-key
predicate* (a scoring rule, no code):
A49's demo and calendar-catch clauses
are re-specified so a defect counts as
caught only when a flagged finding sits
on its own slice and column with a
finite value and the same key is not
flagged that day in the leave-one-out
replay; D-A is unscored as a documented
detection limit, and a start-up
placement clause puts each defect alone
at the first scored batch. Measured at
COMP15 (= COMP14's configuration; no
detector code changed): the four
scoreable defects are caught warm and
at start-up, the calendar containment
holds on every stream, and the battery
matches v2.19 — D3 is closed under A51,
RATIFIED by the owner on 2026-12-07
(the re-specification post-dates the
(b′) outcome; the A49 FAIL is superseded
as the standing verdict). The closure's limits are
part of the record: the scored clauses
do not distinguish COMP15 from COMP4,
every demo catch is gates-carried, half
the calendar cells are unsupported, and
the predicate scores Bike D-D — detected
through a global finding — unsupported.

**The three-window rule and the D1
limit restated (v2.22, §9-A53; an owner
decision, no code, not defaults).**
(xix) *The three-window rule* (a
scoring rule for the ≤ 0.10 calendar
clean-rate bound): a stream passes the
bound only if, across at least 3
independent windows, the median
combined clean rate is ≤ 0.10 and no
single window exceeds 0.20; a stream
measured on fewer than 3 windows is
provisional — not yet judged — under
these terms. The owner chose these
terms on 2026-12-07 from the three
dispositions EVAL-V41 §8 offered
(change the bound's terms, proposal A).
Applied to Power, the only stream with
four windows measured (2008: 0.1279;
2007: 0.2518 pooled; 2009: 0.6159
pooled; 2010: 0.5141 pooled), the
median is ≈ 0.383 and three windows
breach the 0.20 ceiling — **Power fails
under the new terms too, and D1 stays
closed as a documented known limit**,
with the documented limit now the
measured range (0.1279 on the 2008
development window; 0.25–0.62 pooled on
held-out years). The EVAL-V41 §8
statement recorded as PROPOSED is
disposed of by this decision — not
adopted as written, not left dangling;
its held-out range is carried into the
standing statement in A53. Knock-on:
Bike, Air and Retail were each measured
on a single window, so their clean-rate
verdicts are provisional under A53
until each has 3 windows measured (a
named open item, the multi-window
campaign; not measured by A53).

**One experimental control mechanism (v2.10, §9-A41;
default-off; evaluated in EVAL-V30, not a default).**
(ix) *Temporal ACI* (`experimental_temporal_aci`):
the temporal Layer-2 findings flag at an adjusted
level instead of alpha; after each scored batch the
level moves by gamma 0.005 x (alpha - err), err the
batch's any-statistical-flag indicator, clipped to
[0.0005, 0.05]; the level resets at fit and persists
across temporal refits. Evaluated: the extended Q1
rate fell 0.247 → 0.111 (bound 0.075; the alerts
concentrate in a burst over scored days 12–26) and
Bike lost its D-A catch.

**One experimental start-up mechanism (v2.9, §9-A40;
default-off; evaluated in EVAL-V29, not a default).**
(viii) *Start-up buffer*
(`experimental_startup_buffer_batches` = W): the first
W scored batches of a temporal stream are held, then
judged as a sequence against the frozen fit
extrapolation (a CUSUM with the guard's k/h and the
A18 head start over standardised residuals); the
prefix before the first trip is replayed through
admit(), the rest excised and logged. Evaluated: the
judgement excised 7–9 of 10 batches on every measured
real start-up, and excised batches consume no time
index, so the series clock lags by the excision count
for the rest of the stream — a design defect, recorded
in EVAL-V29. The lag half was fixed at v2.14
(§9-A45): excised batches now consume their index
(next_t = t0 + W at judgement), which recovered
Bike's D-A; the demo's D-A is still lost and the
ramp guard-on cell still inverts, so the judgement
itself is round 5's subject (A46). A sibling defect
was recorded alongside: in-window batches are scored against
the null extrapolated to t0 (the clock is frozen
during the window) — repaired at v2.18 (§9-A49,
item (xv) above). Loop 4 round 5 (v2.15,
EVAL-V35) gated the changepoint judgement on a
no-excision control (which recovered the demo's
D-A and the ramp cell, proving the excision was
the cause), built it, and evaluated it at COMP9:
negative — the demo's D-A is still lost (the
judgement cuts at τ=3 on volume keys), the ramp
cell overshoots its band, and COMP5's January
gain is gone; Bike keeps its D-A. D3 remains
open; the untested options are recorded in
EVAL-V35 §7.

**One experimental start-up re-anchor flavour
(v2.16, §9-A47; default-off; evaluated in
EVAL-V36, negative as a D3 fix, not a default).**
(xiii) *Retrospective re-anchor*
(`experimental_startup_reanchor`, requires
`experimental_startup_buffer_batches` > 0;
governs over the A40/A46 buffer judgements
when on): admission during the window is live
and exactly as without the buffer; at the end
of the W-th admitted batch, one retrospective
decision tests the combined fit + window
points per temporal key for a single step
(Pettitt's |U_τ| family maximum over keys and
splits, priced by joint permutation within
seasonal-phase class at the family alpha;
Mann–Kendall trend check on the post-step
segment, priced by unrestricted joint
permutation). On a fire (step found, segment
≥ `temporal_min_batches`, no significant
trend) every key's series is rebuilt from
t ≥ t_base, guard/shadow/e-detector state
returns to its fit-time values, the temporal
fit is redone, and a never-flagging
`startup_reanchor` ledger event is logged;
on no fire the run is byte-identical to the
switch being off. At COMP10 it fired only on
the TLC family — on a step inside the fit
days — removing the stale-anchor artefact
(demo clean flags eliminated; extended rate
0.2469 → 0.0123 as a side effect) while the
demo D-A clause and the ramp clause both
failed as committed: the D-A "catch" is the
artefact itself (EVAL-V36 probe 1), and the
ramp's early rise entered the ramped key's
own rebuilt baseline. D3 remains open.

**Two experimental between-batch pricing mechanisms
(v2.8, §9-A39; both default-off; evaluated in EVAL-V28,
neither a default).** (vi) *Between-batch report
pricing* (`layer1_between_batch_pricing`, temporal
only): at fit, each calibration batch is scored through
the Layer-1 path against the pooled reference and each
PSI / slice_median finding's price is the q95 of its
value across batches, frozen at fit; a finding flags
only above max(its calibrated threshold, its price),
its recorded threshold unchanged. Evaluated: never
binds (zero scored findings between threshold and
price across 63 priced keys on Power). (vii) *Priced
veto* (`experimental_screen_priced_veto`): a constant
key's screen veto fires only beyond the largest
excursion of its per-batch levels from the fit level
(price 0 for a truly constant key — the exact rule).
Evaluated: passes the kill rule on Bike and Power at
the round-4 composition.

**Two experimental guard/shadow mechanisms (v2.7,
§9-A38; both default-off; evaluated in EVAL-V27, neither a
default).** (iv) *Guard self-pricing*
(`experimental_guard_self_pricing`): per drift-guard
key, the consumed deviation is divided by
w = MAD × sqrt(LRV) of the key's own consumed-deviation
history (past ≤120, no widening before 16 points, floor
1.0, cap 4.0); the switch acts in window mode too
(untested there). (v) *Predominant shadow*
(`experimental_shadow_predominant`): with the shadow
level on, adoption takes the most frequent level in the
last 2K observed levels (count ≥ K, ties to the most
recent) instead of K consecutive.

**Three experimental admission-side mechanisms (v2.6,
§9-A37; all default-off; evaluated in EVAL-V26, none a
default).** (i) *Shadow level*
(`experimental_shadow_level_k` = K > 0): for constant
median keys, the screen tracks the key's observed level
over scored batches; a level persisted for K consecutive
batches is adopted as the key's admission reference (the
report keeps pricing the fit baseline), the guard
re-baselines at adoption, and the adoption is recorded
in the admission log and `ledger_events_`. (ii)
*Trailing span* (`layer1_trailing_span_batches` = S > 0):
the trailing window is the admitted batches inside a
span of S batch-steps (t > t_now − S) instead of A32's
count cap; when both are set the span governs; an empty
span window falls back to the frozen reference for that
score. (iii) *Guard re-centring*
(`experimental_guard_recentering`): at each guard
re-baseline, the accepted level is recorded per
statistic as the re-baselining batch's raw value, and
the guard thereafter consumes
(x − v_accepted)/(scale × factor) — the centre cancels —
until the next re-baseline; in window mode it falls
back to a fixed z offset (A37's correction note).

On admission, the batch's rows append to the rolling buffer
and its statistic vector appends to the temporal series at
its time index (phase fixed by cadence extrapolation before
the append), and the temporal null refits (§6).

## 8. Localisation and pair recovery

Findings name the slice responsible; localisation is by
per-slice test, never by contrast argmin (contrast statistics
tie by construction under complement coupling — pilot
evidence, §12).

**The swap problem.** A marginal-preserving swap (rows'
targets exchanged between two slices) displaces both slices
in opposite directions; per-slice naming picks the
more-displaced one, which is systematically the *smaller*
pool partner — so target-named power for swaps measured
0.000 on three of four development datasets in v1.2 even
though the swap was detected (any-flag up to 0.88).

**Pair recovery (v1.3).** When a slice's target displacement
is flagged and another slice shows an opposite-signed
displacement whose pooled sum with the first cancels (the
swap signature), a `swap_pair` finding names both slices
(`Finding.pair`, `ScoreReport.flagged_pairs`). Two tiers:

- **Tier 1 (statistical)**: rides on a flagged slice_mean
  finding; carries the anchor's p-value.
- **Tier 2 (gates)**: covers detection by the gates layer
  that the statistical layer did not name — rides on the
  slice's flagged target-column PSI finding; `p_value` is
  None and the finding's value is the smaller of the two
  slices' target-column PSI values.

A pair finding is a localisation annotation on an existing
detection: it is emitted only when a per-slice finding
already flags, and it never changes `any_flag` or
`flagged_slices`. Non-swap defects keep per-slice naming.

The pairing rule's constants (A22, recorded here per SPEC
§9-A24): the anchor is the flagged slice; a partner must be
opposite-signed, and is chosen as the slice whose raw
displacement best cancels the anchor's in the pair's pooled
sum (pooled displacements weighted by the slices' frame
shares; cancellation ratio = |pooled sum| / larger pooled
displacement). Primary acceptance: partner |z| ≥ 1.0 with
ratio ≤ 0.65 (magnitude balance — a swap's two pooled
displacements are equal in expectation). Second chance:
|z| ≥ 0.5 with ratio ≤ 0.85 (the larger pool member's
displacement can be genuinely sub-1σ on a real swap;
one-sided defects' noise candidates sit at ratio ≈ 0.99 and
stay blocked). Tier 2 fires only when *exactly two* slices
have flagged target-column PSI findings, neither already
tier-1 paired, and their mean deviations are not
contradictory (same-signed with both |z| ≥ 1.0).

**Duplicate attribution** is deliberately double-covered:
the Layer-1 duplicate rule (counts) and Layer 2's
slice-volume statistic (shares) see different aspects of a
duplication defect; the evaluation decomposes D-D credit
between them rather than assigning it to one layer.

## 9. Assumptions (consolidated)

1. The reference is clean and representative of the stream's
   *in-control* state, including its batch-to-batch movement
   (temporal Layer-1 pricing is only as good as the reference
   batches' span).
2. Window mode: scored frames are exchangeable with
   calibration windows from the same population, up to the κ
   centre-uncertainty term. Rolling admission selects the
   buffer; the guarantee is stated against the buffer's
   population, not the stream's.
3. Temporal mode: per-statistic centres follow a linear
   trend + stable periodic component; residual scale and
   cross-statistic correlation are stable over the horizon;
   batches arrive in time order at a roughly regular cadence
   (phases are assigned by cadence extrapolation).
4. Slices are the monitoring unit: a defect confined to a
   sub-slice population too small to move any slice statistic
   past its support floor is out of scope by construction.
5. Duplicate identity is exact (keys or full-row equality);
   near-duplicates are not duplicates.
6. Layer 1's budgets are *allocations of an empirical fire
   rate under the reference's own variability*, not
   probabilities about the scored stream.

## 10. Parameters and implementation constants

Constructor parameters (defaults): `partition_col`,
`target_col` (required); `alpha` 0.01; `window_size` 10,000;
`n_windows` 2,000; `seed` 0; `min_slice_rows` 10;
`recalibrate_every` 25. Layer-1 rules: `psi_threshold` 0.25,
`duplicate_excess` 0.005, `median_z_threshold` 10.0,
`duplicate_keys` None. Budgeting: `clean_budget` 0.02,
`budget_layer1` True, `layer1_budgets` None (family shares
0.3/0.4/0.3 of `clean_budget − alpha`), `n_budget_windows`
None → min(`n_windows`, 1000), support floors 200/50/50.
Keys: `keys_monitored` True. Layer 2: `centre_kappa` 2.0,
`l2_min_slice_rows` 100, `l2_max_atom` 0.90. Temporal:
`temporal_min_batches` 8, `temporal_window` 60,
`temporal_sim_draws` 20,000, `temporal_max_tail_ratio` 5.0,
`seasonal_period` 7, `seasonal_min_cycles` 2.0,
`trend_half_life_frac` 0.25. Admission: `admission_z` 6.0,
`admission_max_gap` 10, `drift_guard` True,
`drift_guard_k` 0.5, `drift_guard_h` 5.0,
`experimental_drift_guard_head_start` False,
`admission_probation_batches` 0, `probation_flag_gated`
False, `experimental_probation_guard_advance` True,
`layer1_trailing_batches` 0,
`experimental_screen_budget_multiplier` None (must be
>= 1 when set), `temporal_series_stride_batches` 1
(must be >= 1), `experimental_guard_reset_on_
admission` False (v2.5, §9-A36: while a guard trip
is outstanding, any admission re-baselines the
guard, not only a forced one; evaluated in
EVAL-V25, not a default),
`experimental_shadow_level_k` 0 (v2.6, §9-A37:
adopt a constant key's persistent new level for
admission after K consecutive batches; evaluated
in EVAL-V26, not a default),
`layer1_trailing_span_batches` 0 (v2.6, §9-A37:
the trailing Layer-1 window defined by calendar
span instead of count; empty span window falls
back to the frozen reference; EVAL-V26),
`experimental_guard_recentering` False (v2.6,
§9-A37: price the guard's deviations against the
level the last re-baseline accepted; EVAL-V26).
`experimental_guard_self_pricing` False (v2.7,
§9-A38: divide each guard key's consumed deviation
by the MAD x sqrt(LRV) of its own history;
EVAL-V27),
`experimental_shadow_predominant` False (v2.7,
§9-A38: shadow adoption by predominant level over
the last 2K observations; EVAL-V27).
`layer1_between_batch_pricing` False (v2.8,
§9-A39: Layer-1 findings priced by the q95 of
their value across calibration batches; EVAL-V28),
`experimental_screen_priced_veto` False (v2.8,
§9-A39: the constant-key veto priced by the key's
calibration excursion range; EVAL-V28).
`experimental_startup_buffer_batches` 0 (v2.9,
§9-A40: hold and retrospectively judge the first
W scored batches; EVAL-V29).
`experimental_temporal_aci` False (v2.10, §9-A41:
the temporal Layer-2 level under ACI control;
EVAL-V30).
Implementation constants
for A32: trailing row reservoirs cap at 128 values per
(slice, column) per admitted batch, stride-sampled;
ledger levels cut at 1x/2x/4x the fit threshold.
Deferral:
`a13_guard_gating` True, `a13_deferral_cap` 3,
`a13_deferral_reset_refits` 3.

Implementation constants (fixed in code; recorded in SPEC
§9-A24 item 3): duplicate spread floor 0.25/scope; FPC cap
0.95; ≥ 100 finite calibration windows before a window-mode
p-value is computed (and before a statistic counts toward
the admission deviation screen); per-column floor multiplier
1.25; `PSI_FLOOR` 1e-4; categorical PSI top-50 + "other";
numeric PSI decile bins with 2-bin fallback; size-ladder
halving while the rung exceeds 32; batch-date parsing (≥ 8
chars with a `-` or `/` separator, else positional phases);
family budget weights 0.3/0.4/0.3.

## 11. Known limitations (as of v2.11)

- **Calendar clean bounds are per-stream, and admission
  starves on three of them.** The 0.05 clean bound is the
  frame protocol's claim (exchangeability with the
  reference). Under the temporal protocol at shipped
  defaults the development streams measure: Bike 0.152,
  Power 0.204 (CI 0.150–0.271, n=167), Air 0.095, Retail
  0.296 combined clean. On Bike, Power and Air the
  admission gate screen (fixed rule floors) rejects every
  batch, so calibration — Layer-2's buffer, the guard's
  baseline, any rolling reference — is refreshed only by
  forced admission every 11th batch (register item 15);
  every calendar number on those streams was measured
  under that stride-11 calibration. Loop 3 round 1
  (v2.5, EVAL-V25) evaluated the budgeted screen at
  m=2 with the stride as a default candidate in two
  guard arms: both failed the committed kill rule
  and calendar budget (Power's non-forced share
  0.105; Bike/Power combined 0.148–0.175), so item
  15 stays open; the round pinned the failure to
  three stacked causes (frozen-reference report
  gates; the constant-key exact-change rule, which
  is involved in 93 of Power's 94 gates-involved
  rejections; the guard's bounded contribution,
  ceiling 0.378) — see EVAL-V25 §4. Loop 3 round 2
  (v2.6, EVAL-V26) evaluated the composition built on
  that pin (shadow level + trailing span + guard
  re-centring, §7): Bike passed the kill rule and the
  budget for the first time (share 0.602, combined
  0.092), but Power failed both (0.157, 0.168) and the
  extended-calendar tripwire vetoed the configuration
  (0.247 vs a 0.075 bound; the round-1 base
  configuration alone measures 0.148 there), so
  nothing became a default and item 15 stays open.
  Round 2's pins: on Power the drift guard is the
  binding screen (guard-involved rejections 118 of
  133; re-centring measured harmful there — its
  anchor is a single screen-failing batch); the gates
  side is nearly solved alone (gates-alone rejections
  43 → 15) and the residual is flickering constant
  keys plus the gates+guard conjunction; on Power
  the span window never trails (fit 10 + 172 scored
  < 308), so its report-gates floor is not a
  staleness artefact. Loop 3 round 3 (v2.7,
  EVAL-V27) evaluated guard self-pricing plus the
  predominant shadow (§7): Bike meets the kill rule,
  the movement bound and the budget (share 0.832,
  combined 0.047); Power improved most of any round
  (share 0.471, guard-involved 118 → 45) but misses
  the kill rule by five admissions and the budget on
  its report gates alone (0.140), and the extended
  tripwire still vetoes the configuration (0.247).
  Item 15 stays open; its remaining blockers are
  both Layer 1 report-side — the report gates'
  thresholds and the screen's any-change constant-key
  veto (41 gates-alone rejections, 39 exact-change). Loop 3 round 4 (v2.8,
  EVAL-V28) evaluated between-batch pricing at both
  surfaces (§7): the priced veto passes the kill rule
  on Bike AND Power for the first time (shares 0.832 /
  0.517, Power's margin 3 batches), but Power still
  misses the budget on its report gates (0.128) and
  the extended tripwire still vetoes the configuration
  (0.247), so nothing became a default and item 15
  stays open. The report-side batch pricing never
  binds (zero scored findings between threshold and
  price); the veto's release converted at ~1 in 3,
  the guard becoming the binding screen again
  (guard-alone 40 → 57). Loop 3 round 6 (v2.10,
  EVAL-V30) evaluated ACI control of the temporal
  Layer-2 level (§7): the extended tripwire rate
  fell 0.247 → 0.111 but still misses its 0.075
  bound (alerts concentrated in a burst over
  scored days 12–26; the level pins at its floor),
  and Bike lost its D-A catch at the configuration,
  so nothing became a default. Item 15 ends Loop 3
  open on two axes: the Power budget (no
  non-circular candidate remains) and the extended
  tripwire (a mechanism that moved it, with the
  burst and the catch cost unpriced). The opt-in trailing
  Layer-1 reference (§7) measures Bike 0.046, Air 0.049,
  Power 0.198, Retail 0.282 on the same streams. Calendar
  mode is a trending-stream monitor, not a set-and-forget
  daily alarm at the configured budget. Loop 4 round 1
  (v2.11, EVAL-V31) split Power's clean gates rate at
  COMP4 by weekday: the excess is a weekend effect
  (Sat 0.167, Sun 0.292 against a 0.076 Mon–Fri rate;
  Monday is not elevated), supporting the
  season-matched-reference direction (A43) — narrow
  support (20 flags), recorded with its qualifications
  in EVAL-V31 §2. Loop 4 round 3 (v2.13,
  EVAL-V33) evaluated the e-detector (§7) on the
  tripwire axis: the extended rate fell to
  0.1358 — still above the 0.0747 bound — with
  every calendar catch kept and the demo's D-A
  lost; the bound's re-expression in
  expected-rate terms is the user's decision.
  Loop 4 round 2 (v2.12, EVAL-V32)
  built and evaluated it: negative at both modes
  (Power gates 0.349 / 0.988 at COMP7B/COMP7A),
  confounded by the frozen-vs-trailing reference
  swap, and the pre-build probe showed the excess
  is mostly constant-key steps and Sub_metering_2
  drift rather than weekday mismatch. D1 stays
  open; the untested variant is a season-matched
  trailing window. (Closed as a documented
  known limit at v2.19 on the fit-window
  lever, §7 item (xvi); the trailing variant
  remains untested.)
- **Evidence base.** v1.2's four-dataset campaign is
  genuinely held-out. v1.3's and v1.4's results on the same
  four datasets are **development-set** (their replicates
  informed A22's and A23's constants). A second wave
  (Heart, Retail, Air Quality, SECOM) was genuinely
  held-out for v1.4.0 exactly as shipped; v1.5's results
  on those four are development-set (their v1.4 failures
  informed A25). No detection rate is claimed for held-out
  data for v1.3+; all detection evidence for the current
  code is in-sample or development-set.
- **Small-support PSI tails — largely closed at v1.5.**
  The studentised price underestimated skewed, small-support
  PSI distributions because it lacked the reference's own
  sampling error; the reference-uncertainty allowance
  (§4.4 item 6) prices that component and the development
  frame battery's clean exceptions closed with it (Bike
  0.145 → 0.000, Credit 0.065 → 0.010, wave-2 SECOM
  0.240 → 0.000, all development-set). What remains is the
  allowance's own unvalidated edges: in temporal fits with
  fewer than 4 reference batches, n_j is the pooled
  calibration rows while the ladder windows come from
  single batches, so (1 + s_j/n_j) may under-price there;
  and where the batch price runs (≥ 4 batches), the batch
  values carry no separate 1/n term. Neither edge has a
  battery case yet.
- **Winsorised-mean limits (v1.6, A26).** A defect confined
  to the target's tail beyond the reference's 99.9th
  percentile is damped by construction. Fits with fewer
  than 1,000 finite reference values keep the raw mean and
  its unseen-extreme exposure in full (Heart, SECOM); the
  gate's 1,000–10,000 band is unvalidated. Frozen bounds
  saturate if a level drifts past them under rolling
  recalibration.
- **Layer-2 centre offsets on heavy tails.** The window
  null's centre-uncertainty term is a Gaussian shift
  (κ·var/n); on heavy-tailed targets a slice's
  sample-to-sample centre offset can run several priced-sd
  (Retail's Cyprus: offset 2.29 scale units vs a priced
  0.65), leaving a residual clean rate (Retail frame
  any_stat 0.020 at v1.6, inside the 0.05 bound but not at
  the family's nominal share). The winsorisation does not
  address it — Cyprus's rows sit inside the clip bounds.
  The v1.7 experiment (A27) showed the percentile-
  bootstrap form prices the same plug-in variance and
  also fails; the unpriced term is the variance's own
  error under tail under-draw. Untested candidates: a
  studentised bootstrap (bootstrap-t) of the centre, or
  a tail-count upper bound on the large-row share. The
  construction is pinned as a strict xfail
  (test_v17_empirical_centre.py), at a stress-case
  reference draw (~0.4% of draws).
- **Swap boundary.** When the two pool slices' target means
  are within ~2% of each other, a swap moves almost nothing
  anywhere: detection itself is weak and pair recovery reads
  0.090 (Bank). This is an information boundary, not a tuning
  gap.
- **Temporal clean rate is distributional across seeds.**
  The v1.2 loop measured a median January clean rate of
  0.074 with 2/10 seeds breaching 0.10; the criterion is met
  at the committed seed, not uniformly.
- **Cold-start absorption** (strict xfail since v0.9): a
  drift already under way inside the calibration window can
  be absorbed as the trend; the head-start option halves it
  at a measured cost elsewhere (§7). Start-up admission
  probation (v1.9, §7) passes the C13+ cell in both forms
  but ships opt-in: on the January stream each form's
  clean rate is 0.1429 against the 0.10 bound — one
  withheld batch holds the centre behind a genuine
  recovery and the guard's rejection lockout does the
  rest (EVAL-V19 §5). Register item 4 stays open; the
  named successor direction is a guard reference that
  keeps tracking level during a rejection run without
  committing the batches to calibration. Loop 3 round 5 (v2.9,
  EVAL-V29) evaluated the start-up buffer (§7): the
  C13+ gate and the January clause pass at the
  configuration, but the judgement excises nearly
  every real start-up and the excision lags the
  series clock by its own count; the D-A catch is
  lost on two streams and the slow-ramp guard-on
  cell inverts (−1.21). Item 4 stays open; its named
  fixes are the clock consumption, in-window score
  positions, replay re-scoring, and a calmer
  judgement. Loop 4 round 1 (v2.11, EVAL-V31)
  located the two lost D-A catches: neither sits
  inside the buffer's window (Bike scored position
  716; demo position 15, the only informative
  case), so direct excision is ruled out and the
  clock fix is sequenced before any judgement
  rebuild, with the lag and the sparse start-up
  calibration still unseparated suspects.
- **The batch price is coarse at small B.** With 10
  reference batches the budget-level order statistic is the
  batches' maximum; a single unusual reference batch sets
  the price for its findings.
- **No per-statistic off-switch.** Users cannot disable
  slice_volume or slice_mean individually (BACKTEST.md
  limitation 5).
- **Small slices contribute global evidence only.** A slice
  with fewer rows than the support floors (§3) in a scored
  frame produces no per-slice PSI or median finding for that
  frame; on small-batch streams (e.g. ~24-row days) most
  per-slice Layer-1 statistics are below their floors and the
  stream is carried by the global findings and Layer 2. A
  defect confined to such a slice is visible only insofar as
  it moves a global statistic.

## 12. Alternatives considered

- **Contrast statistics** (slice minus complement) as the
  primary localiser: killed by the generality pilot — never
  beat slice level on power, collapsed under heavy-tailed
  complements, and cannot localise by construction.
- **Row-level scorers** (ECOD/Isolation-Forest conformal):
  killed by the pilots — blind to swaps and duplicates on
  all four datasets.
- **Benjamini–Hochberg for Layer 2** (v0.1–v0.2): replaced
  by the augmented max-T rule (A11) — BH does not bound the
  any-slice rate when every p-value shifts together, which
  is the calendar failure mode.
- **Rolling Layer-1 recalibration** (redraw thresholds from
  the rolling buffer like Layer 2): not implemented, by
  design — Layer 1's thresholds are the fixed reference
  point the rolling layer is judged against, and silently
  re-pricing rules on admitted data would let a drifting
  stream re-normalise its own gates. (A README sentence once
  claimed otherwise; corrected in v1.4 — the code never did
  it.)
- **Per-statistic df in the temporal null** (A14's original
  formula): a single simulated family null cannot carry a
  per-statistic df; the implemented shared df (N_complete,
  max p_eff) is the conservative form (A24 item 2).
- **Residual-sd fallback for temporal scales** (A12's
  original chain): superseded by the A13 shape screen, which
  excludes the population the fallback would have served
  (A24 item 1).
- **Per-finding own-quantile Layer-1 thresholds** (no
  studentisation): recorded as future work from A22 — the
  principled fix for the small-support PSI misfit in §11,
  at the cost of the family-max interpretation of the
  budget.
- **Seasonal reference refresh / seasonal Layer-1 centres**:
  the obvious answer to §11's first limitation; not
  implemented — it changes Layer 1's frozen-reference
  semantics and needs its own committed design.

## 13. Risks

- **Guarantee misuse.** The most likely failure in use is
  reading Layer-1 fire rates as if they carried Layer 2's
  α. They do not: budgets are calibrated allocations under
  the reference's variability (A1). Reports should always
  decompose per layer.
- **No effect-size floor in the budgeted path.** A budgeted
  threshold can sit below any practically meaningful effect
  on a very stable column (the fixed floors were demoted
  precisely because they sat above real defects). A gate
  firing at a tiny effect size is calibrated behaviour, not
  necessarily an incident worth paging on; triage by effect
  size, not by flag alone.
- **Screen/report asymmetry.** The admission screen's fixed
  floors can admit a batch whose defect the budgeted path
  would flag at score time (a heavy-tail shift under the
  PSI floor is the measured shape). Such a batch enters
  calibration while being reported — calibration
  contamination by exactly the defect class v1.3 fixed for
  reporting. The drift guard and the deviation bound are
  the backstops; the asymmetry is recorded here, not solved.
- **Reference contamination.** Everything is priced from
  the reference; a defect already present in it is priced
  as normal (the batch price amplifies this: one bad
  reference batch raises its findings' thresholds).
- **Development-set confidence.** v1.3/v1.4 constants were
  validated on the datasets that motivated them (§11).
  Treat the current numbers as upper bounds on fresh-data
  performance until a new held-out campaign runs.
- **Small-B pricing.** §11's coarse batch price cuts both
  ways: an unusually *quiet* reference span underprices
  batch movement just as an unusual batch overprices it.
- **Guard blind floor.** The drift guard's CUSUM allowance
  (k = 0.5σ per batch) is a blind floor: a drift whose
  per-batch deviation stays at or under the allowance never
  accumulates evidence, by construction. The guard bounds
  absorption speed, not absorption.
- **`update()` is unconditional.** It appends whatever it is
  given; calling it on unvetted or flagged frames poisons
  the rolling calibration silently. Streams that need a
  policy should use `admit()` (temporal mode) or gate
  `update()` on the score report themselves — the API does
  not stop them from doing otherwise.

## 14. Test inventory (current)

Failing-first tests, one file per version line under
`tests/`: `test_gates.py` (v0.1 gates), `test_statistical.py`,
`test_real_adult.py` (integration), `test_backtest.py`,
`test_v02_budgeting.py`, `test_v03_layer2_family.py`,
`test_v04_temporal.py`, `test_v05_seasonal.py`,
`test_v06_trend_shape.py`, `test_v07_drift_guard.py`,
`test_v08_guard_rebase.py`, `test_v09_fir.py`,
`test_v10_a13_gating.py`, `test_v11_a13_deferral.py`,
`test_v12_a13_episodes.py`, `test_v13_size_pairs_floors.py`,
`test_v14_between_batch.py` (A23: batch wander pricing,
whole-batch duplicate price, window-mode constant guard,
screen/report split), `test_v15_reference_allowance.py`
(A25: two-sample PSI geometry, calibration redrawn per
replicate) and `test_v15_f3_slice_band.py` (A25: the
[200, 400) slice band; the calibration record's applied
flag in pooled and ≥ 4-batch temporal fits),
`test_v16_winsorised_mean.py` (A26: unseen-extreme
geometry, the clip's other-statistics invariance, the
sub-gate small-buffer rule), `test_v17_empirical_centre.py`
(A27: the centre-offset stress construction — its
clean-rate test is the third strict xfail) and
`test_v18_displacement.py` (A28: displacement
recording, the no-op / starved / constant /
insufficient-history classes and their order),
`test_v19_probation.py` (A29: ungated probation
mechanism) and `test_v19b_flag_gated.py` (A30:
flag-gated mechanism, the freeze arm, and the
in-window counter semantics) and
`test_v20_attribution.py` (A31: rejection
attribution, the forced/excluded labels, replay
surfacing, the probation warning) and
`test_v21_trailing.py` (A32: the trailing window,
the ledger, the row-level median-scale regression
pin), `test_v22_screen.py` (A33: gate-violation
attribution, the multiplier rule, its validation)
and `test_v23_stride.py` (A34: the stride rule,
the forced-admission exception, re-arming) and
`test_v25_guard_reset.py` (A36: the outstanding-
trip reset rule, both arms' mechanism) and
`test_v26_composition.py` (A37: the shadow level,
the trailing span, re-centring in its value form,
the shadow/exact-change equivalence) and
`test_v27_guard_lrv_shadow.py` (A38: self-pricing
in the dependence-dominant regime, the
direct-history pricing control, the predominant
shadow, exact-change priced by the fit level) and
`test_v28_between_batch.py` (A39: the veto price
and its exact/priced verdicts, the batch price
frozen at fit, the never-lowers clause, the
score-time max rule) and
`test_v29_startup_buffer.py` (A40: deferral,
wholesale admission of a clean buffer, excision
of a ramped buffer, the absorption contrast) and
`test_v30_aci.py` (A41: the level's update
arithmetic, clipping, pre-update judgement, the
off control), `test_v34_clock_fix.py` (A45: the
excised batches' time index, the no-excision
control), `test_v35_changepoint.py` (A46: the
step cut, the latest-τ rule, the replayed
positions, the aligned denominator),
`test_v36_reanchor.py` (A47: the no-fire
byte-equivalence, the step/segment/trend
rules, the fit-days step, the ramp-then-
plateau anchor),
`test_v37_edetect_hold.py` (A48: legacy
byte-equivalence, the K-drop arithmetic,
the silent-crossing cap, the decay out of
the held state) and
`test_v37_episode_hold.py` (A48 addenda:
the out-of-control set, the ongoing day,
re-baselining, the duration record),
`test_v38_inwindow_clock.py` (A49: the
score-time clock in the buffer window,
the judgement and closing clock
preserved, the no-buffer control) and
`test_v32_season_match.py`
(A43: the season record, the class partition,
the value-level mechanism, the absent-class
fallback, the A39 season path) and
`test_v33_edetector.py` (A44: the SR recursion,
the restart, the Bonferroni batch p-value, the
gate itself, the ACI-inert rule),
`test_accumulation.py` (v2.24 Fisher accumulation, §16),
`test_v39_optional_target.py` (v2.25 auto-monitor, §17) and
`test_pcusum_accumulation.py` (v2.26 opt-in p-CUSUM, §18;
recorded-eval reproduction tests skip when the private eval
data is not in the tree).
Suite at
v2.21.0: **224 passed + 3
xfailed** (the xfails are strict markers on openly failed
criteria — cold-start absorption (test_v09_fir.py), the
A17 saturating-trend fire-cascade bound
(test_v08_guard_rebase.py), and the centre-offset stress
case (test_v17_empirical_centre.py); they fail the suite
if they ever pass unexpectedly. The distributional
temporal clean rate of §11 is a prose limitation, not a
pinned test — earlier versions of this list mislabelled
the second xfail as that limitation; corrected at v1.7
on the round-3 EGM drift report). Shared fixtures:
`tests/conftest.py`.

## 15. Version map

v2.23 insurance guards (opt-in) -> v2.24 accumulation monitor (opt-in, §16, tests/test_accumulation.py) -> v2.25 optional monitored column / auto-monitor mode (§17, tests/test_v39_optional_target.py) -> v2.26 opt-in p-CUSUM accumulation (§18, tests/test_pcusum_accumulation.py).


v0.1 gates + BH Layer 2 (SPEC §§1–8) → v0.2 budgeting and
key-based duplicates (A8/A9) → v0.3 max-T Layer 2 (A11) →
v0.4 temporal mode + screened admission (A12/A13) → v0.5
seasonal centres (A14) → v0.6 recency-weighted trend (A15) →
v0.7 drift guard (A16) → v0.8 guard re-baseline (A17) →
v0.9 FIR head start (A18) → v1.0 guard-gated screen (A19) →
v1.1 per-statistic deferral (A20) → v1.2 episode counting
(A21) → v1.3 size ladder, per-column floors, pair recovery
(A22) → v1.4 between-batch price, constant columns in the
family, SPEC-vs-code alignments (A23/A24) → v1.5 PSI
reference-uncertainty allowance (A25) → v1.6 winsorised
slice_mean (A26) → v1.7 the centre-offset experiment,
reverted (A27; no behaviour change) → v1.8 calendar
displacement reporting (A28; no detector change) →
v1.9 start-up admission probation in two forms, both
opt-in (A29/A30; defaults unchanged) → v2.0 admission
attribution and report surfacing (A31; reporting
only, batteries bit-identical) → v2.1 trailing
Layer-1 reference + drift ledger, opt-in (A32;
defaults unchanged; item 2 closed as a claims fix,
item 15 opened) → v2.2 deciding-finding attribution;
the budgeted screen evaluated and recorded
negative at m=2 (A33; defaults unchanged) → v2.3
the temporal series stride, opt-in (A34; defaults
unchanged; C-V23-2 recorded as a failed
commitment, carried into item 15's remaining
step) → v2.4 the Loop 2 consolidation (A35; no
behaviour change; LOOP2-SUMMARY.md is the loop's
closing record) → v2.5 Loop 3 round 1: the
guard-reset switch, experimental and default-off;
the stated step evaluated in two arms and recorded
negative (A36; defaults unchanged; item 15 stays
open with its pin) → v2.6 Loop 3 round 2: the
composition — shadow level, trailing span, guard
re-centring, all experimental and default-off;
evaluated and recorded negative (A37; defaults
unchanged; Bike's first kill-rule + budget pass;
item 15 stays open with the guard named as Power's
binding screen) → v2.7 Loop 3 round 3: guard
self-pricing and the predominant shadow, both
experimental and default-off; evaluated and
recorded negative (A38; defaults unchanged; Bike
meets the kill rule and the budget; Power's
guard-involved rejections 118 → 45; item 15 stays
open with both remaining blockers on the Layer 1
report side) → v2.8 Loop 3 round 4: between-batch
pricing at both Layer-1 surfaces, experimental and
default-off; evaluated and recorded negative as a
ship (A39; defaults unchanged) — the priced veto
passes the kill rule on Bike and Power for the
first time; the report pricing never binds; the
budget (Power) and the tripwire still fail; item
15 stays open) → v2.9 Loop 3 round 5: the start-up
buffer, experimental and default-off; evaluated
and recorded negative (A40; defaults unchanged;
the cold gate and January clause pass at the
configuration, the judgement over-excises and the
excision lags the series clock; item 4 stays
open) → v2.10 Loop 3 round 6: the ACI controller
for the temporal Layer-2 level, experimental and
default-off; evaluated and recorded negative
(A41; defaults unchanged; the extended rate
halved but its bound missed; Bike loses D-A;
item 15 stays open; Loop 3 ends).
Evidence:
`EVAL.md`, `EVAL-V02…V30.md`, `LOOP2-SUMMARY.md`,
`LOOP3-LOG.md`; the v1.2 held-out campaign:
`heldout-2026-12-03/REPORT-HELDOUT.md`; the wave-2
held-out evaluation of v1.4.0:
`heldout2-2026-12-03/REPORT-HELDOUT2.md`.


## 16. Multi-batch accumulation monitor (v2.24, opt-in)

`AccumulationMonitor` (src/radstack/accumulation.py) wraps a
fitted detector without changing `score()` or any default. It
Fisher-combines per-segment statistical `slice_mean` p-values
over batches 1..t and alarms first at t>=2 when a segment's
combined p <= 0.001, horizon 10 batches, exactly the rule
measured in INSURANCE-MULTIBATCH-ACCUMULATION-2026-12-15.md
(+40% sustained claim-frequency shift in a big segment:
79.6% by batch 3, 93.0% by batch 5, median 2, clean
sequences 0/201, wrong-segment 0). A segment needs at least
`min_batches` (default 2) observed p-values of its own;
missing/excluded segments are named, never invented. Beyond
the horizon it refuses batches until `reset()`. Frozen
calibration is default; rolling via admit()/update() between
batches is caller-chosen, absorption beyond
`recalibrate_every` (default 25) admitted batches unmeasured.
v2.23 was the insurance thin-slice guards + winsorise opt-out
(dashboard record; code version stayed 2.22.0), v2.24 ships
accumulation. Do not claim swap, small segments, duplicates,
exposure-adjusted frequency, other portfolios, or longer
horizons.


## 17. Optional monitored column: auto-monitor mode (v2.25)

`target_col` is optional (default `None`). Plain docs call it
the "monitored column, optional"; the parameter name is kept
for compatibility and is not a prediction label.

- Named column: behaviour is unchanged on the paths covered
  by a golden snapshot (window and temporal findings, p-values,
  calibration record, warnings; byte-identical before/after)
  plus the existing suite. The snapshot does not cover
  admit()/drift-guard state, update() recalibration,
  e-detector/ACI/start-up paths, swap findings, or explicit
  guard/winsorise variants; those rely on the suite. Guard
  defaults stay off unless explicit; winsorisation stays the
  legacy global rule.
- No column named: Layer 2 monitors every eligible numeric
  column inside each slice. The family is all eligible
  (slice, column) slice_mean statistics plus slice_volume,
  calibrated jointly by the same single-step max-T rule with
  one shared row resample per calibration window, so
  cross-column correlation is priced. No per-column calibration
  and no BH layer on top. Findings name slice and column;
  `ScoreReport.flagged_slice_columns` lists flagged pairs.
- Eligibility is decided at fit and frozen: ID-like
  (integer-valued, unique ratio >= 0.9), exactly constant,
  >50% missing, duplicate-key and non-numeric columns are
  excluded, recorded in `excluded_columns_`, the calibration
  record and a score warning. `monitor_cols` / `exclude_cols`
  override (mutually exclusive; error if a column is named).
  Time-ordered columns must be excluded by the caller.
- Guards default on in auto mode only
  (30 / 50 / 25 / 5.0), per slice-column, with support counted
  on non-null values of that column. Explicit values win.
- Winsorisation in auto mode: count-like columns
  (integer-valued, non-negative, <= 20 distinct reference
  values) are never clipped; other columns clip at frozen
  [0.001, 0.999] reference quantiles when at least 1,000 finite
  values exist. `slice_mean_winsorise` also accepts a
  per-column mapping. Clip decisions are in the calibration
  record. An argmax-share diagnostic warns if one statistic
  attains the family maximum in >25% of calibration windows.
- Scope limits in v1: auto mode is window mode only.
  `batch_col` at fit raises `ValueError`; `admit()` raises
  `NotImplementedError`; `update()` is allowed. Temporal,
  e-detector, ACI and start-up paths need a named column.
  CLI/backtest still require a named column. A monitored
  column absent at score warns by name; a brand-new column at
  score is the pre-existing KeyError, unchanged.
- Accumulation: `AccumulationMonitor` keys are slice strings
  with a named column and (slice, column) tuples in auto mode
  (`key_kind` on the report). Threshold stays 0.001; fed
  p-values are already max-T adjusted over the full family.
- Measured (freMTPL2, Area, 10,000-policy batches, fresh
  splits, seed base 20290315, pre-registered bars): seven
  columns monitored, IDpol excluded automatically, family 47
  eligible statistics, argmax share max 3.6%. Clean Layer-2
  any-flag 11/2010 batches (0.55%), clean accumulation alarms
  0/201, doubling caught naming (E, ClaimNb) in 201/201 first
  batches, wrong first alarm 0/374, non-mover flagged keys
  0.004 per batch. Sustained +40%: single batch 36.8%,
  accumulation 48.3% by batch 3 and 70.2% by batch 5,
  median 3 — below the pre-registered 60%/80% floors and the
  named-column 79.6%/93.0%. Product line: auto mode for
  discovery, name the column for sustained monitoring. Fit
  93s vs 81s named-column on split 0; score 0.036s vs
  0.031s per 10,000-policy batch.


## 18. Opt-in p-CUSUM accumulation (v2.26)

`AccumulationMonitor(det, rule="p_cusum", cusum_calibration=cal)`
keeps a per-key score S = max(0, S - ln(p) - 1) over Layer-2
`slice_mean` p-values, alarming from batch 2 when S reaches the
calibrated threshold h, horizon 10 by default. Keys are slice
strings with a named column and (slice, column) tuples in auto
mode. Default Fisher rule and `score()` are unchanged. Running
both rules and reporting the first alarm is unmeasured and
needs joint calibration.

No threshold ships. `calibrate_cusum_threshold(clean_p_sequences,
clean_budget=0.01, horizon=10)` derives h from clean sequences
only, each exactly `horizon` batches of dicts or ScoreReports,
or the caller supplies an own-validated threshold with
provenance (unverified). The 100-sequence minimum at a 1%
budget is a code floor, not a validated size: the passing
measurements used 600 (insurance) and 384 (taxi) sequences
resampled across 30 and 24 fits, and an earlier 200-sequence
insurance round failed its clean bar (15/288 against 3%,
verdict no help). The clean budget is not a guaranteed
out-of-sample rate; the calibration object records an
exchangeable bound (about 2% at the minimum n), and correlated
same-fit sequences weaken it. Held-out clean rates were
insurance named 7/600, auto 5/600, taxi named 4/384, auto
3/384. Calibration and deployment must share fit
configuration, batch size and key family; matching is the
caller's job, the calibration records neither fit nor family,
a family-size mismatch is undetected, and a family change
silently invalidates h. Evidence calibrated across many fits
and evaluated on fresh fits; single-fit calibration and
building clean sequences from a real stream are unmeasured.
Missing/None/NaN p-values freeze that key's score and are
named in `missing_segments`; stale evidence can alarm when
the key returns. String p-values are rejected. Two-sided
p-values can alarm on direction flips. A persistent mild
shift whose typical p stays above about 0.37 loses evidence
each batch and may never alarm.

Measured against cumulative Fisher calibrated on the same
clean sequences (not shipped Fisher 0.001; that comparator is
not in the package, no speed claim against the shipped
default, whose clean counts were 0/288 insurance and 0/160
taxi; realised strictness not proven equal). Clean counts are
point estimates clustered in 12 insurance / 10 taxi fits, not
demonstrated rates. Insurance (freMTPL2, Area E, 10,000-policy
batches, 60,000 reference): mid-start +40% onset pooled batch
4+7, caught by batch 10, 570/576 named and 553/576 auto
against 507/576 and 429/576, gain concentrated at onset 7;
clean p-CUSUM against cumulative 2/288 vs 1/288 named, 1/288
vs 2/288 auto; sustained +40% tied by batch 5 (287/288 named
at the ceiling, 280/288 auto) after trailing at batch 2
(213/288 and 171/288 vs 253/288 and 226/288) and batch 3
(269 and 232 vs 278 and 258); doubling 288/288 by batch 2.
Per-mode bars were set after the failed first round, so only
this round's fresh fits are confirmatory; verdict help in
both modes. NYC yellow taxi January 2024 (payment_type
groups, target slice "1" about 78% of rows, tip_amount,
2,500-row batches, 30,000 reference), bars fixed before the
run: mid-start +6% tip shift onset pooled batch 4+7 caught
283/320 named and 242/320 auto against 222/320 and 122/320;
clean 0/160 vs 0/160 named, 2/160 vs 0/160 auto (both in one
fit, cluster upper bound 3.75%); doubling 160/160 by batch 2
both modes, all rules. Taxi named sustained trailed at batch
2 (55/160 vs 120/160), batch 3 (93 vs 139) and batch 5
(137/160 vs 153/160), tied by batch 10, missing the pre-set
sustained non-inferiority bar; pre-set verdict no help in
named mode, help in auto mode, overall helps auto only.
Taxi auto p-CUSUM raised 5 wrong-key first alarms on shifted
data, comparators none. Claim ceiling: two datasets,
same-period random splits, injected shifts, one big group
each, horizon 10. Do not claim small segments, swap,
duplicates, severity, temporal mode, longer horizons, a
copied threshold, or a real-stream false-alarm rate.
