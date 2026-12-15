"""LayeredDetector — the single public API (SPEC.md §§2–3, as amended by §9).

Layer 1 ("gates") is a set of RULES with user-set thresholds. It carries
no statistical guarantee. In v0.2 (SPEC §9-A8) its thresholds are
additionally *budgeted*: each rule family gets an explicit clean
false-fire budget, and at fit time the family's threshold is calibrated
on reference windows (studentised max statistic) so the family-wise
clean fire rate sits at its allocation — user thresholds remain as
floors. Layer 2 ("statistical") is split-conformal monitoring of
per-slice target means and slice volumes with rolling calibration; it
is the only layer with an alpha guarantee, and the guarantee covers
Layer 2's family only. Layer 2's alpha is never diluted to subsidise
Layer 1.

In v0.3 (SPEC §9-A11) Layer 2's decision rule is a single-step max-T
family calibration over *augmented* deviations: each statistic's
studentising scale and centre-uncertainty sd are anchored at fit and
never re-estimated from the rolling buffer (a drained buffer must not
be allowed to shrink them — the v0.2 rolling-collapse failure), and
statistics whose fit calibration lacks support are excluded from the
family and reported as not monitored. The guarantee is the family-wise
one stated in A11, under its null model.

In v0.4 (SPEC §9-A12) Layer 2 gains a *temporal mode*, active when
fit() is given a batch column with enough distinct batches: the null
is built from temporal units — per-statistic batch series with a
robust linear trend centre, residual scales, prediction studentisation
and a simulated (model-based, explicitly not distribution-free) max-T
family null — because calendar batches vary by population movement
between batches, not by the row-sampling variability a row-bootstrap
window measures (the TLC calendar failure, BACKTEST-V03-ADDENDUM.md).
A screened admission policy, admit(), replaces clean-only admission:
gates-screened, deviation-screened, with forced admission after a
bounded run of rejections so calibration can never freeze.

In v0.5 (SPEC §9-A14) the temporal centre gains a seasonal term:
per-phase offsets on top of the trend, estimated by DerSimonian–
Laird partial pooling (phases with little data or little signal
shrink to no offset; no signal anywhere reduces the model to
v0.4's), and the prediction factor is widened by each offset's
posterior variance — under-determined seasonal components price
their uncertainty instead of borrowing certainty. When the refit
window holds fewer than ``seasonal_min_cycles`` full cycles (or
some phase is unobserved), the seasonal fit is recorded as
under-determined and every score report carries a warning saying
so. ``seasonal_period=0`` reproduces the v0.4 temporal null
exactly.

In v0.6 (SPEC §9-A15) the temporal trend fit becomes
recency-weighted: an exponential decay whose half-life is a fixed
fraction of the current refit window (``trend_half_life_frac``,
default 0.25; ``None`` reproduces the A12/A14 fit bit-for-bit).
The unweighted fit's compromise between a steep early rise and a
later plateau extrapolates past the plateau (the Jan-22 calendar
fire, EVAL-V05); the weighted fit tracks the recent regime, and
the effective sample size is priced into the prediction factor
and the residual scale's dof inflation so the fit cannot borrow
certainty from points it has discounted. The disclosed price:
the centre also follows slow corruption faster — the ramp
absorption is re-gated (criterion C11'').

In v0.7 (SPEC §9-A16) admission gains a cumulative drift
guard: per Layer-2 statistic, two one-sided CUSUMs over the
*signed* studentised deviations of scored batches (reference
value k = 0.5, decision threshold h = 5.0 — the standard SPC
constants, fixed a priori). The A12 screens are per-batch, so
a slow defect whose every batch sits at deviation 1-4 passes
them all, is admitted, and — under A15's recency weighting —
dominates the centre's recent end (the v0.6 ramp failure).
The guard blocks admission while any statistic's CUSUM stands
past h; the sums decay only through subsequent batches'
deviations, and forced admission still overrides (anti-freeze,
logged). The guard raises no finding and flags nothing: its
false trips cost calibration freshness, not clean flag rate.
``drift_guard=False`` reproduces the A12/A15 admission
decisions exactly.

In v0.8 (SPEC §9-A17) a forced admission re-baselines the
guard: the anti-freeze rule has accepted the current level as
the new baseline, so every CUSUM sum resets to zero (the
event is logged as ``drift_guard_rebased``). Without this the
sums sit past h indefinitely — v0.7 ended its January ramp
trace at 37.6 with every statistic tripped — and admission
never recovers from a trip on a trending stream. While any
sum stands past h, score reports carry a staleness warning: a
non-alpha status, because a silently stale baseline is worse
than a stale one that says so.

In v0.9 (SPEC §9-A18) the guard gains an optional SPC
fast-initial-response head start at fit, temporal mode only:
every statistic's pair starts at [+h/2, -h/2], so drift that
begins with the first scored batch — the cold-start pathway
the length x placement grid isolated (absorbed 0.41-0.79 at
a day-11 start, ~0 at warm starts) — trips the guard after
~h/2 of evidence instead of h. It is **opt-in**
(``experimental_drift_guard_head_start=True``), not the default: measured
in EVAL-V09, it cuts cold-start absorption
(0.79 -> 0.49, 0.41 -> 0.34, 0.55 -> 0.32 — still past the
0.28 gate) but breaks the January calendar bound on the
default path (clean 0.143, injected clean-period 0.200 vs
the 0.10 bound), because the head start spends itself against
the ordinary lag bias of a trending stream and the centre
freezes early and often. Deployments whose dominant risk is
drift starting immediately after fit can take that trade
knowingly; the default path keeps the v0.8 behaviour.

In v1.0 (SPEC §9-A19) the A13 shape screen is gated on the
guard: while any CUSUM stands past h, a statistic eligible
at the previous fit is not newly excluded for a heavy-tailed
residual series. The two defences otherwise work against
each other — the guard freezes the centre during an attack,
the frozen centre makes the attacked statistic's series look
rare-event-dominated, and the screen ejects it mid-attack.
The exclusion is deferred to the first untripped refit, not
cancelled; statistics already excluded get no protection.

In v1.1 (SPEC §9-A20) the deferral is narrowed on both axes
the round-5 review found defective: it is **per-statistic**
(only the statistic whose own CUSUM stands past h is
deferred — another statistic's trip protects nothing) and
**time-limited** (``a13_deferral_cap``, default 3 deferred
refits, after which the exclusion lands regardless — a
heavy-tailed statistic's own spikes can trip its CUSUM, and
an uncapped gate would let it hold its own deferral open
forever). ``a13_guard_gating=False`` restores the pre-A19
behaviour.

In v1.2 (SPEC §9-A21) the deferral count is **episode-based**:
v1.1 counted consecutive deferred refits and reset the count
on any screen-clean refit, so a statistic flickering around
the screen threshold — heavy-tailed statistics are exactly
the flickering population — could be deferred indefinitely,
a few refits at a time. The used count now clears only after
``a13_deferral_reset_refits`` (default 3) *consecutive*
screen-clean refits. ``a13_deferrals_total_`` totals the
deferrals since fit, so the gate's engagement is traceable.
"""
from __future__ import annotations

from collections import deque
from collections.abc import Mapping

import numpy as np
import pandas as pd

from .stats import (ColumnMeta, FrameData, _bin_index, _props, _psi,
                    build_meta, compute_stats, frame_from_df,
                    robust_baselines, slice_mean_volume)
from .types import Finding, ScoreReport

GATES = "gates"
STATISTICAL = "statistical"

# Default split of Layer 1's budget (clean_budget - alpha) across the
# three rule families (SPEC §9-A8).
_FAMILY_WEIGHTS = {"duplicate_rate": 0.3, "psi": 0.4, "slice_median": 0.3}


def _props_from_counts(counts: np.ndarray) -> np.ndarray:
    """Bin proportions from pooled counts (NaN-filled
    when the pool is empty, mirroring stats._props)."""
    total = counts.sum()
    if total <= 0:
        return np.full(len(counts), np.nan)
    return counts / total


def _order_stat(values: np.ndarray, level: float) -> float:
    """Conformal-style empirical quantile: the ceil((W+1)*level)-th
    order statistic, clamped to the observed range."""
    v = np.sort(np.asarray(values, dtype=float))
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("inf")
    idx = int(np.ceil((len(v) + 1) * level)) - 1
    return float(v[min(max(idx, 0), len(v) - 1)])


def _studentised(value: float, scale: float) -> float:
    """value / scale for the family-max pricing (A22/A23). A zero
    scale maps a zero value to 0.0 — a constant key whose
    reference never moves (A23). A positive value at zero scale
    cannot occur within one calibration array: the scale prices
    the statistic's own jumps, so any observed jump makes it
    positive; the inf branch is defensive only."""
    if scale > 0:
        return value / scale
    return 0.0 if value == 0 else float("inf")


def _long_run_variance(resid: np.ndarray) -> float:
    """Bartlett long-run variance of a studentised
    residual series (SPEC §9-A38): 1 + 2 * sum_j
    (1 - j/(L+1)) * rho_j over lags j = 1..L,
    L = min(10, max(1, n//4)), floored at 1.0 and
    capped at 9.0. Series shorter than 8 points
    price 1.0 (no evidence of dependence)."""
    r = np.asarray(resid, dtype=float)
    r = r[np.isfinite(r)]
    n = len(r)
    if n < 8:
        return 1.0
    r = r - r.mean()
    denom = float((r * r).sum())
    if denom <= 0:
        return 1.0
    L = min(10, max(1, n // 4))
    total = 1.0
    for j in range(1, L + 1):
        rho = float((r[:-j] * r[j:]).sum()) / denom
        total += 2.0 * (1.0 - j / (L + 1.0)) * rho
    return float(min(max(total, 1.0), 9.0))


def _theil_sen(ts: np.ndarray, xs: np.ndarray) -> tuple[float, float]:
    """Robust linear trend: median pairwise slope; intercept so the
    line passes through the median residual (SPEC §9-A12)."""
    ts = np.asarray(ts, dtype=float)
    xs = np.asarray(xs, dtype=float)
    if len(ts) < 2:
        return 0.0, float(xs[0]) if len(xs) else float("nan")
    slopes = [(xs[i + 1:] - xs[i]) / (ts[i + 1:] - ts[i])
              for i in range(len(ts) - 1)]
    slope = float(np.median(np.concatenate(slopes)))
    intercept = float(np.median(xs - slope * ts))
    return slope, intercept


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Weighted median: the value at which cumulative sorted
    weight first reaches half the total weight (SPEC §9-A15)."""
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    order = np.argsort(values)
    v, w = values[order], weights[order]
    cw = np.cumsum(w)
    idx = int(np.searchsorted(cw, 0.5 * cw[-1]))
    return float(v[min(idx, len(v) - 1)])


def _weighted_theil_sen(ts: np.ndarray, xs: np.ndarray,
                        weights: np.ndarray) -> tuple[float, float]:
    """Recency-weighted robust linear trend (SPEC §9-A15): the
    slope is the weighted median of the pairwise slopes, pair
    (i, j) weighted by sqrt(w_i * w_j); the intercept is the
    weighted median of (x_i - slope * t_i) with weights w_i."""
    ts = np.asarray(ts, dtype=float)
    xs = np.asarray(xs, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if len(ts) < 2:
        return 0.0, float(xs[0]) if len(xs) else float("nan")
    slopes, pair_w = [], []
    for i in range(len(ts) - 1):
        dt = ts[i + 1:] - ts[i]
        ok = dt > 0
        if not ok.any():
            continue
        slopes.append((xs[i + 1:] - xs[i])[ok] / dt[ok])
        pair_w.append(np.sqrt(weights[i] * weights[i + 1:])[ok])
    if not slopes:
        return 0.0, _weighted_median(xs, weights)
    slope = _weighted_median(np.concatenate(slopes),
                             np.concatenate(pair_w))
    intercept = _weighted_median(xs - slope * ts, weights)
    return slope, intercept


class LayeredDetector:
    def __init__(self, partition_col: str,
                 target_col: str | None = None,
                 alpha: float = 0.01,
                 window_size: int = 10_000,
                 n_windows: int = 2000,
                 seed: int = 0,
                 min_slice_rows: int = 10,
                 recalibrate_every: int = 25,
                 # --- Layer 1 rule thresholds (user-set floors; no guarantee) ---
                 psi_threshold: float = 0.25,
                 duplicate_excess: float = 0.005,
                 median_z_threshold: float = 10.0,
                 duplicate_keys: tuple[str, ...] | None = None,
                 # --- v0.2: Layer-1 family flag budgeting (SPEC §9-A8) ---
                 clean_budget: float = 0.02,
                 budget_layer1: bool = True,
                 layer1_budgets: dict[str, float] | None = None,
                 n_budget_windows: int | None = None,
                 psi_min_slice_rows: int = 200,
                 median_min_slice_rows: int = 50,
                 dup_min_slice_rows: int = 50,
                 # --- v0.2: key columns used for hashing only (SPEC §9-A9) ---
                 keys_monitored: bool = True,
                 # --- v0.3: Layer-2 family calibration (SPEC §9-A11) ---
                 centre_kappa: float = 2.0,
                 l2_min_slice_rows: int = 100,
                 l2_max_atom: float = 0.90,
                 # --- insurance thin-slice guards (2026-12-14,
                 # opt-in, default off): slice_mean eligibility
                 # by calibration/frame event support and frame
                 # tail ratio. F1a cal events applies in both
                 # modes; F1b frame support and F2 tail guard are
                 # frame-mode only (temporal has A13). Events =
                 # rows not at the modal row value, so continuous
                 # targets count all rows and binary targets count
                 # the minority class.
                 l2_min_cal_events: float | None = None,
                 l2_min_frame_rows: float | None = None,
                 l2_min_frame_events: float | None = None,
                 l2_max_tail_ratio: float | None | str = "auto",
                 # Opt-out of A26 reference winsorisation of
                 # slice_mean. Default True (shipped behaviour).
                 # Count targets: the [0.001,0.999] clip can sit
                 # at 2 claims and truncate legitimate count
                 # magnitude (freMTPL2 ClaimNb, 2026-12-14).
                 slice_mean_winsorise=True,
                 # --- v0.4: temporal Layer-2 mode + admission (SPEC §9-A12) ---
                 temporal_min_batches: int = 8,
                 temporal_window: int = 60,
                 temporal_sim_draws: int = 20_000,
                 temporal_max_tail_ratio: float = 5.0,
                 # --- v1.1: A13 deferral gating (SPEC §9-A20) ---
                 a13_guard_gating: bool = True,
                 a13_deferral_cap: int = 3,
                 # --- v1.2: episode-based counting (SPEC §9-A21) ---
                 a13_deferral_reset_refits: int = 3,
                 admission_z: float = 6.0,
                 admission_max_gap: int = 10,
                 # --- v1.9: start-up admission probation
                 # (SPEC §9-A29/A30) — during the first N
                 # admit() calls after a temporal fit, a
                 # batch is rejected (the guard still
                 # advances): in the flag-gated form
                 # (probation_flag_gated=True) only if the
                 # detector flagged it, otherwise whatever
                 # the screens say. Both forms pass the
                 # cold-start gate and both break the
                 # committed clean-cost bounds (January
                 # clean 0.1429 vs 0.10 in both forms,
                 # EVAL-V19), so probation ships OPT-IN
                 # (default 0), like the A18 head start.
                 # The ungated form is the default flavour
                 # (probation_flag_gated=False): on the
                 # round-5 grid and batteries it is better
                 # than or equal to the flag-gated form on
                 # every measured axis (EVAL-V19 §4).
                 # Enable with
                 # admission_probation_batches=10.
                 admission_probation_batches: int = 0,
                 # --- v2.9: start-up buffer (SPEC §9-A40) ---
                 experimental_startup_buffer_batches: int = 0,
                 # --- v2.10: temporal ACI (SPEC §9-A41) ---
                 experimental_temporal_aci: bool = False,
                 # --- v2.13: temporal e-detector
                 # (SPEC §9-A44) — a Shiryaev–Roberts
                 # evidence accumulator over the
                 # temporal family's p-values governs
                 # statistical flagging; the ACI is
                 # inert while it is on.
                 experimental_temporal_edetector: bool = False,
                 # --- v2.17: tripwire hold (SPEC
                 # §9-A48) — with the e-detector on:
                 # the Bonferroni factor K is dropped
                 # (the incoming p-values are already
                 # max-T adjusted) and a crossing with
                 # no reportable finding holds R at
                 # the cap instead of resetting it.
                 experimental_edetect_hold: bool = False,
                 # --- v2.17: episode hold (SPEC
                 # §9-A48 addenda; Harsha's
                 # decision 1) — with the e-detector
                 # on: after an alarm the offending
                 # keys are out of control and raise
                 # no new alarm until admission
                 # re-baselines them; the episode's
                 # duration is tracked and reported.
                 experimental_edetect_episode_hold: bool = False,
                 # --- v2.17: e-detector threshold
                 # override (SPEC §9-A48 addendum 2;
                 # Harsha's decision 2: c = 36 at
                 # confidence 0.05). None keeps the
                 # A44 threshold, 1/0.0747.
                 experimental_edetect_c: float | None = None,
                 # --- v2.15: changepoint start-up
                 # judgement (SPEC §9-A46) — a flavour
                 # of the A40 buffer: the judgement
                 # fits a single step per temporal key
                 # instead of running the guard CUSUM.
                 experimental_startup_changepoint_judgement: bool = False,
                 # --- v2.16: retrospective start-up
                 # re-anchor (SPEC §9-A47) — no
                 # quarantine: the first W scored
                 # batches (W = the buffer window
                 # above) are admitted live exactly
                 # as without a buffer, and at the
                 # window's end ONE decision is
                 # taken: a Pettitt-type rank step
                 # test over the fit + window
                 # points, priced by joint
                 # permutation within weekday
                 # class at the family alpha,
                 # re-anchors the temporal
                 # baseline at the step when the
                 # post-step segment is long
                 # enough and trend-free.
                 experimental_startup_reanchor: bool = False,
                 # --- v2.12: season-matched Layer-1
                 # references (SPEC §9-A43) — 0 off,
                 # 1 per-weekday classes, 2 two-class
                 # (weekday / weekend). Temporal fits
                 # with date-parsed labels and
                 # seasonal_period == 7 only.
                 experimental_layer1_season_match: int = 0,
                 probation_flag_gated: bool = False,
                 # Ablation switch (SPEC §9-A30): whether
                 # the drift guard advances on ungated-
                 # probation batches (False reproduces the
                 # v1.0 freeze baseline for comparison).
                 experimental_probation_guard_advance: bool = True,
                 # --- v2.1: trailing Layer-1 reference
                 # (SPEC §9-A32) — temporal mode only: PSI
                 # and slice_median gates price against
                 # the last W admitted batches instead of
                 # the frozen fit reference; the frozen
                 # PSI is reported as a drift ledger.
                 # OPT-IN (default 0): it fixes the two
                 # PSI-dominated streams (Bike gates
                 # 0.133 -> 0.024, Air 0.095 -> 0.049) but
                 # Power and Retail fail the committed
                 # bounds. On Bike/Power/Air no batch is
                 # screen-admitted at all — every
                 # admission is forced (register item 15)
                 # — so the window there is a stride-11
                 # forced sample, and on Power it never
                 # outgrows the calibration batches. The
                 # A32 ship rule therefore keeps the
                 # frozen reference the default
                 # (EVAL-V21). Enable with
                 # layer1_trailing_batches=28.
                 layer1_trailing_batches: int = 0,
                 # --- v2.2: budgeted admission screen
                 # (SPEC §9-A33) — experimental: when set
                 # to m, a PSI/median finding violates
                 # the admission gate screen only above
                 # max(rule floor, m x its budgeted
                 # threshold). None (the default) is the
                 # A22 correction-1 screen. Evaluated at
                 # m=2 in EVAL-V22; ships off per A33's
                 # staging rule.
                 experimental_screen_budget_multiplier: float | None = None,
                 # --- v2.3: temporal series stride
                 # (SPEC §9-A34) — a temporal point is
                 # appended to the series only when its
                 # batch index is at least this many
                 # batches after the last appended
                 # point's, so the trend null's sampling
                 # spacing is set in batch time rather
                 # than by admission density. 1 (the
                 # default) appends every admission —
                 # the pre-A34 behaviour. Evaluated at
                 # 11 in EVAL-V23; opt-in.
                 temporal_series_stride_batches: int = 1,
                 # --- v2.5: guard re-baseline on any
                 # admission (SPEC §9-A36) — experimental:
                 # when True, a screen-admission while a
                 # drift-guard trip is outstanding (the
                 # guard has tripped and not re-baselined
                 # since) also re-baselines the guard,
                 # clearing the residual CUSUM that
                 # otherwise survives under h until the
                 # next forced admission. False (the
                 # default) is the shipped A17 rule:
                 # re-baseline only on forced admissions.
                 # Evaluated as A36's Arm A in EVAL-V25.
                 experimental_guard_reset_on_admission: bool = False,
                 # --- v2.6: the composition (SPEC §9-A37) ---
                 # Constant-key shadow level: with K > 0, a
                 # constant key's exact-change admission
                 # veto is replaced by level tracking — a
                 # new level persisted for K consecutive
                 # scored batches is adopted for admission
                 # only (the report flag stays), the guard
                 # re-baselines at adoption, and the
                 # adoption is ledgered. 0 (the default) is
                 # the shipped A23 screen.
                 experimental_shadow_level_k: int = 0,
                 # Trailing Layer-1 reference by calendar
                 # span: with S > 0 the trailing window is
                 # the admitted batches with t > t_now - S
                 # (batch time), not a count of admissions;
                 # the count cap does not apply. 0 (the
                 # default) is A32's count window / off.
                 layer1_trailing_span_batches: int = 0,
                 # Guard re-centring: at every guard
                 # re-baseline, record the accepted level's
                 # deviations as per-statistic offsets; the
                 # guard's CUSUMs then consume z - offset.
                 # Guard-internal: report deviations are
                 # untouched. Default off.
                 experimental_guard_recentering: bool = False,
                 # --- v2.7: LRV guard pricing + predominant
                 # shadow (SPEC §9-A38) ---
                 experimental_guard_self_pricing: bool = False,
                 experimental_shadow_predominant: bool = False,
                 # --- v2.8: between-batch Layer-1 pricing
                 # (SPEC §9-A39) ---
                 layer1_between_batch_pricing: bool = False,
                 experimental_screen_priced_veto: bool = False,
                 # --- v0.5: seasonal centres (SPEC §9-A14) ---
                 seasonal_period: int = 7,
                 seasonal_min_cycles: float = 2.0,
                 # --- v0.6: recency-weighted trend (SPEC §9-A15) ---
                 trend_half_life_frac: float | None = 0.25,
                 # --- v0.7: admission drift guard (SPEC §9-A16) ---
                 drift_guard: bool = True,
                 drift_guard_k: float = 0.5,
                 drift_guard_h: float = 5.0,
                 # --- v0.9: FIR head start at fit (SPEC §9-A18) ---
                 # Opt-in: measured trade-off in EVAL-V09 — halves
                 # cold-start absorption, breaks the calendar
                 # bound on trending streams. Default off.
                 experimental_drift_guard_head_start: bool = False,
                 # --- v2.25: optional monitored column ---
                 # At the end of the signature so positional
                 # target-given calls keep their meaning.
                 monitor_cols=None, exclude_cols=None):
        self.partition_col = partition_col
        self.target_col = target_col
        if monitor_cols is not None and exclude_cols is not None:
            raise ValueError(
                "monitor_cols and exclude_cols are mutually exclusive")
        if target_col is not None and (
                monitor_cols is not None or exclude_cols is not None):
            raise ValueError(
                "monitor_cols/exclude_cols only apply when "
                "target_col is None (auto-monitor mode)")
        self.monitor_cols = (tuple(monitor_cols)
                             if monitor_cols is not None else None)
        self.exclude_cols = (tuple(exclude_cols)
                             if exclude_cols is not None else None)
        if isinstance(slice_mean_winsorise, Mapping) and \
                target_col is not None and \
                set(slice_mean_winsorise) - {target_col}:
            raise ValueError(
                "slice_mean_winsorise mapping may name only the "
                "target column when target_col is given")
        self.monitored_columns_: list[str] = []
        self.excluded_columns_: dict[str, str] = {}
        self._monitored_cols: list[str] = []
        self._slice_mean_clips: dict = {}
        self.alpha = alpha
        self.window_size = window_size
        self.n_windows = n_windows
        self.seed = seed
        self.min_slice_rows = min_slice_rows
        self.recalibrate_every = recalibrate_every
        self.psi_threshold = psi_threshold
        self.duplicate_excess = duplicate_excess
        self.median_z_threshold = median_z_threshold
        self.duplicate_keys = duplicate_keys
        self.clean_budget = clean_budget
        self.budget_layer1 = budget_layer1
        self.layer1_budgets = layer1_budgets
        self.n_budget_windows = n_budget_windows
        self.psi_min_slice_rows = psi_min_slice_rows
        self.median_min_slice_rows = median_min_slice_rows
        self.dup_min_slice_rows = dup_min_slice_rows
        self.keys_monitored = keys_monitored
        self.centre_kappa = centre_kappa
        self.l2_min_slice_rows = l2_min_slice_rows
        self.l2_max_atom = l2_max_atom
        _auto = target_col is None
        # Mode-resolved guard defaults (Opus design B7): legacy
        # target mode unchanged (guards off unless explicit);
        # auto mode defaults to the measured insurance guard set.
        _g = {"l2_min_cal_events": (l2_min_cal_events, 30 if _auto else 0),
              "l2_min_frame_rows": (l2_min_frame_rows, 50 if _auto else 0),
              "l2_min_frame_events": (l2_min_frame_events,
                                      25 if _auto else 0)}
        for _k, (_v, _d) in _g.items():
            if _v is not None and _v < 0:
                raise ValueError("l2 event/frame floors must be >= 0")
            setattr(self, _k, _d if _v is None else _v)
        if l2_max_tail_ratio == "auto":
            self.l2_max_tail_ratio = 5.0 if _auto else None
        else:
            if l2_max_tail_ratio is not None and l2_max_tail_ratio <= 0:
                raise ValueError("l2_max_tail_ratio must be > 0 or None")
            self.l2_max_tail_ratio = l2_max_tail_ratio
        self.slice_mean_winsorise = slice_mean_winsorise
        self._fit_has_batches = False
        self.temporal_min_batches = temporal_min_batches
        self.temporal_window = temporal_window
        self.temporal_sim_draws = temporal_sim_draws
        self.temporal_max_tail_ratio = temporal_max_tail_ratio
        self.a13_guard_gating = a13_guard_gating
        self.a13_deferral_cap = a13_deferral_cap
        self.a13_deferral_reset_refits = a13_deferral_reset_refits
        # v1.1/v1.2 state (SPEC §9-A20/A21): per-statistic
        # A13 deferral episode, [used, consecutive clean
        # refits]; a13_deferrals_total_ counts every deferral
        # since fit. Both reset at fit().
        self._a13_deferrals: dict[tuple, list[int]] = {}
        self.a13_deferrals_total_: int = 0
        self.admission_z = admission_z
        self.admission_max_gap = admission_max_gap
        self.admission_probation_batches = admission_probation_batches
        if experimental_startup_buffer_batches < 0:
            raise ValueError(
                "experimental_startup_buffer_batches >= 0")
        self.experimental_startup_buffer_batches = \
            experimental_startup_buffer_batches
        self.experimental_startup_changepoint_judgement = \
            experimental_startup_changepoint_judgement
        self.experimental_startup_reanchor = \
            experimental_startup_reanchor
        # v2.16 state (SPEC §9-A47): the retained
        # start-up window summaries (t, stats, phase),
        # the one-shot decision flag, and the
        # re-anchor point once taken. Reset at fit().
        self._reanchor_summaries: list = []
        self._reanchor_decided = False
        self._startup_t_base: int | None = None
        if experimental_layer1_season_match not in (0, 1, 2):
            raise ValueError(
                "experimental_layer1_season_match in {0, 1, 2}")
        self.experimental_layer1_season_match = \
            experimental_layer1_season_match
        # v2.9 (SPEC §9-A40): the start-up buffer and
        # its judgement state.
        self._startup_buffer: list = []
        self._startup_judged = False
        self._startup_seen = 0
        self.experimental_temporal_aci = experimental_temporal_aci
        # v2.10 (SPEC §9-A41): the ACI-adjusted
        # Layer-2 level (starts at alpha at fit).
        self._aci_alpha: float | None = None
        self.experimental_temporal_edetector = \
            experimental_temporal_edetector
        self.experimental_edetect_hold = \
            experimental_edetect_hold
        self.experimental_edetect_episode_hold = \
            experimental_edetect_episode_hold
        # v2.17 (SPEC §9-A48 addenda): the
        # out-of-control key set and the open
        # episode's record (onset t, keys,
        # ongoing-day count).
        self._edetect_ooc: set = set()
        self._edetect_episode_open: dict | None = None
        # v2.13 (SPEC §9-A44): the Shiryaev–Roberts
        # statistic and its threshold — c derived
        # from the committed tripwire bound by the
        # restart-after-alarm expectation,
        # c = 1/0.0747, never from a stream.
        self._edetect_sr: float = 0.0
        self._edetect_threshold: float = (
            float(experimental_edetect_c)
            if experimental_edetect_c is not None
            else 1.0 / 0.0747)
        self.probation_flag_gated = probation_flag_gated
        self.experimental_probation_guard_advance = \
            experimental_probation_guard_advance
        self.layer1_trailing_batches = layer1_trailing_batches
        if experimental_screen_budget_multiplier is not None \
                and not experimental_screen_budget_multiplier >= 1:
            raise ValueError(
                "experimental_screen_budget_multiplier must be "
                "None (off) or >= 1 — below 1 it would make "
                "the screen tighter than the report on "
                "budgeted keys, the route A33 excludes")
        self.experimental_screen_budget_multiplier = \
            experimental_screen_budget_multiplier
        if temporal_series_stride_batches < 1:
            raise ValueError("temporal_series_stride_batches >= 1")
        self.temporal_series_stride_batches = \
            temporal_series_stride_batches
        self.experimental_guard_reset_on_admission = \
            experimental_guard_reset_on_admission
        if experimental_shadow_level_k < 0:
            raise ValueError("experimental_shadow_level_k >= 0")
        self.experimental_shadow_level_k = \
            experimental_shadow_level_k
        if layer1_trailing_span_batches < 0:
            raise ValueError("layer1_trailing_span_batches >= 0")
        self.layer1_trailing_span_batches = \
            layer1_trailing_span_batches
        self.experimental_guard_recentering = \
            experimental_guard_recentering
        self.experimental_guard_self_pricing = experimental_guard_self_pricing
        self.experimental_shadow_predominant = \
            experimental_shadow_predominant
        self.layer1_between_batch_pricing = \
            layer1_between_batch_pricing
        self.experimental_screen_priced_veto = \
            experimental_screen_priced_veto
        # v2.8 (SPEC §9-A39): fit-frozen between-batch
        # prices — Layer-1 finding prices by
        # (statistic, slice, column) and constant-key
        # veto prices by (slice, column).
        self._l1_batch_price: dict[tuple, float] = {}
        self._veto_price: dict[tuple, float] = {}
        # v2.7 (SPEC §9-A38): per-key long-run variance
        # of the guard's consumed deviations (latest
        # estimate) and their history; the shadow
        # levels' recent history (predominant counting).
        self._temporal_lrv: dict[tuple, float] = {}
        self._guard_widen: dict[tuple, float] = {}
        self._guard_z_history: dict[tuple, deque] = {}
        self._shadow_history: dict[tuple, deque] = {}
        self._guard_trip_outstanding = False
        # v2.6 state (SPEC §9-A37): adopted shadow levels
        # and candidate runs per constant key; the guard's
        # re-centring offsets and the last deviations the
        # guard consumed. All reset at fit().
        self._shadow_levels: dict[tuple, float] = {}
        self._shadow_candidate: dict[tuple, tuple] = {}
        self._guard_offsets: dict[tuple, dict] = {}
        self._last_guard_z: dict[tuple, float] = {}
        self._last_guard_values: dict[tuple, float] = {}
        self._last_series_t: int | None = None
        self._trailing_counts: list | None = None
        self._trailing_medians: list | None = None
        self._trailing_ts: list | None = None
        self._ledger_levels: dict = {}
        self.ledger_events_: list = []
        self._admit_calls = 0
        self.seasonal_period = seasonal_period
        self.seasonal_min_cycles = seasonal_min_cycles
        self.trend_half_life_frac = trend_half_life_frac
        self.drift_guard = drift_guard
        self.drift_guard_k = drift_guard_k
        self.drift_guard_h = drift_guard_h
        self.experimental_drift_guard_head_start = experimental_drift_guard_head_start
        # v0.7 state (SPEC §9-A16): per-statistic CUSUM pair
        # [S+, S-] over signed Layer-2 deviations, and its
        # public snapshot. Reset at fit().
        self._cusum: dict[tuple, list[float]] = {}
        # v1.6 (SPEC §9-A26): winsorisation bounds for slice_mean,
        # set at fit() from the reference buffer; None before fit.
        self._slice_mean_clip: tuple[float, float] | None = None
        self.drift_guard_state_: dict[str, list[float]] = {}
        self._fitted = False
        # v0.4 state (SPEC §9-A12): the temporal batch series + fitted
        # trend null (None in window mode), and the admission log.
        self._temporal: dict | None = None
        self._temporal_fit: dict | None = None
        self._temporal_dirty = False
        self._temporal_refits = 0
        self.admission_log_: list[dict] = []
        self._consec_rejects = 0
        # v0.3 Layer-2 state (populated by fit): the fit-anchored
        # family model and the current calibration's max-T null.
        self.layer2_calibration_: dict = {}
        self._l2_anchor: dict[tuple, dict] | None = None
        self._l2_null: dict | None = None
        self._l2_generation = 0
        # v0.2 calibration state (populated by fit when budgeting is on):
        self.layer1_calibration_: dict[str, dict] = {}
        self._psi_thresholds: dict[tuple, float] | None = None
        self._median_z_cal: float | None = None
        self._dup_thresholds: dict[tuple, tuple[float, float]] | None = None
        # v1.3 state (SPEC §9-A22): the size ladder's per-rung
        # threshold bundles, {rung_size: {"psi": {...},
        # "median": {...}, "median_default": float,
        # "dup": {...}}}, and the sorted rung sizes. The legacy
        # attributes above mirror the window_size rung for the
        # unbudgeted fallbacks and older callers.
        self._l1_by_size: dict[int, dict] | None = None
        self._l1_sizes: list[int] = []
        # v2.12 state (SPEC §9-A43): per-class
        # season-matched Layer-1 calibrations,
        # {class: {"by_size", "meta", "robust",
        # "sizes"}}; None when the switch is off
        # or inert for the fit.
        self._l1_season: dict[int, dict] | None = None
        # v1.4 state (SPEC §9-A23): the (slice, column) keys whose
        # reference robust scale is 0 — constant within their slice
        # at fit. Their budgeted findings are priced on the raw
        # change; the admission screen identifies them here, not
        # from the finding's (now priced) threshold.
        self._constant_median_keys: set[tuple] = set()

    # ------------------------------------------------------------ helpers

    def _skip_cols(self) -> tuple[str, ...]:
        """Columns excluded from monitoring (still used for the
        duplicate hash when they are the configured keys, SPEC §9-A9)."""
        if self.duplicate_keys is not None and not self.keys_monitored:
            return tuple(self.duplicate_keys)
        return ()

    def _frame(self, df: pd.DataFrame) -> FrameData:
        return frame_from_df(df, self.partition_col,
                             skip_cols=self._skip_cols(),
                             duplicate_keys=self.duplicate_keys)

    def _family_budgets(self) -> dict[str, float]:
        if self.layer1_budgets is not None:
            return dict(self.layer1_budgets)
        total = max(self.clean_budget - self.alpha, 0.001)
        return {fam: total * w for fam, w in _FAMILY_WEIGHTS.items()}

    # ------------------------------------------------- monitored cols
    @property
    def _auto_mode(self) -> bool:
        return self.target_col is None

    def _resolve_monitored(self, frame) -> None:
        """Resolve monitored columns at fit, freeze eligibility.

        Target mode: exactly [target_col] (legacy). Auto mode:
        all eligible numeric columns; excluded columns recorded
        with reasons. monitor_cols forces inclusion (numeric
        only); exclude_cols removes named columns."""
        if self.target_col is not None:
            if self.target_col not in frame.numeric:
                raise ValueError(
                    f"target column {self.target_col!r} must be numeric")
            self._monitored_cols = [self.target_col]
            self.monitored_columns_ = [self.target_col]
            self.excluded_columns_ = {}
            return
        excluded: dict[str, str] = {}
        for name in frame.categorical:
            excluded[name] = "non-numeric (Layer 1 gates only)"
        if self.monitor_cols is not None:
            bad = [c for c in self.monitor_cols
                   if c not in frame.numeric]
            if bad:
                raise ValueError(
                    f"monitor_cols must be numeric columns: {bad}")
            self._monitored_cols = list(self.monitor_cols)
            self.monitored_columns_ = list(self.monitor_cols)
            for name in frame.numeric:
                if name not in self._monitored_cols:
                    excluded[name] = "not in monitor_cols"
            self.excluded_columns_ = {
                k: v for k, v in excluded.items()
                if k not in self._monitored_cols}
            return
        dup_keys = set(self.duplicate_keys or ())
        excl = set(self.exclude_cols or ())
        unknown_excl = excl - set(frame.numeric) - set(frame.categorical)
        if unknown_excl:
            raise ValueError(
                f"exclude_cols not in dataframe: {sorted(unknown_excl)}")
        monitored = []
        for name, values in frame.numeric.items():
            if name in excl:
                excluded[name] = "excluded by exclude_cols"
                continue
            if name in dup_keys:
                excluded[name] = "duplicate key column (identity, not a measurement)"
                continue
            finite = values[np.isfinite(values)]
            if len(finite) == 0:
                excluded[name] = "no finite reference values"
                continue
            if len(finite) < 0.5 * len(values):
                excluded[name] = "missing in more than 50% of reference rows"
                continue
            distinct = np.unique(finite)
            if len(distinct) <= 1:
                excluded[name] = "constant in reference"
                continue
            integer_valued = bool(np.all(finite == np.round(finite)))
            if integer_valued and len(distinct) >= 0.9 * len(finite):
                excluded[name] = ("ID-like: integer-valued with "
                                  "unique ratio >= 0.9")
                continue
            monitored.append(name)
        if not monitored:
            raise ValueError(
                "no eligible numeric columns to monitor; excluded: "
                + "; ".join(f"{k}: {v}" for k, v in excluded.items()))
        self._monitored_cols = monitored
        self.monitored_columns_ = list(monitored)
        self.excluded_columns_ = excluded

    def _clip_for_column(self, name, values):
        """Frozen winsorisation bounds for one monitored column."""
        flag = self.slice_mean_winsorise
        if isinstance(flag, Mapping):
            if name in flag:
                if not flag[name]:
                    return None
            elif not self._auto_mode:
                return None
            # unlisted auto column: fall through to auto rule
        elif not flag:
            return None
        finite = values[np.isfinite(values)]
        if self._auto_mode and not (
                isinstance(flag, Mapping) and flag.get(name)):
            # Count-like columns are never clipped in auto mode:
            # the [0.001,0.999] clip can sit inside the mass
            # (ClaimNb clip at 2 claims). Legacy target mode
            # keeps the global bool exactly.
            if (len(finite) and finite.min() >= 0
                    and np.all(finite == np.round(finite))
                    and len(np.unique(finite)) <= 20):
                return None
        if len(finite) >= 1000:
            lo, hi = np.quantile(finite, [0.001, 0.999])
            return (float(lo), float(hi))
        return None

    @property
    def _l1_monitored_arg(self):
        # Layer-1 calibration ignores slice_mean; in auto mode
        # pass no monitored columns to avoid slices x columns
        # means in every ladder window. Legacy exact.
        return [] if self._auto_mode else [self.target_col]

    def _l2_stats(self, frame):
        """Single helper for every Layer-2 statistic call (B1)."""
        return slice_mean_volume(
            frame, self._slice_labels, self._monitored_cols,
            self.min_slice_rows, clip=self._slice_mean_clips)

    # ------------------------------------------------------------ fit

    def fit(self, reference_df: pd.DataFrame,
            batch_col: str | None = None) -> "LayeredDetector":
        # v0.4 (SPEC §9-A12): with a batch column, Layer 2 may enter
        # temporal mode. The batch column is a time axis, not data:
        # it is removed before the monitored frame is built, so
        # Layer 1 and the A11 anchor see exactly the frame they saw
        # in v0.2/v0.3; the labels are kept aside for the batch
        # series.
        if batch_col is not None and self._auto_mode:
            raise ValueError(
                "batch_col (temporal mode) is not supported when "
                "target_col is None in v1; name a monitored "
                "column for temporal monitoring")
        batch_labels: np.ndarray | None = None
        if batch_col is not None:
            if batch_col not in reference_df.columns:
                raise ValueError(f"batch column {batch_col!r} not in dataframe")
            batch_labels = reference_df[batch_col].astype(str).to_numpy()
            reference_df = reference_df.drop(columns=[batch_col])
        frame = self._frame(reference_df)
        self._resolve_monitored(frame)
        self._slice_labels = sorted(set(frame.slices.tolist()))
        self._meta = build_meta(frame, self._slice_labels)
        self._robust = robust_baselines(frame, self._slice_labels,
                                        self.min_slice_rows)
        # v1.4 (SPEC §9-A23): constant keys, from the fit-time
        # robust baselines — robust scale exactly 0 with a finite
        # median.
        self._constant_median_keys = {
            (s, col) for (s, col), (med, scale) in self._robust.items()
            if np.isfinite(med) and scale == 0}
        # v1.3 (SPEC §9-A22): in temporal mode the Layer-1
        # calibration windows are drawn within single reference
        # batches — the scored unit is a batch. batch_labels align
        # with frame rows (the frame is the reference in row order).
        batch_groups: list[np.ndarray] | None = None
        if batch_labels is not None:
            batch_groups = [np.nonzero(batch_labels == lab)[0]
                            for lab in sorted(set(batch_labels.tolist()))]
        if batch_groups is not None and self.budget_layer1:
            # Temporal + budgeted: duplicate rates are drawn per
            # rung from within-batch windows inside the ladder
            # calibration (SPEC §9-A22); no pooled draw is needed.
            dup_rates = None
        else:
            dup_rates = self._duplicate_window_rates(frame)
        if self.budget_layer1:
            self._calibrate_layer1(frame, dup_rates,
                                   batch_groups=batch_groups,
                                   batch_labels=batch_labels)
            self._dup_baseline = None
        else:
            # v0.1 path (SPEC §9-A3): descriptive p95 baseline.
            self._dup_baseline = {
                k: float(np.nanpercentile(v, 95)) for k, v in dup_rates.items()}
            self.layer1_calibration_ = {}
            self._psi_thresholds = None
            self._median_z_cal = None
            self._dup_thresholds = None
            self._l1_by_size = None
            self._l1_sizes = []
            self._l1_season = None
        # v2.1 (SPEC §9-A32): the trailing Layer-1 window
        # starts as the calibration batches themselves
        # (temporal fits only — batch_groups is None in
        # window mode, and the window stays None there).
        self._trailing_counts = None
        self._trailing_medians = None
        self._trailing_ts = None
        self._ledger_levels = {}
        self.ledger_events_ = []
        if batch_groups is not None \
                and (self.layer1_trailing_batches > 0
                     or self.layer1_trailing_span_batches > 0):
            entries = [self._trailing_entry(frame.take(idx))
                       for idx in batch_groups]
            if self.layer1_trailing_span_batches > 0:
                # v2.6 (SPEC §9-A37): span governs — every
                # fit batch is stored with its batch index;
                # the span filter applies at score time.
                self._trailing_counts = [e[0] for e in entries]
                self._trailing_medians = [e[1] for e in entries]
                self._trailing_ts = list(range(len(entries)))
            else:
                w = self.layer1_trailing_batches
                self._trailing_counts = [e[0] for e in entries][-w:]
                self._trailing_medians = [e[1] for e in entries][-w:]
                self._trailing_ts = list(
                    range(len(entries)))[-w:]
        # Shuffle the buffer: update() evicts oldest-first, and if rows
        # arrived ordered by slice (partitioned deliveries do), a FIFO
        # buffer would drift slice-imbalanced and corrupt the volume
        # calibration. A uniform order makes eviction slice-proportional.
        perm = np.random.default_rng(self.seed + 31).permutation(len(frame))
        self._buffer = frame.take(perm)
        # v1.6 (SPEC §9-A26): reference-winsorisation bounds for
        # Layer-2 slice_mean — the [0.001, 0.999] quantiles of
        # the fit buffer's target values, computed once here
        # and frozen thereafter (rolling recalibration reuses
        # them; the statistic's definition must not drift with
        # the buffer).
        self._slice_mean_clips = {
            col: self._clip_for_column(col, frame.numeric[col])
            for col in self._monitored_cols}
        self._slice_mean_clip = (
            self._slice_mean_clips.get(self.target_col)
            if self.target_col is not None else None)
        self._buffer_cap = len(frame)
        self._updates_since_cal = 0
        self._score_counter = 0
        # v0.3 (SPEC §9-A11): anchor Layer 2's family model on the fit
        # buffer — studentising scales, centre-uncertainty sds and
        # support eligibility are computed ONCE, here, and never
        # re-estimated from the rolling buffer.
        # Frame guards are scoped out only when temporal mode
        # actually starts; batch_col with too few batches stays in
        # window mode and guards must still apply (Opus B4).
        self._fit_has_batches = (
            batch_labels is not None
            and len(set(batch_labels.tolist()))
            >= self.temporal_min_batches)
        windows = self._draw_l2_windows()
        self._calibration: dict[tuple, np.ndarray] | None = windows
        self._l2_anchor = self._compute_l2_anchor(windows)
        self._l2_generation = 0
        self._l2_null = self._build_l2_null(windows)
        self._record_layer2_calibration()
        # v0.4 (SPEC §9-A12): temporal mode, if the reference carries
        # enough distinct batches. `frame` is in reference-row order
        # (the buffer is a permutation of it), so batch membership is
        # read off the labels directly.
        self._temporal = None
        self._temporal_fit = None
        self._temporal_dirty = False
        self._temporal_refits = 0
        self.admission_log_ = []
        self._consec_rejects = 0
        self._guard_trip_outstanding = False
        self._shadow_levels = {}
        self._shadow_candidate = {}
        self._shadow_history = {}
        self._l1_batch_price = {}
        self._veto_price = {}
        self._startup_buffer = []
        self._startup_judged = False
        self._startup_seen = 0
        self._reanchor_summaries = []
        self._reanchor_decided = False
        self._startup_t_base = None
        self._aci_alpha = float(self.alpha)
        self._edetect_sr = 0.0
        self._edetect_ooc = set()
        self._edetect_episode_open = None
        self._temporal_lrv = {}
        self._guard_widen = {}
        self._guard_z_history = {}
        self._guard_offsets = {}
        self._last_guard_z = {}
        self._last_guard_values = {}
        self._admit_calls = 0
        self._last_series_t = None
        self._cusum = {}
        self.drift_guard_state_ = {}
        self._a13_deferrals = {}
        self.a13_deferrals_total_ = 0
        if batch_labels is not None:
            self._init_temporal(frame, batch_labels)
        self._record_layer2_calibration()
        # v0.9 (SPEC §9-A18): FIR head start, temporal mode only.
        # Every family statistic's CUSUM pair starts at
        # [+h/2, -h/2] so start-up drift trips the guard after
        # ~h/2 of accumulated evidence; under in-control data
        # the head start decays by k per batch. Window mode is
        # excluded (no start-up; a larger family would trip on
        # family-max noise). Statistics created after fit start
        # at zero, as do A17 re-baselines.
        if self.drift_guard and self.experimental_drift_guard_head_start \
                and self._temporal_fit is not None:
            half_h = self.drift_guard_h / 2.0
            for key in self._temporal_fit["keys"]:
                self._cusum[key] = [half_h, -half_h]
            self.drift_guard_state_ = {
                str(key): [half_h, -half_h] for key in
                sorted(self._cusum, key=str)}
        # v2.8 (SPEC §9-A39): between-batch prices,
        # frozen at fit. Each calibration batch is
        # scored through the ordinary Layer-1 path
        # against the pooled reference; the price of
        # a finding is the q95 of its value across
        # batches (batch-vs-pool construction — a
        # batch is part of the pool it is priced
        # against, biasing prices slightly low). The
        # veto price of a constant key is the largest
        # excursion of its per-batch levels from the
        # fit level.
        if batch_groups is not None and (
                self.layer1_between_batch_pricing
                or self.experimental_screen_priced_veto):
            if self.layer1_between_batch_pricing:
                values: dict[tuple, list[float]] = {}
                for bi, idx in enumerate(batch_groups):
                    sub = frame.take(idx)
                    st = compute_stats(
                        sub, self._meta, self._slice_labels,
                        self._l1_monitored_arg, self.min_slice_rows,
                        psi_min_slice_rows=self.psi_min_slice_rows,
                        median_min_slice_rows=self.median_min_slice_rows,
                        dup_min_slice_rows=self.dup_min_slice_rows,
                        slice_mean_clip=self._slice_mean_clips)
                    # v2.12 (SPEC §9-A43 item 5): with
                    # season-matching on, each fit batch
                    # is priced through its own class, so
                    # the q95 below pools season-normalised
                    # values.
                    entry = None
                    if self._l1_season is not None \
                            and self._temporal is not None \
                            and self._temporal.get(
                                "phase_mode") == "date" \
                            and self.seasonal_period == 7:
                        entry = self._l1_season.get(
                            self._season_class(int(
                                self._temporal["phases"][bi])))
                    if entry is not None:
                        self._apply_meta(st, sub, entry["meta"])
                        batch_findings = self._gates_findings(
                            st, n_rows=len(sub),
                            robust=entry["robust"],
                            l1_bundles=entry["by_size"],
                            l1_sizes=entry["sizes"])
                    else:
                        batch_findings = self._gates_findings(
                            st, n_rows=len(sub))
                    for f in batch_findings:
                        if f.statistic in ("psi", "slice_median") \
                                and np.isfinite(f.value):
                            values.setdefault(
                                (f.statistic, f.slice, f.column),
                                []).append(float(f.value))
                self._l1_batch_price = {
                    k: float(np.quantile(v, 0.95))
                    for k, v in values.items() if len(v) >= 4}
            if self.experimental_screen_priced_veto:
                for (s, col) in self._constant_median_keys:
                    arr = frame.numeric.get(col)
                    if arr is None:
                        continue
                    fit_level = self._robust[(s, col)][0]
                    levels = []
                    for idx in batch_groups:
                        sel = idx[frame.slices[idx] == s]
                        if len(sel):
                            levels.append(float(np.median(arr[sel])))
                    if levels:
                        self._veto_price[(s, col)] = max(
                            abs(l - fit_level) for l in levels)
        self._fitted = True
        return self

    def _window_indices(self, n: int, rng: np.random.Generator,
                        replace: bool = True) -> np.ndarray:
        # Layer-2 windows are bootstrap draws (with replacement): a
        # without-replacement window at a large fraction of the buffer
        # understates statistic variance by the finite-population
        # correction, which a fresh scored frame does not share — the
        # null would be anti-conservative (SPEC §9-A7). The duplicate
        # baseline is the exception (replace=False): bootstrap resampling
        # manufactures duplicate rows, swamping the statistic it baselines.
        return rng.choice(n, size=self.window_size, replace=replace)

    def _duplicate_window_rates(self, frame: FrameData) -> dict[tuple, np.ndarray]:
        """Duplicate rates over without-replacement reference windows,
        per key (global + per slice). Raw arrays: the v0.1 path reduces
        them to a p95 baseline; the budgeted path (A8/A9) derives a
        median centre and a calibrated, FPC-corrected spread."""
        return self._duplicate_rates_at(frame, self.window_size,
                                        batch_groups=None,
                                        seed=self.seed + 11)

    def _duplicate_rates_at(self, frame: FrameData, size: int,
                            batch_groups: list[np.ndarray] | None,
                            seed: int) -> dict[tuple, np.ndarray]:
        """Duplicate rates over without-replacement windows of
        ``size`` rows (v1.3, SPEC §9-A22). Pooled mode
        (batch_groups=None) at size=window_size with seed=seed+11
        reproduces the v0.2 draw stream exactly. Batch mode draws
        each window from a single reference batch, capped at the
        batch's size — the temporal scored unit is a batch."""
        rng = np.random.default_rng(seed)
        keys: list[tuple] = [("duplicate_rate", None, None)] + [
            ("duplicate_rate", s, None) for s in self._slice_labels]
        rates: dict[tuple, list[float]] = {k: [] for k in keys}
        n = len(frame)
        for _ in range(self.n_windows):
            if batch_groups is None:
                idx = rng.choice(n, size=size, replace=False) \
                    if size <= n else np.arange(n)
            else:
                g = batch_groups[int(rng.integers(len(batch_groups)))]
                if len(g) > size:
                    idx = g[rng.choice(len(g), size=size, replace=False)]
                else:
                    idx = g
            hashes = frame.row_hash[idx]
            win_slices = frame.slices[idx]
            _, inverse, cnts = np.unique(hashes, return_inverse=True,
                                         return_counts=True)
            rates[("duplicate_rate", None, None)].append(
                float((cnts[inverse] >= 2).mean()))
            # Per-slice rates are within-slice (SPEC §9-A9), matching
            # compute_stats: uniqueness over the slice's own rows only.
            for s in self._slice_labels:
                h_s = hashes[win_slices == s]
                if len(h_s) == 0:
                    rates[("duplicate_rate", s, None)].append(float("nan"))
                    continue
                _, inv_s, cnts_s = np.unique(h_s, return_inverse=True,
                                             return_counts=True)
                rates[("duplicate_rate", s, None)].append(
                    float((cnts_s[inv_s] >= 2).mean()))
        return {k: np.array(v) for k, v in rates.items()}

    # ------------------------------------------- v0.2 Layer-1 budgeting

    def _l1_ladder_sizes(self) -> list[int]:
        """The v1.3 size ladder (SPEC §9-A22): window_size, then
        integer halving while the current rung exceeds 32 rows, so
        the smallest rung lies in [16, 32] (or is window_size itself
        when window_size <= 32)."""
        sizes = [int(self.window_size)]
        while sizes[-1] > 32:
            sizes.append(max(16, sizes[-1] // 2))
        return sizes

    def _calibrate_layer1(self, frame: FrameData,
                          dup_rates: dict[tuple, np.ndarray] | None,
                          batch_groups: list[np.ndarray] | None = None,
                          batch_labels: np.ndarray | None = None) -> None:
        """Calibrate each Layer-1 family's thresholds so its clean
        family-wise fire rate sits at its budget (SPEC §9-A8/A9),
        at every rung of the v1.3 size ladder (SPEC §9-A22).

        Studentised max statistic per family over reference windows
        of the rung's size; in temporal mode the windows are drawn
        within single reference batches, because the scored unit is
        a batch. Layer 1 remains rules — this is calibration, not
        a guarantee (A1)."""
        budgets = self._family_budgets()
        w_boot = self.n_budget_windows or min(self.n_windows, 1000)
        sizes = self._l1_ladder_sizes()
        by_size, batch_record, ref_allowance = \
            self._calibrate_l1_bundles(frame, dup_rates, batch_groups,
                                       budgets, self.seed)
        self._l1_by_size = by_size
        self._l1_sizes = sorted(by_size)
        top = by_size[int(self.window_size)]
        # Legacy mirrors of the window_size rung (fallbacks and
        # older callers); score() selects per frame size (A22).
        self._psi_thresholds = top["psi"]
        self._dup_thresholds = top["dup"]
        self._median_z_cal = top["median_default"]
        source = "batch" if batch_groups is not None else "pooled"
        taus = {str(size): by_size[size]["taus"] for size in sizes}
        self.layer1_calibration_ = {
            "duplicate_rate": {"budget": budgets["duplicate_rate"],
                               "tau_studentised": float(
                                   top["taus"]["duplicate_rate"]),
                               "windows": int(self.n_windows),
                               "frame_sizes": list(sizes),
                               "window_source": source,
                               "taus_by_size": taus},
            "psi": {"budget": budgets["psi"],
                    "tau_studentised": float(top["taus"]["psi"]),
                    "windows": int(w_boot),
                    "frame_sizes": list(sizes),
                    "window_source": source,
                    "taus_by_size": taus,
                    # v1.5 (SPEC §9-A25): the reference-
                    # uncertainty allowance's form and whether
                    # it was applied in this fit (it is not
                    # applied when A23's batch price runs).
                    "reference_allowance": {
                        "form": "multiplicative (1 + s_j/n_j)",
                        "applied": bool(ref_allowance)}},
            "slice_median": {"budget": budgets["slice_median"],
                             "tau_studentised": float(
                                 top["taus"]["slice_median"]),
                             "windows": int(w_boot),
                             "frame_sizes": list(sizes),
                             "window_source": source,
                             "taus_by_size": taus},
        }
        if batch_record is not None:
            self.layer1_calibration_["batch_price"] = batch_record
        self._calibrate_l1_season(frame, batch_groups, batch_labels,
                                  budgets, by_size)

    def _calibrate_l1_bundles(self, frame: FrameData,
                              dup_rates, batch_groups,
                              budgets: dict[str, float],
                              seed_base: int):
        """The ladder construction (A22 + A23 + A25) over one
        reference frame: per-rung threshold bundles, the
        between-batch record (temporal fits with >= 4 batches),
        and whether the A25 allowance applied. Extracted at
        v2.12 (SPEC §9-A43) so the season-matched classes run
        the identical construction; with seed_base == self.seed
        the window draws are the pooled fit's, unchanged."""
        w_boot = self.n_budget_windows or min(self.n_windows, 1000)
        sizes = self._l1_ladder_sizes()
        # v1.5 (SPEC §9-A25): the PSI reference-uncertainty
        # allowance. The ladder's windows are drawn from the
        # calibration frame itself, so their PSI prices only
        # within-sample fluctuation; a scored frame is an
        # independent sample, and the reference's own sampling
        # error widens its PSI null by the factor (1 + s_j/n_j)
        # per key (see _calibrate_l1_rung). The allowance
        # applies wherever A23's between-batch price does not
        # run — pooled fits, and temporal fits with fewer than
        # 4 reference batches, which would otherwise get
        # neither mechanism.
        ref_allowance = batch_groups is None or len(batch_groups) < 4
        by_size: dict[int, dict] = {}
        for rung, size in enumerate(sizes):
            rng = np.random.default_rng(
                seed_base + 43 + 1_000_003 * rung)
            if rung == 0 and batch_groups is None:
                dup_rung = dup_rates
            else:
                dup_rung = self._duplicate_rates_at(
                    frame, size, batch_groups,
                    seed=seed_base + 11 + 999_983 * rung)
            by_size[size] = self._calibrate_l1_rung(
                frame, size, dup_rung, batch_groups, rng, w_boot, budgets,
                ref_allowance=ref_allowance)
        # v1.4 (SPEC §9-A23): the between-batch price. In temporal
        # fits with at least 4 reference batches, every Layer-1
        # statistic is also computed on each whole reference batch
        # and priced with the ladder's own construction; the
        # effective threshold at every rung is the max of the two
        # prices. The scored unit is the batch, so the reference
        # batches' own movement is part of the null the ladder
        # alone cannot see (its windows live inside one batch).
        batch_record = None
        if batch_groups is not None and len(batch_groups) >= 4:
            bb = self._price_l1_batches(frame, batch_groups, budgets)
            for bundle in by_size.values():
                for k, thr in bb["psi"].items():
                    bundle["psi"][k] = max(
                        bundle["psi"].get(k, 0.0), thr)
                for k, thr in bb["median"].items():
                    bundle["median"][k] = max(
                        bundle["median"].get(k, 0.0), thr)
                for k, (bc, be) in bb["dup"].items():
                    if k not in bundle["dup"]:
                        bundle["dup"][k] = (bc, be)
                        continue
                    lc, le = bundle["dup"][k]
                    # The reported baseline stays the ladder
                    # centre; the batch price enters through the
                    # excess (A23 item 1).
                    bundle["dup"][k] = (lc, max(le, bc + be - lc)) \
                        if np.isfinite(lc) else (bc, be)
            batch_record = {"batches": int(len(batch_groups)),
                            "taus": bb["taus"]}
        return by_size, batch_record, ref_allowance

    def _season_class(self, weekday: int) -> int:
        """The A43 class of a weekday: the weekday itself in
        per-weekday mode (1), weekday/weekend in mode 2."""
        if self.experimental_layer1_season_match == 1:
            return int(weekday)
        return 1 if weekday >= 5 else 0

    def _season_meta(self, frame_c: FrameData) -> dict:
        """Class metadata (SPEC §9-A43 item 2): the pooled bin
        edges / category lists with reference proportions
        computed from the class frame's rows."""
        out: dict = {}
        for name, m in self._meta.items():
            values = frame_c.numeric.get(
                name, frame_c.categorical.get(name))
            if values is None:
                out[name] = m
                continue
            idx = _bin_index(values, m)
            nb = len(m.ref_props)
            nm = ColumnMeta(name=m.name, kind=m.kind,
                            bin_edges=m.bin_edges,
                            categories=m.categories)
            nm.ref_props = _props(idx, nb)
            nm.ref_props_by_slice = {
                s: _props(idx[frame_c.slices == s], nb)
                for s in self._slice_labels}
            out[name] = nm
        return out

    def _calibrate_l1_season(self, frame: FrameData,
                             batch_groups, batch_labels,
                             budgets: dict[str, float],
                             pooled_by_size: dict) -> None:
        """Per-class Layer-1 calibrations (SPEC §9-A43), run
        after the pooled calibration, which they never alter.
        Inert — with the reason recorded — unless the fit is
        temporal with date-parsed labels and period 7."""
        self._l1_season = None
        mode = self.experimental_layer1_season_match
        if mode == 0:
            return
        record: dict = {"mode": mode, "active": False}
        self.layer1_calibration_["season_match"] = record
        if batch_groups is None or batch_labels is None:
            record["reason"] = "window-mode fit (no batches)"
            return
        if self.seasonal_period != 7:
            record["reason"] = "seasonal_period != 7"
            return
        labels = sorted(set(batch_labels.tolist()))
        parsed = self._parse_batch_dates(labels)
        if parsed is None:
            record["reason"] = "batch labels do not parse as dates"
            return
        groups_by_class: dict[int, list] = {}
        for pos, g in enumerate(batch_groups):
            c = self._season_class(int(parsed[pos].weekday()))
            groups_by_class.setdefault(c, []).append(g)
        season: dict[int, dict] = {}
        class_record: dict[str, dict] = {}
        saved_meta, saved_robust = self._meta, self._robust
        try:
            for c in sorted(groups_by_class):
                cgroups_global = groups_by_class[c]
                cframe = frame.take(
                    np.concatenate(cgroups_global))
                cgroups: list[np.ndarray] = []
                start = 0
                for g in cgroups_global:
                    cgroups.append(
                        np.arange(start, start + len(g)))
                    start += len(g)
                cmeta = self._season_meta(cframe)
                crobust = robust_baselines(
                    cframe, self._slice_labels, self.min_slice_rows)
                # The A32 fallback rule: the pooled baseline
                # stands where the class frame cannot support
                # a key (no finite median).
                merged_robust = dict(saved_robust)
                for k, v in crobust.items():
                    if np.isfinite(v[0]):
                        merged_robust[k] = v
                self._meta, self._robust = cmeta, merged_robust
                c_by_size, _rec, _allow = \
                    self._calibrate_l1_bundles(
                        cframe, None, cgroups, budgets,
                        self.seed + 7_000_019 * (c + 1))
                # duplicate_rate is not season-matched (A43
                # item 3): the pooled thresholds stand.
                for size, bundle in c_by_size.items():
                    bundle["dup"] = pooled_by_size[size]["dup"]
                season[c] = {"by_size": c_by_size, "meta": cmeta,
                             "robust": merged_robust,
                             "sizes": sorted(c_by_size)}
                class_record[str(c)] = {
                    "batches": int(len(cgroups_global)),
                    "rows": int(len(cframe))}
        finally:
            self._meta, self._robust = saved_meta, saved_robust
        self._l1_season = season
        record["active"] = True
        record["classes"] = class_record

    def _l1_batch_values(self, frame: FrameData,
                         batch_groups: list[np.ndarray]):
        """Every Layer-1 statistic computed on each whole reference
        batch (SPEC §9-A23), with per-finding scope rows. Median
        keys carry the family value — z for positive-scale keys,
        the raw change for constant keys — exactly as the rung
        calibration computes it."""
        vals: dict[tuple, list[float]] = {}
        scope: dict[tuple, list[float]] = {}
        dup_scope: dict[tuple, list[float]] = {}
        for g in batch_groups:
            bf = frame.take(g)
            st = compute_stats(
                bf, self._meta, self._slice_labels, self._l1_monitored_arg,
                self.min_slice_rows,
                psi_min_slice_rows=self.psi_min_slice_rows,
                median_min_slice_rows=self.median_min_slice_rows,
                dup_min_slice_rows=self.dup_min_slice_rows)
            counts = {s: float((bf.slices == s).sum())
                      for s in self._slice_labels}
            for (stat, s, col), v in st.items():
                key = (stat, s, col)
                if stat == "psi":
                    vals.setdefault(key, []).append(v)
                    scope.setdefault(key, []).append(
                        float(len(bf)) if s is None else counts[s])
                elif stat == "slice_median":
                    med_ref, scale = self._robust.get(
                        (s, col), (float("nan"),) * 2)
                    if np.isfinite(v) and np.isfinite(med_ref):
                        fv = abs(v - med_ref) / scale if scale > 0 \
                            else abs(v - med_ref)
                    else:
                        fv = float("nan")
                    vals.setdefault(key, []).append(fv)
                elif stat == "duplicate_rate":
                    vals.setdefault(key, []).append(v)
                    dup_scope.setdefault(key, []).append(
                        float(len(bf)) if s is None else counts[s])
        return vals, scope, dup_scope

    def _price_l1_batches(self, frame: FrameData,
                          batch_groups: list[np.ndarray],
                          budgets: dict[str, float]) -> dict:
        """Price the between-batch distribution (SPEC §9-A23) with
        the ladder's construction (A22): per-finding studentisation
        scales, the family max over the B batch values at the
        family's budget order statistic, and per-column floors at
        1.25 x the finding's own (1 - B_family) order statistic.
        The duplicate excess carries no FPC — batches are whole
        units, not windows. A finding with fewer than 3 finite
        batch values gets no batch price."""
        vals, scope, dup_scope = self._l1_batch_values(
            frame, batch_groups)
        n_batches = len(batch_groups)

        def _finite(vlist: list[float]) -> np.ndarray:
            arr = np.array(vlist, dtype=float)
            return arr[np.isfinite(arr)]

        # --- psi family ---
        psi_vals = {k: v for k, v in vals.items() if k[0] == "psi"}
        psi_scale: dict[tuple, float] = {}
        for key, vlist in psi_vals.items():
            finite = _finite(vlist)
            if len(finite) < 3:
                continue
            n_j = float(np.mean(scope[key])) if scope[key] else 0.0
            bins_j = len(self._meta[key[2]].ref_props)
            psi_scale[key] = max(
                float(np.median(finite)),
                (bins_j - 1) / (2.0 * n_j) if n_j > 0 else 0.0,
                1e-4)
        keys_psi = sorted(psi_scale,
                          key=lambda kv: (kv[0], str(kv[1]), str(kv[2])))
        m_psi = []
        for b in range(n_batches):
            cand = [psi_vals[k][b] / psi_scale[k] for k in keys_psi
                    if b < len(psi_vals[k])
                    and np.isfinite(psi_vals[k][b])]
            m_psi.append(max(cand) if cand else 0.0)
        tau_psi = _order_stat(np.array(m_psi), 1.0 - budgets["psi"])
        psi_thr = {}
        for k in keys_psi:
            psi_thr[k] = max(
                tau_psi * psi_scale[k],
                1.25 * _order_stat(_finite(psi_vals[k]),
                                   1.0 - budgets["psi"]))
        # --- slice_median family ---
        med_vals = {k: v for k, v in vals.items()
                    if k[0] == "slice_median"}
        med_scale: dict[tuple, float] = {}
        for key, vlist in med_vals.items():
            finite = _finite(vlist)
            if len(finite) < 3:
                continue
            med_a = float(np.median(finite))
            mad = float(np.median(np.abs(finite - med_a)))
            nonzero = finite[finite > 0]
            jump = float(np.median(nonzero)) if len(nonzero) else 0.0
            if (key[1], key[2]) in self._constant_median_keys:
                med_scale[key] = max(1.4826 * mad, jump)
            else:
                med_scale[key] = max(1.4826 * mad, jump, 0.02)
        keys_med = sorted(med_scale,
                          key=lambda kv: (kv[0], str(kv[1]), str(kv[2])))
        m_med = []
        for b in range(n_batches):
            cand = [_studentised(med_vals[k][b], med_scale[k])
                    for k in keys_med
                    if b < len(med_vals[k])
                    and np.isfinite(med_vals[k][b])]
            m_med.append(max(cand) if cand else 0.0)
        tau_med = _order_stat(np.array(m_med),
                              1.0 - budgets["slice_median"])
        med_thr = {}
        for k in keys_med:
            med_thr[k] = max(
                tau_med * med_scale[k],
                1.25 * _order_stat(_finite(med_vals[k]),
                                   1.0 - budgets["slice_median"]))
        # --- duplicate family ---
        dup_vals = {k: v for k, v in vals.items()
                    if k[0] == "duplicate_rate"}
        centre: dict[tuple, float] = {}
        spread: dict[tuple, float] = {}
        for key, vlist in dup_vals.items():
            finite = _finite(vlist)
            if len(finite) < 3:
                continue
            centre[key] = float(np.median(finite))
            if len(finite) >= 4:
                q1, q3 = np.quantile(finite, [0.25, 0.75])
                sp = float(q3 - q1) / 1.349
            else:
                sp = 0.0
            sc = float(np.mean(dup_scope[key])) if dup_scope[key] \
                else 0.0
            spread[key] = max(sp, 0.25 / max(sc, 1.0))
        keys_dup = sorted(centre,
                          key=lambda kv: (kv[0], str(kv[1]), str(kv[2])))
        m_dup = []
        for b in range(n_batches):
            cand = [(dup_vals[k][b] - centre[k]) / spread[k]
                    for k in keys_dup
                    if b < len(dup_vals[k])
                    and np.isfinite(dup_vals[k][b])]
            m_dup.append(max(cand) if cand else 0.0)
        tau_dup = _order_stat(np.array(m_dup),
                              1.0 - budgets["duplicate_rate"])
        dup_thr = {k: (centre[k], max(self.duplicate_excess,
                                      tau_dup * spread[k]))
                   for k in keys_dup}
        return {"psi": psi_thr, "median": med_thr, "dup": dup_thr,
                "taus": {"psi": float(tau_psi),
                         "slice_median": float(tau_med),
                         "duplicate_rate": float(tau_dup)}}

    def _calibrate_l1_rung(self, frame: FrameData, size: int,
                           dup_rates: dict[tuple, np.ndarray],
                           batch_groups: list[np.ndarray] | None,
                           rng: np.random.Generator, w_boot: int,
                           budgets: dict[str, float],
                           ref_allowance: bool = False) -> dict:
        """One rung of the ladder: the A8/A9 budgeting procedure at
        windows of ``size`` rows, with A22's per-finding median
        studentisation and per-column floors. With batch_groups
        None, size=window_size and the v0.2 rng stream, the window
        draws are v1.2's exactly."""
        n = len(frame)
        psi_vals: dict[tuple, list[float]] = {}
        med_z: dict[tuple, list[float]] = {}
        scope_rows: dict[tuple, list[float]] = {}
        for _ in range(w_boot):
            if batch_groups is None:
                idx = rng.choice(n, size=size, replace=True)
            else:
                g = batch_groups[int(rng.integers(len(batch_groups)))]
                idx = g[rng.choice(len(g), size=size, replace=True)]
            wf = frame.take(idx)
            st = compute_stats(wf, self._meta, self._slice_labels,
                               self._l1_monitored_arg, self.min_slice_rows,
                               psi_min_slice_rows=self.psi_min_slice_rows,
                               median_min_slice_rows=self.median_min_slice_rows,
                               dup_min_slice_rows=self.dup_min_slice_rows)
            counts = {s: float((wf.slices == s).sum())
                      for s in self._slice_labels}
            for (stat, s, col), v in st.items():
                if stat == "psi":
                    psi_vals.setdefault((stat, s, col), []).append(v)
                    scope_rows.setdefault((stat, s, col), []).append(
                        float(size) if s is None else counts[s])
                elif stat == "slice_median":
                    med_ref, scale = self._robust.get(
                        (s, col), (float("nan"),) * 2)
                    # v1.4 (SPEC §9-A23): constant keys (robust
                    # scale 0) enter the family on the raw change
                    # instead of sitting outside it under an
                    # exact-change rule; priced, they collapse
                    # back to exact-change wherever the reference
                    # never moves the median.
                    if np.isfinite(v) and np.isfinite(med_ref):
                        fv = abs(v - med_ref) / scale if scale > 0 \
                            else abs(v - med_ref)
                    else:
                        fv = float("nan")
                    med_z.setdefault((stat, s, col), []).append(fv)
        # --- psi family: per-finding scales, studentised max, and
        # A22's per-column floor (the finding's own window
        # distribution priced at its family budget level) ---
        psi_scale: dict[tuple, float] = {}
        for key, vals in psi_vals.items():
            arr = np.array(vals)
            finite = arr[np.isfinite(arr)]
            n_j = float(np.mean(scope_rows[key])) if scope_rows[key] else 0.0
            bins_j = len(self._meta[key[2]].ref_props)
            psi_scale[key] = max(
                float(np.median(finite)) if len(finite) else 0.0,
                (bins_j - 1) / (2.0 * n_j) if n_j > 0 else 0.0,
                1e-4)
        m_psi = []
        keys_psi = sorted(psi_vals,
                          key=lambda kv: (kv[0], str(kv[1]), str(kv[2])))
        for w in range(w_boot):
            cand = [psi_vals[k][w] / psi_scale[k] for k in keys_psi
                    if np.isfinite(psi_vals[k][w])]
            m_psi.append(max(cand) if cand else 0.0)
        tau_psi = _order_stat(np.array(m_psi), 1.0 - budgets["psi"])
        psi_thresholds = {}
        for k in keys_psi:
            arr = np.array(psi_vals[k])
            finite = arr[np.isfinite(arr)]
            floor_j = 1.25 * _order_stat(finite, 1.0 - budgets["psi"]) \
                if len(finite) else 0.0
            psi_thresholds[k] = max(tau_psi * psi_scale[k], floor_j)
        # v1.5 (SPEC §9-A25, as corrected 2026-12-03): the
        # reference-uncertainty allowance is MULTIPLICATIVE.
        # In PSI's quadratic approximation a frame of s_j
        # scope rows scored against a reference of n_j scope
        # rows has E[PSI] ~ (B-1)(1/s_j + 1/n_j), while the
        # ladder's bootstrap windows price only (B-1)/s_j;
        # the reference's sampling error widens the whole
        # null distribution, tail included, by the factor
        # (1 + s_j/n_j). s_j is the key's mean scope rows at
        # this rung (the rung's own scope accounting); n_j
        # is the key's calibration scope rows. No estimated
        # per-key quantity enters — the earlier split-half
        # delta form priced the same component with one noisy
        # draw per key and gave no allowance at all to keys
        # whose halves fell below the support floor (see the
        # amendment's second design correction).
        if ref_allowance:
            for k in keys_psi:
                n_j = len(frame) if k[1] is None else int(
                    (frame.slices == k[1]).sum())
                if n_j > 0:
                    s_j = float(np.mean(scope_rows[k])) \
                        if scope_rows.get(k) else float(size)
                    psi_thresholds[k] = psi_thresholds[k] * (
                        1.0 + s_j / n_j)
        # --- slice_median family: per-finding studentisation (A22;
        # v1.2 used one shared z threshold, which a heavy-tailed
        # column's ordinary noise could never reach and a quiet
        # column's could cross spuriously) ---
        med_scale: dict[tuple, float] = {}
        for key, vals in med_z.items():
            arr = np.array(vals)
            finite = arr[np.isfinite(arr)]
            if len(finite) == 0:
                continue
            med_a = float(np.median(finite))
            mad = float(np.median(np.abs(finite - med_a)))
            # A22 correction (2): on discrete columns the window z
            # is a point mass at 0 with unit atoms and the MAD
            # collapses; the scale also prices the statistic's own
            # typical jump (median of its nonzero window |z|).
            nonzero = finite[finite > 0]
            jump = float(np.median(nonzero)) if len(nonzero) else 0.0
            if (key[1], key[2]) in self._constant_median_keys:
                # Raw-change units (A23): no positive floor — a
                # reference that never moves the median must
                # price the threshold to exactly 0.
                med_scale[key] = max(1.4826 * mad, jump)
            else:
                med_scale[key] = max(1.4826 * mad, jump, 0.02)
        m_med = []
        keys_med = sorted(med_scale,
                          key=lambda kv: (kv[0], str(kv[1]), str(kv[2])))
        for w in range(w_boot):
            cand = [_studentised(med_z[k][w], med_scale[k])
                    for k in keys_med
                    if w < len(med_z[k]) and np.isfinite(med_z[k][w])]
            m_med.append(max(cand) if cand else 0.0)
        tau_med = _order_stat(np.array(m_med),
                              1.0 - budgets["slice_median"])
        med_thresholds = {}
        for k in keys_med:
            arr = np.array(med_z[k])
            finite = arr[np.isfinite(arr)]
            floor_j = 1.25 * _order_stat(
                finite, 1.0 - budgets["slice_median"])
            med_thresholds[k] = max(tau_med * med_scale[k], floor_j)
        # The default is a z-scale quantity: constant keys' raw
        # scales must not enter it (A23) — and constant keys never
        # consult it (see _gates_findings).
        z_scales = [med_scale[k] for k in keys_med
                    if (k[1], k[2]) not in self._constant_median_keys]
        med_default = float(tau_med * np.median(z_scales)) \
            if z_scales else float(self.median_z_threshold)
        # --- duplicate family: median centre + calibrated excess (A9),
        # priced at this rung's size ---
        f = min(size / max(n, 1), 0.95)
        fpc = 1.0 / np.sqrt(1.0 - f)
        centre: dict[tuple, float] = {}
        spread: dict[tuple, float] = {}
        for key, arr in dup_rates.items():
            finite = arr[np.isfinite(arr)]
            centre[key] = float(np.median(finite)) if len(finite) else float("nan")
            if len(finite) >= 4:
                q1, q3 = np.quantile(finite, [0.25, 0.75])
                sp = float(q3 - q1) / 1.349 * fpc
            else:
                sp = 0.0
            scope = float(size) if key[1] is None else \
                size * float(np.mean(frame.slices == key[1]))
            spread[key] = max(sp, 0.25 / max(scope, 1.0))
        m_dup = []
        for w in range(len(next(iter(dup_rates.values())))):
            cand = []
            for key, arr in dup_rates.items():
                if w < len(arr) and np.isfinite(arr[w]) \
                        and np.isfinite(centre[key]):
                    cand.append((arr[w] - centre[key]) / spread[key])
            m_dup.append(max(cand) if cand else 0.0)
        tau_dup = _order_stat(np.array(m_dup), 1.0 - budgets["duplicate_rate"])
        dup_thresholds = {
            key: (centre[key],
                  max(self.duplicate_excess, tau_dup * spread[key]))
            for key in dup_rates}
        return {"psi": psi_thresholds, "median": med_thresholds,
                "median_default": med_default, "dup": dup_thresholds,
                "taus": {"psi": float(tau_psi),
                         "slice_median": float(tau_med),
                         "duplicate_rate": float(tau_dup)}}

    def _draw_l2_windows(self) -> dict[tuple, np.ndarray]:
        """Layer-2 window statistics over windows of the *current*
        buffer (rolling, SPEC §2 as amended). Computed directly on
        the slice/target arrays — 2000 windows of the full statistic
        set would be wasted work (SPEC §9-A5)."""
        rng = np.random.default_rng(self.seed + 23)
        cols = []
        for col in self._monitored_cols:
            arr = self._buffer.numeric[col]
            clip = self._slice_mean_clips.get(col)
            if clip is not None:
                arr = np.clip(arr, clip[0], clip[1])
            cols.append((col, arr, np.isfinite(arr)))
        code_of = {s: i for i, s in enumerate(self._slice_labels)}
        codes = np.array([code_of[s] for s in self._buffer.slices])
        n_slices = len(self._slice_labels)
        per_key: dict[tuple, list[float]] = {}
        n = len(self._buffer)
        for _ in range(self.n_windows):
            idx = self._window_indices(n, rng)
            c = codes[idx]
            counts = np.bincount(c, minlength=n_slices).astype(float)
            for i, s in enumerate(self._slice_labels):
                per_key.setdefault(("slice_volume", s, None), []).append(
                    counts[i] / len(idx))
            for col, arr, finite in cols:
                f = finite[idx]
                fc = np.bincount(c[f], minlength=n_slices).astype(float)
                sums = np.bincount(c[f], weights=arr[idx][f],
                                   minlength=n_slices)
                for i, s in enumerate(self._slice_labels):
                    per_key.setdefault(("slice_mean", s, col),
                                       []).append(
                        float(sums[i] / fc[i])
                        if fc[i] >= self.min_slice_rows else float("nan"))
        return {k: np.array(v) for k, v in per_key.items()}

    def _compute_l2_anchor(self, windows: dict[tuple, np.ndarray]
                           ) -> dict[tuple, dict]:
        """The fit-anchored Layer-2 family model (SPEC §9-A11):
        per statistic, the studentising scale and centre-uncertainty
        sd from the FIT buffer and windows, plus support eligibility.
        Frozen at fit; rolling recalibration never re-estimates them,
        so a buffer whose rare rows have drained cannot shrink the
        null it is scored against."""
        buf = self._buffer
        n_buf = len(buf)
        anchor: dict[tuple, dict] = {}
        for key, arr in windows.items():
            stat, s, col = key
            a = arr[np.isfinite(arr)]
            slice_rows = int((buf.slices == s).sum())
            if len(a) == 0:
                scale, atom = 0.0, 1.0
            else:
                med = np.median(a)
                scale = 1.4826 * float(np.median(np.abs(a - med)))
                if scale <= 0:
                    scale = float(np.std(a))
                _, cnts = np.unique(a, return_counts=True)
                atom = float(cnts.max() / len(a))
            if stat == "slice_volume":
                p = slice_rows / max(n_buf, 1)
                sigma_centre = float(np.sqrt(
                    self.centre_kappa * p * (1.0 - p) / max(n_buf, 1)))
            else:
                v = buf.numeric[col][buf.slices == s]
                v = v[np.isfinite(v)]
                _clip = self._slice_mean_clips.get(col)
                if _clip is not None:
                    v = np.clip(v, _clip[0], _clip[1])
                sigma_centre = float(np.sqrt(
                    self.centre_kappa * np.var(v, ddof=1) / len(v))) \
                    if len(v) >= 2 else 0.0
            support_rows = slice_rows
            if self._auto_mode and stat == "slice_mean":
                support_rows = int(np.isfinite(
                    buf.numeric[col][buf.slices == s]).sum())
            reason = None
            if support_rows < self.l2_min_slice_rows:
                reason = (f"slice support {support_rows} < "
                          f"l2_min_slice_rows {self.l2_min_slice_rows}")
            elif atom > self.l2_max_atom:
                reason = (f"degenerate calibration distribution "
                          f"(atom {atom:.2f} > {self.l2_max_atom})")
            elif scale <= 0:
                reason = "zero calibration scale"
            if reason is None and stat == "slice_mean" and (
                    self.l2_min_cal_events > 0
                    or self.l2_min_frame_rows > 0
                    or self.l2_min_frame_events > 0
                    or self.l2_max_tail_ratio is not None):
                v_all = buf.numeric[col][buf.slices == s]
                v_all = v_all[np.isfinite(v_all)]
                if len(v_all):
                    _, cnts = np.unique(v_all, return_counts=True)
                    row_atom = float(cnts.max() / len(v_all))
                else:
                    row_atom = 1.0
                cal_events = (len(v_all) if self._auto_mode
                              else slice_rows) * (1.0 - row_atom)
                frame_base = (len(v_all) if self._auto_mode
                              else slice_rows)
                frame_rows = (frame_base / max(n_buf, 1)) * self.window_size
                frame_events = frame_rows * (1.0 - row_atom)
                if (self.l2_min_cal_events > 0
                        and cal_events < self.l2_min_cal_events):
                    reason = (f"calibration events {cal_events:.1f} < "
                              f"l2_min_cal_events {self.l2_min_cal_events}")
                elif not self._fit_has_batches and (
                        self.l2_min_frame_rows > 0
                        and frame_rows < self.l2_min_frame_rows):
                    reason = (f"expected frame slice rows "
                              f"{frame_rows:.1f} < l2_min_frame_rows "
                              f"{self.l2_min_frame_rows}")
                elif not self._fit_has_batches and (
                        self.l2_min_frame_events > 0
                        and frame_events < self.l2_min_frame_events):
                    reason = (f"expected frame events "
                              f"{frame_events:.1f} < "
                              f"l2_min_frame_events "
                              f"{self.l2_min_frame_events}")
                elif not self._fit_has_batches and (
                        self.l2_max_tail_ratio is not None
                        and len(a) >= 2 and scale > 0
                        and float(np.std(a)) / scale
                        > self.l2_max_tail_ratio):
                    reason = (f"frame tail ratio "
                              f"{float(np.std(a)) / scale:.2f} > "
                              f"l2_max_tail_ratio "
                              f"{self.l2_max_tail_ratio}")
            anchor[key] = {"eligible": reason is None, "reason": reason,
                           "scale": float(scale),
                           "sigma_centre": float(sigma_centre),
                           "slice_rows": slice_rows, "atom": float(atom)}
        return anchor

    def _build_l2_null(self, windows: dict[tuple, np.ndarray]) -> dict:
        """The current calibration's max-T null (SPEC §9-A11): per
        eligible statistic, augmented deviations
        |(window - centre) + delta|, delta ~ N(0, sigma_centre^2)
        with the FIT-anchored sigma, studentised by the FIT-anchored
        scale; the family max over windows is the null distribution
        for every adjusted p-value until the next recalibration."""
        anchor = self._l2_anchor or {}
        keys = [k for k in sorted(windows)
                if k[0] in ("slice_mean", "slice_volume")
                and anchor.get(k, {}).get("eligible")]
        centres: dict[tuple, float] = {}
        w = self.n_windows
        t = np.full((w, len(keys)), -np.inf)
        rng = np.random.default_rng(
            self.seed + 7919 * (self._l2_generation + 1) + 13)
        for j, k in enumerate(keys):
            arr = windows[k]
            a = arr[np.isfinite(arr)]
            centre = float(np.median(a)) if len(a) else float("nan")
            centres[k] = centre
            info = anchor[k]
            delta = rng.normal(0.0, info["sigma_centre"], size=w)
            dev = np.abs((arr - centre) + delta)
            dev = np.where(np.isfinite(arr), dev, -np.inf)
            t[:, j] = dev / info["scale"]
        maxima = t.max(axis=1) if keys else np.full(w, -np.inf)
        if keys and np.isfinite(maxima).any():
            argmax = np.argmax(
                np.where(np.isfinite(t), t, -np.inf), axis=1)
            finite_max = np.isfinite(maxima)
            self._l2_argmax_share = {
                str(k): float(np.mean(argmax[finite_max] == j))
                for j, k in enumerate(keys)}
        else:
            self._l2_argmax_share = {}
        return {"keys": keys, "centres": centres, "maxima": maxima,
                "windows": int(w)}

    def _record_layer2_calibration(self) -> None:
        anchor = self._l2_anchor or {}
        self.layer2_calibration_ = {
            "centre_kappa": self.centre_kappa,
            # v1.6 (SPEC §9-A26): the winsorisation bounds every
            # slice_mean in this calibration was computed under.
            "slice_mean_clip": (
                {"lo": self._slice_mean_clip[0],
                 "hi": self._slice_mean_clip[1],
                 "quantiles": [0.001, 0.999]}
                if self._slice_mean_clip is not None else None),
            "family_size": sum(1 for v in anchor.values() if v["eligible"]),
            "windows": int(self.n_windows),
            "generation": int(self._l2_generation),
            "statistics": {
                str(k): {"eligible": v["eligible"], "reason": v["reason"],
                         "scale": v["scale"],
                         "sigma_centre": v["sigma_centre"],
                         "slice_rows": v["slice_rows"], "atom": v["atom"]}
                for k, v in sorted(anchor.items(), key=lambda kv: str(kv[0]))},
        }
        # v0.4 (SPEC §9-A12): which Layer-2 null is in force, and the
        # temporal model's state when it is.
        temporal = self._temporal
        self.layer2_calibration_["mode"] = (
            "temporal" if temporal is not None else "window")
        if self._auto_mode:
            self.layer2_calibration_["monitored_columns"] = list(
                self.monitored_columns_)
            self.layer2_calibration_["excluded_columns"] = dict(
                self.excluded_columns_)
            self.layer2_calibration_["slice_mean_clips"] = {
                col: ({"lo": c[0], "hi": c[1],
                       "quantiles": [0.001, 0.999]} if c else None)
                for col, c in self._slice_mean_clips.items()}
            self.layer2_calibration_["guard_defaults"] = {
                "l2_min_cal_events": self.l2_min_cal_events,
                "l2_min_frame_rows": self.l2_min_frame_rows,
                "l2_min_frame_events": self.l2_min_frame_events,
                "l2_max_tail_ratio": self.l2_max_tail_ratio}
            self.layer2_calibration_["argmax_share"] = dict(
                getattr(self, "_l2_argmax_share", {}) or {})
        if temporal is not None:
            fit = self._temporal_fit or {"keys": [], "per_key": {},
                                         "excluded": {}, "draws": 0,
                                         "df": 0}
            next_t = temporal["next_t"]
            stats_rec: dict[str, dict] = {}
            for key in sorted(set(fit["per_key"]) | set(fit["excluded"]),
                              key=str):
                if key in fit["excluded"]:
                    stats_rec[str(key)] = {
                        "eligible": False, "reason": fit["excluded"][key]}
                else:
                    pk = fit["per_key"][key]
                    # v0.5 (SPEC §9-A14): the centre at next_t now
                    # includes the seasonal offset, and the record
                    # exposes the offset's posterior price and the
                    # full prediction factor there.
                    centre_next, factor_next = \
                        self._temporal_centre_factor(pk, float(next_t))
                    seas = pk.get("seasonal") or {}
                    phase_next = (self._phase_of(int(next_t))
                                  if self.seasonal_period > 0 else None)
                    stats_rec[str(key)] = {
                        "eligible": True, "slope": pk["slope"],
                        "intercept": pk["intercept"], "scale": pk["scale"],
                        "scale_fallback": pk["scale_fallback"],
                        "n_points": pk["n_points"],
                        "trend_b_eff": pk.get("b_eff"),
                        "trend_halflife": pk.get("trend_halflife"),
                        "centre_next_t": centre_next,
                        "seasonal_tau2": seas.get("tau2", 0.0),
                        "seasonal_offset_next_t": float(
                            seas.get("offsets", {}).get(phase_next, 0.0))
                        if phase_next is not None else 0.0,
                        "seasonal_postvar_next_t": float(
                            seas.get("postvar", {}).get(
                                phase_next, seas.get("tau2", 0.0)))
                        if phase_next is not None else 0.0,
                        "pred_factor_next_t": factor_next}
            self.layer2_calibration_["temporal"] = {
                "n_fit_batches": temporal["n_fit_batches"],
                "series_points": len(temporal["series"]),
                "next_t": int(next_t),
                "family_size": len(fit["keys"]),
                "sim_draws": fit["draws"], "sim_df": fit["df"],
                "seasonality": fit.get("seasonality") or {
                    "enabled": self.seasonal_period > 0,
                    "period": int(self.seasonal_period),
                    "phase_mode": temporal.get("phase_mode"),
                    "cycles_in_window": None, "status": "disabled",
                    "reason": None,
                    "min_cycles": float(self.seasonal_min_cycles),
                    "phases_observed": []},
                "statistics": stats_rec}

    # --------------------------------------- v0.4 temporal Layer 2

    def _init_temporal(self, frame: FrameData,
                       batch_labels: np.ndarray) -> None:
        """Build the per-statistic batch series from the reference's
        batches (SPEC §9-A12). Each batch is subsampled to
        window_size, seeded, exactly as scored frames are treated,
        and measured with the same statistic function. With fewer
        than temporal_min_batches distinct batches the detector
        stays in window mode."""
        labels = sorted(set(batch_labels.tolist()))
        if len(labels) < self.temporal_min_batches:
            return
        series: list[tuple[int, dict]] = []
        for pos, label in enumerate(labels):
            idx = np.nonzero(batch_labels == label)[0]
            if len(idx) > self.window_size:
                rng = np.random.default_rng(self.seed + 613 + pos)
                idx = np.sort(rng.choice(idx, size=self.window_size,
                                         replace=False))
            series.append((pos, slice_mean_volume(
                frame.take(idx), self._slice_labels, self._monitored_cols,
                self.min_slice_rows, clip=self._slice_mean_clips)))
        # v0.5 (SPEC §9-A14): each series point carries a seasonal
        # phase. Date-labelled batches give exact phases; anything
        # else falls back to positional phases (batch index mod
        # period). The rule in force is recorded.
        parsed = self._parse_batch_dates(labels)
        phases: list[int] = []
        for pos in range(len(labels)):
            if self.seasonal_period <= 0:
                phases.append(0)
            elif parsed is not None:
                if self.seasonal_period == 7:
                    phases.append(int(parsed[pos].weekday()))
                else:
                    phases.append(int((parsed[pos] - parsed[0]).days
                                      % self.seasonal_period))
            else:
                phases.append(pos % self.seasonal_period)
        self._temporal = {"series": series, "phases": phases,
                          "phase_mode": ("date" if parsed is not None
                                         else "position"),
                          "next_t": len(series),
                          "n_fit_batches": len(series)}
        self._last_series_t = len(series) - 1
        self._refit_temporal()

    @staticmethod
    def _parse_batch_dates(labels: list[str]) -> list | None:
        """Parse batch labels as dates, or return None. Only
        date-shaped labels (>= 8 chars, containing a separator) are
        attempted, so positional labels like "0".."30" or
        "chunk-3" never parse as epoch timestamps."""
        if not labels:
            return None
        if not all(isinstance(s, str) and len(s) >= 8
                   and ("-" in s or "/" in s) for s in labels):
            return None
        try:
            parsed = pd.to_datetime(labels)
        except (ValueError, TypeError, OverflowError):
            return None
        if parsed.isna().any():
            return None
        return list(parsed)

    def _phase_of(self, t: int) -> int:
        """Seasonal phase of a batch at time index t, by unit-cadence
        extrapolation from the last series point (SPEC §9-A14):
        phases advance by one per batch index. Only meaningful when
        seasonal_period > 0 and a temporal series exists."""
        temporal = self._temporal or {"series": [], "phases": []}
        t_last = temporal["series"][-1][0]
        phase_last = temporal["phases"][-1]
        return int((phase_last + (int(t) - t_last))
                   % self.seasonal_period)

    def _seasonal_offsets(self, phases_arr: np.ndarray,
                          resid: np.ndarray) -> dict:
        """DerSimonian–Laird partial pooling of per-phase residual
        offsets (SPEC §9-A14). Returns per-phase fitted offsets,
        posterior variances and shrinkage weights, the between-phase
        variance tau2, and the effective parameter count
        p_eff = sum of shrinkage weights. With seasonality disabled,
        fewer than two observed phases, or no estimable signal,
        everything is zero and the centre reduces to A12's trend
        line."""
        out = {"offsets": {}, "postvar": {}, "lam": {}, "tau2": 0.0,
               "p_eff": 0.0}
        if self.seasonal_period <= 0 or len(resid) < 3:
            return out
        groups: dict[int, list[float]] = {}
        for ph, r in zip(phases_arr, resid):
            if np.isfinite(r):
                groups.setdefault(int(ph), []).append(float(r))
        if len(groups) < 2:
            return out
        s2 = float(np.var(resid, ddof=1))
        if not np.isfinite(s2) or s2 <= 0:
            return out
        offsets: dict[int, float] = {}
        lam: dict[int, float] = {}
        tau2 = 0.0
        for _ in range(2):  # initial estimate + one refinement (A14)
            ns = {w: len(v) for w, v in groups.items()}
            means = {w: float(np.mean(v)) for w, v in groups.items()}
            b_tot = sum(ns.values())
            centre = sum(ns[w] * means[w] for w in groups) / b_tot
            q = sum((ns[w] / s2) * (means[w] - centre) ** 2
                    for w in groups)
            c_dl = (b_tot - sum(n * n for n in ns.values()) / b_tot) / s2
            tau2 = max(0.0, (q - (len(groups) - 1)) / c_dl) \
                if c_dl > 0 else 0.0
            lam = {w: (tau2 / (tau2 + s2 / ns[w]) if tau2 > 0 else 0.0)
                   for w in groups}
            offsets = {w: lam[w] * (means[w] - centre) for w in groups}
            adj = resid - np.array(
                [offsets.get(int(p), 0.0) for p in phases_arr])
            s2_new = float(np.var(adj, ddof=1))
            if not np.isfinite(s2_new) or s2_new <= 0:
                break
            converged = abs(s2_new - s2) <= 1e-12 * s2
            s2 = s2_new
            if converged:
                break
        out.update(offsets=offsets, lam=lam, tau2=float(tau2),
                   postvar={w: (1.0 - lam[w]) * tau2 for w in groups},
                   p_eff=float(sum(lam.values())))
        return out

    def _refit_temporal(self) -> None:
        """Refit the temporal null over the trailing series points
        (SPEC §9-A12): per statistic a Theil–Sen trend centre and a
        dof-inflated MAD residual scale; the family max null
        simulated from a multivariate t under the shrunk studentised
        residual correlation."""
        temporal = self._temporal
        assert temporal is not None
        # v1.0/v1.1 (SPEC §9-A19/A20): A13 deferral state — the
        # keys eligible at the previous fit. The shape screen's
        # deferral decision itself is per-statistic, made in
        # the screen block below from that statistic's own
        # CUSUM and its deferral count.
        prev_eligible = set((self._temporal_fit or {}).get("per_key", {}))
        points = temporal["series"][-self.temporal_window:]
        phases_win = temporal["phases"][-self.temporal_window:]
        anchor = self._l2_anchor or {}
        candidates = [k for k in sorted(anchor)
                      if k[0] in ("slice_mean", "slice_volume")
                      and anchor[k]["eligible"]]
        per_key: dict[tuple, dict] = {}
        excluded: dict[tuple, str] = {}
        for key in candidates:
            triples = [(t, s[key], ph) for (t, s), ph
                       in zip(points, phases_win)
                       if np.isfinite(s.get(key, np.nan))]
            ts = np.array([x[0] for x in triples], dtype=float)
            xs = np.array([x[1] for x in triples], dtype=float)
            phs = np.array([x[2] for x in triples], dtype=int)
            if len(ts) < self.temporal_min_batches:
                excluded[key] = (f"temporal support {len(ts)} < "
                                 f"temporal_min_batches "
                                 f"{self.temporal_min_batches}")
                continue
            # v0.6 (SPEC §9-A15): recency-weighted trend fit.
            # Weights decay exponentially over the point's position
            # in this statistic's window, half-life a fixed fraction
            # of the window length; the effective sample size and
            # the weighted t_bar/Sxx price the discounting into the
            # prediction factor and the scale's dof inflation.
            # Weighting disabled (or too few points) is A12's fit,
            # bit-for-bit: b_eff = B and the weighted moments are
            # the unweighted ones.
            b_pts = len(ts)
            if self.trend_half_life_frac is None or b_pts < 3:
                slope, intercept = _theil_sen(ts, xs)
                b_eff = float(b_pts)
                halflife = None
                t_bar = float(ts.mean())
                sxx = float(((ts - ts.mean()) ** 2).sum())
            else:
                halflife = max(self.trend_half_life_frac * b_pts, 1.0)
                rho = 0.5 ** (1.0 / halflife)
                w = rho ** np.arange(b_pts - 1, -1, -1, dtype=float)
                slope, intercept = _weighted_theil_sen(ts, xs, w)
                b_eff = float(w.sum() ** 2 / (w ** 2).sum())
                wn = w / w.mean()
                t_bar = float((wn * ts).sum() / wn.sum())
                sxx = float((wn * (ts - t_bar) ** 2).sum())
            resid = xs - (intercept + slope * ts)
            # v0.5 (SPEC §9-A14): per-phase seasonal offsets, partial
            # pooling; everything downstream (shape guard, residual
            # scale, correlation rows) uses seasonally adjusted
            # residuals. With seasonal_period=0 or no signal this is
            # the identity and the fit is A12's, bit-for-bit.
            seas = self._seasonal_offsets(phs, resid)
            adj = resid - np.array(
                [seas["offsets"].get(int(p), 0.0) for p in phs])
            b = len(ts)
            dof = float(np.sqrt(
                b_eff / max(b_eff - 2.0 - seas["p_eff"], 1.0))) \
                if b_eff > 2 else 1.0
            mad_scale = 1.4826 * float(np.median(
                np.abs(adj - np.median(adj))))
            sd_scale = float(np.std(adj))
            # Shape guard (SPEC §9-A13, applied to the adjusted
            # residuals per A14): a series whose residuals are
            # rare-event jumps has sd >> MAD scale (or MAD = 0 with
            # sd > 0) — the trend null's shape assumption fails for
            # it, and a MAD-studentised deviation manufactures
            # hundreds-of-sigma events. Excluded, with the reason
            # recorded; Layer 1 still watches the slice.
            if sd_scale > 0 and (mad_scale <= 0
                                 or sd_scale
                                 > self.temporal_max_tail_ratio
                                 * mad_scale):
                ratio = (float("inf") if mad_scale <= 0
                         else sd_scale / mad_scale)
                # v1.1/v1.2 (SPEC §9-A20/A21): defer this
                # statistic's exclusion only while its OWN
                # CUSUM stands past h — the guard's freeze on
                # this very statistic may be what made its
                # series heavy-tailed — and only up to
                # a13_deferral_cap deferrals per EPISODE: the
                # used count clears only after
                # a13_deferral_reset_refits consecutive
                # screen-clean refits, so threshold flicker
                # accumulates toward the cap instead of
                # resetting it.
                episode = self._a13_deferrals.setdefault(key, [0, 0])
                episode[1] = 0
                own = self._cusum.get(key)
                own_tripped = bool(
                    self.a13_guard_gating and own is not None
                    and (own[0] > self.drift_guard_h
                         or own[1] < -self.drift_guard_h))
                if own_tripped and key in prev_eligible \
                        and episode[0] < self.a13_deferral_cap:
                    episode[0] += 1
                    self.a13_deferrals_total_ += 1
                else:
                    self._a13_deferrals.pop(key, None)
                    excluded[key] = (
                        "rare-event dominated batch series (residual "
                        f"sd/MAD ratio {ratio:.1f} > "
                        f"{self.temporal_max_tail_ratio}); trend null "
                        "shape assumption fails (SPEC §9-A13)")
                    continue
            else:
                # Screen-clean refit: the episode's calm
                # streak grows; only a sustained calm clears
                # the used count (SPEC §9-A21).
                episode = self._a13_deferrals.get(key)
                if episode is not None:
                    episode[1] += 1
                    if episode[1] >= self.a13_deferral_reset_refits:
                        self._a13_deferrals.pop(key, None)
            scale = mad_scale * dof
            fallback = None
            if scale <= 0:
                scale = float(anchor[key]["scale"])
                fallback = "A11 fit-window scale (residual scale was 0)"
            if scale <= 0:
                excluded[key] = "zero temporal residual scale"
                continue
            per_key[key] = {"slope": float(slope),
                            "intercept": float(intercept),
                            "scale": float(scale),
                            "n_points": int(b),
                            "b_eff": float(b_eff),
                            "trend_halflife": (None if halflife is None
                                               else float(halflife)),
                            "t_bar": float(t_bar),
                            "sxx": float(sxx),
                            "scale_fallback": fallback,
                            "seasonal": seas}
        keys = sorted(per_key)
        m = len(keys)
        maxima: np.ndarray | None = None
        df_t = 3
        draws = int(self.temporal_sim_draws)
        if m:
            rows = []
            for (t, s), ph in zip(points, phases_win):
                vec = []
                for key in keys:
                    v = s.get(key, np.nan)
                    if not np.isfinite(v):
                        vec = None
                        break
                    pk = per_key[key]
                    off = pk["seasonal"]["offsets"].get(int(ph), 0.0)
                    vec.append((v - (pk["intercept"] + pk["slope"] * t
                                     + off))
                               / pk["scale"])
                if vec is not None:
                    rows.append(vec)
            # n_complete: the count of complete residual vectors —
            # the sample the correlation estimate and the simulated
            # null's df rest on (SPEC §9-A24 item 2; not the
            # per-statistic recency B_eff above).
            n_complete = len(rows)
            if n_complete >= max(m + 2, 5):
                mat = np.array(rows)
                with np.errstate(invalid="ignore", divide="ignore"):
                    corr = np.corrcoef(mat, rowvar=False)
                if not np.isfinite(corr).all():
                    corr = np.eye(m)
            else:
                # Too few complete residual vectors to estimate a
                # correlation: independence, the conservative
                # assumption for a max statistic (SPEC §9-A12).
                corr = np.eye(m)
                n_complete = max(n_complete, m + 2)
            lam = m / (m + max(n_complete, 1))
            corr = (1.0 - lam) * corr + lam * np.eye(m)
            # v0.5 (SPEC §9-A14): the simulated null's degrees of
            # freedom drop by the family's largest effective
            # seasonal parameter count — fitted offsets consume
            # residual dof, and the null must not pretend otherwise.
            p_eff_max = max((pk["seasonal"]["p_eff"]
                             for pk in per_key.values()), default=0.0)
            df_t = int(max(n_complete - 2 - int(np.ceil(p_eff_max)), 3))
            rng = np.random.default_rng(
                self.seed + 104729 + 7919 * self._temporal_refits)
            chol = np.linalg.cholesky(corr + 1e-10 * np.eye(m))
            z = rng.standard_normal((draws, m)) @ chol.T
            chi = rng.chisquare(df_t, size=draws)
            maxima = np.abs(z / np.sqrt(chi / df_t)[:, None]).max(axis=1)
        self._temporal_fit = {"keys": keys, "per_key": per_key,
                              "excluded": excluded, "maxima": maxima,
                              "draws": draws, "df": df_t,
                              "seasonality": self._seasonality_record(
                                  points, phases_win)}
        self._temporal_refits += 1
        self._temporal_dirty = False
        self._record_layer2_calibration()

    def _seasonality_record(self, points: list, phases_win: list
                            ) -> dict:
        """The seasonal fit's support state (SPEC §9-A14): how many
        full cycles the current refit window holds, which phases it
        observes, and whether the fit is `estimated` or
        `underdetermined`. Under-determined is a disclosed state —
        score() warns about it — never a silent one."""
        period = self.seasonal_period
        temporal = self._temporal or {}
        base = {"period": int(period),
                "phase_mode": temporal.get("phase_mode"),
                "min_cycles": float(self.seasonal_min_cycles)}
        if period <= 0:
            return {**base, "enabled": False, "cycles_in_window": None,
                    "status": "disabled", "reason": None,
                    "phases_observed": []}
        cycles = len(points) / period
        observed = sorted({int(p) for p in phases_win})
        reasons = []
        if cycles < self.seasonal_min_cycles:
            reasons.append(
                f"{cycles:.2f} full cycles in the refit window < "
                f"seasonal_min_cycles {self.seasonal_min_cycles:g}")
        if len(observed) < period:
            missing = sorted(set(range(period)) - set(observed))
            reasons.append(
                f"phase(s) {missing} unobserved in the refit window")
        return {**base, "enabled": True,
                "cycles_in_window": float(cycles),
                "status": ("underdetermined" if reasons else "estimated"),
                "reason": "; ".join(reasons) if reasons else None,
                "phases_observed": observed}

    def _temporal_centre_factor(self, pk: dict, t: float
                                ) -> tuple[float, float]:
        """(centre, prediction factor) for one statistic at time t
        under the temporal null (SPEC §9-A12/A14): the centre is the
        trend line plus the fitted seasonal offset for t's phase;
        the factor is the linear-prediction widening plus the
        offset's posterior variance in scale units — an unobserved
        phase is priced at the full prior variance tau2."""
        seas = pk.get("seasonal") or {}
        offset = 0.0
        postvar = 0.0
        if self.seasonal_period > 0:
            phase = self._phase_of(int(t))
            offset = float(seas.get("offsets", {}).get(phase, 0.0))
            postvar = float(seas.get("postvar", {}).get(
                phase, seas.get("tau2", 0.0)))
        centre = pk["intercept"] + pk["slope"] * t + offset
        # v0.6 (SPEC §9-A15): the 1/B term is 1/B_eff — the
        # recency weighting's effective sample size — and t_bar /
        # sxx are the weighted moments stored at refit. With
        # weighting disabled B_eff = B and this is A12's factor.
        factor = float(np.sqrt(
            1.0 + 1.0 / pk.get("b_eff", pk["n_points"])
            + (t - pk["t_bar"]) ** 2 / max(pk["sxx"], 1e-12)
            + postvar / max(pk["scale"], 1e-300) ** 2))
        return centre, factor

    def _temporal_deviations(self, stats: dict[tuple, float]
                             ) -> dict[tuple, float]:
        """Studentised deviations |T_j| of a frame's Layer-2
        statistics under the temporal trend null, at the current
        time index (SPEC §9-A12): deviation from the trend-predicted
        centre, in units of residual scale widened by the linear
        prediction factor for that horizon."""
        if self._temporal_dirty or self._temporal_fit is None:
            self._refit_temporal()
        fit = self._temporal_fit or {"keys": [], "per_key": {}}
        t = float((self._temporal or {}).get("next_t", 0))
        out: dict[tuple, float] = {}
        for key in fit["keys"]:
            pk = fit["per_key"][key]
            value = stats.get(key, float("nan"))
            if not np.isfinite(value):
                out[key] = float("nan")
                continue
            centre, factor = self._temporal_centre_factor(pk, t)
            out[key] = abs(value - centre) / (pk["scale"] * factor)
        return out

    def _swap_pair_findings(
            self, mean_info: dict[tuple, tuple],
            stats: dict[tuple, float],
            psi_flagged=None) -> list[Finding]:
        """Swap pair recovery (v1.3, SPEC §9-A22): a localisation
        annotation on existing detections, not a new test, in two
        evidence tiers. Tier 1: for each flagged slice_mean slice
        (the anchor), the partner is the opposite-signed slice
        (|z| >= 1 and pooled-cancellation ratio <= 0.65, i.e.
        magnitude balance; second chance |z| >= 0.5 with ratio
        <= 0.85, SPEC §9-A22) whose raw displacement best
        cancels the anchor's in the pair's pooled sum — the
        conservation signature of a within-pool permutation
        (n are the scored frame's slice shares; the ratio is
        scale-free). Tier 2: if exactly two slices have
        flagged PSI findings on the target column, neither is in
        a tier-1 pair, and their mean deviations are not
        contradictory, the pair is named from the gates evidence
        (a swap moves both pool members' distributions even
        when their means barely move). A pair is emitted only
        when a finding already flags, so pair findings cannot
        change any_flag, flagged_slices, any clean rate, or any
        admission decision.

        mean_info maps (statistic, slice, column) ->
        (z_signed, delta_raw, scale, p_value, flagged) for the
        slice_mean family under the active null. psi_flagged maps
        slice -> PSI value for flagged target-column PSI gates
        findings on this frame."""
        out: list[Finding] = []
        seen: set = set()
        paired: set = set()
        anchors = [k for k, v in mean_info.items() if v[4]]
        for key in sorted(anchors, key=lambda k: (str(k[1]), str(k[2]))):
            _, s_b, col = key
            z_b, d_b, scale_b, p_b, _ = mean_info[key]
            n_b = stats.get(("slice_volume", s_b, None), float("nan"))
            if not np.isfinite(n_b) or n_b <= 0:
                continue
            best: tuple[float, float, str, float] | None = None
            fallback: tuple[float, float, str, float] | None = None
            for (stat_a, s_a, col_a), (z_a, d_a, _sc, _p, _f) \
                    in mean_info.items():
                if col_a != col or s_a == s_b or stat_a != "slice_mean":
                    continue
                if not (np.isfinite(z_a) and np.isfinite(d_a)) \
                        or z_a * z_b >= 0.0:
                    continue
                n_a = stats.get(("slice_volume", s_a, None),
                                float("nan"))
                if not np.isfinite(n_a) or n_a <= 0:
                    continue
                pooled = abs(n_a * d_a + n_b * d_b)
                scale_ref = max(abs(n_a * d_a), abs(n_b * d_b))
                if scale_ref <= 0:
                    continue
                ratio = pooled / scale_ref
                cand = (ratio, -abs(z_a), s_a, d_a)
                if abs(z_a) >= 1.0 and ratio <= 0.65:
                    # Magnitude balance (A22): a swap's two pooled
                    # displacements are equal in expectation; a
                    # heavy-tailed noise slice cancelling a small
                    # fraction of the anchor's is not a partner.
                    if best is None or cand < best:
                        best = cand
                elif abs(z_a) >= 0.5 and ratio <= 0.85:
                    # Second chance (A22): the larger pool member's
                    # displacement can be genuinely sub-1-sigma on a
                    # real swap; a one-sided defect's noise
                    # candidates sit at ratio ~0.99 and stay blocked.
                    if fallback is None or cand < fallback:
                        fallback = cand
            if best is None:
                best = fallback
            if best is None:
                continue
            s_a, d_a = best[2], best[3]
            pair = tuple(sorted((s_a, s_b), key=str))
            if (pair, col) in seen:
                continue
            seen.add((pair, col))
            paired.update({(s_a, col), (s_b, col)})
            out.append(Finding(
                layer=STATISTICAL, statistic="swap_pair", slice=None,
                column=col, value=abs(d_a - d_b) / scale_b
                if scale_b > 0 else float("nan"),
                p_value=p_b, pair=pair, flagged=True))
        # Tier 2 (gates evidence), per monitored column.
        psi_by_col: dict = {}
        if psi_flagged:
            if all(isinstance(v, dict) for v in psi_flagged.values()):
                psi_by_col = psi_flagged
            else:
                psi_by_col = {self.target_col: psi_flagged}
        for col in sorted(psi_by_col, key=str):
            flagged = psi_by_col[col]
            if len(flagged) != 2:
                continue
            (s_a, v_a), (s_b, v_b) = sorted(
                flagged.items(), key=lambda kv: str(kv[0]))
            pair = (s_a, s_b)
            if (pair, col) in seen or {(s_a, col), (s_b, col)} & paired:
                continue
            def _z(s: str, col=col) -> float:
                info = mean_info.get(("slice_mean", s, col))
                return info[0] if info is not None else 0.0
            z_a, z_b = _z(s_a), _z(s_b)
            contradictory = bool(z_a * z_b > 0.0
                                 and min(abs(z_a), abs(z_b)) >= 1.0)
            if not contradictory:
                seen.add((pair, col))
                out.append(Finding(
                    layer=GATES, statistic="swap_pair", slice=None,
                    column=col, value=min(v_a, v_b),
                    pair=pair, flagged=True))
        return out

    def _temporal_findings(self, stats: dict[tuple, float],
                           psi_flagged=None
                           ) -> list[Finding]:
        """Layer-2 findings under the temporal null (SPEC §9-A12):
        p-values are max-T adjusted against the *simulated* family
        null — model-based, per A12's rewritten guarantee language,
        not conformal. Statistics excluded for lack of temporal
        support produce no finding and are reported as not
        monitored."""
        devs = self._temporal_deviations(stats)
        fit = self._temporal_fit or {"keys": [], "maxima": None,
                                     "draws": 0, "per_key": {}}
        maxima = fit["maxima"]
        draws = fit["draws"]
        out: list[Finding] = []
        p_of: dict[tuple, float] = {}
        # v2.10 (SPEC §9-A41): the ACI-adjusted level
        # when the controller is on, else alpha.
        alpha_eff = (self._aci_alpha
                     if self.experimental_temporal_aci
                     and not self.experimental_temporal_edetector
                     and self._aci_alpha is not None
                     else self.alpha)
        for key in fit["keys"]:
            dev = devs.get(key, float("nan"))
            if np.isfinite(dev) and maxima is not None:
                p = float((1.0 + np.sum(maxima >= dev)) / (draws + 1.0))
            else:
                p = float("nan")
            p_of[key] = p
            out.append(Finding(
                layer=STATISTICAL, statistic=key[0], slice=key[1],
                column=key[2], value=stats.get(key, float("nan")),
                p_value=p,
                flagged=bool(np.isfinite(p) and p <= alpha_eff)))
        # v1.3 (SPEC §9-A22): swap pair recovery — a localisation
        # annotation on the flagged slice_mean findings above.
        if maxima is not None:
            t = float((self._temporal or {}).get("next_t", 0))
            mean_info: dict[tuple, tuple] = {}
            for key in fit["keys"]:
                if key[0] != "slice_mean":
                    continue
                pk = fit["per_key"][key]
                value = stats.get(key, float("nan"))
                if not np.isfinite(value):
                    continue
                centre, factor = self._temporal_centre_factor(pk, t)
                scale = pk["scale"] * factor
                p = p_of.get(key, float("nan"))
                mean_info[key] = (
                    (value - centre) / scale, value - centre, scale, p,
                    bool(np.isfinite(p) and p <= alpha_eff))
            out.extend(self._swap_pair_findings(mean_info, stats,
                                                psi_flagged))
        return out

    def _ensure_calibration(self) -> dict[tuple, np.ndarray]:
        """Current Layer-2 window statistics, redrawing (and
        rebuilding the max-T null) after rolling updates invalidate
        them. Centres and window statistics track the buffer; the
        anchored scales/sigmas in the null do not (SPEC §9-A11)."""
        if self._calibration is None:
            self._calibration = self._draw_l2_windows()
            self._l2_generation += 1
            self._l2_null = self._build_l2_null(self._calibration)
            self._record_layer2_calibration()
        return self._calibration

    # ------------------------------------------------------------ score

    def score(self, df: pd.DataFrame) -> ScoreReport:
        if not self._fitted:
            raise RuntimeError("call fit() before score()")
        frame = self._frame(df)
        warnings: list[str] = []
        # v2.0 (SPEC §9-A31): while start-up admission
        # probation is active, say so on the report — the
        # calibration centre is a start-up state, and a
        # reader should not have to infer it.
        if (self._temporal is not None
                and self.admission_probation_batches > 0
                and self._admit_calls
                < self.admission_probation_batches):
            since = 0
            for e in reversed(self.admission_log_):
                if e.get("admitted"):
                    break
                since += 1
            warnings.append(
                f"start-up admission probation active "
                f"({self._admit_calls} of "
                f"{self.admission_probation_batches} start-up "
                f"admission decisions taken, "
                f"{self.admission_probation_batches - self._admit_calls} "
                f"remaining; {since} decisions since the last "
                f"admission): the calibration centre is a "
                f"start-up state")
        unknown = sorted(set(frame.slices.tolist()) - set(self._slice_labels))
        if unknown:
            warnings.append(f"slices not seen at fit, ignored per-slice: {unknown}")
        ineligible = [str(k) for k, v in sorted(
            (self._l2_anchor or {}).items(), key=lambda kv: str(kv[0]))
            if not v["eligible"]]
        if self._temporal_fit:
            ineligible += [str(k) for k in sorted(
                self._temporal_fit["excluded"], key=str)]
        if ineligible:
            warnings.append(
                "Layer-2 statistics not monitored (calibration support, "
                f"SPEC §9-A11/A12): {ineligible}")
        if self._auto_mode and self.excluded_columns_:
            warnings.append(
                "columns excluded from Layer-2 monitoring: "
                + "; ".join(f"{k} ({v})" for k, v in
                            sorted(self.excluded_columns_.items())))
        if self._auto_mode:
            absent = [c for c in self._monitored_cols
                      if c not in df.columns]
            if absent:
                warnings.append(
                    "monitored columns absent in scored frame, not "
                    f"monitored this batch: {absent}")
            empty_cols = [c for c in self._monitored_cols
                          if c in frame.numeric
                          and not np.isfinite(frame.numeric[c]).any()]
            if empty_cols:
                warnings.append(
                    "monitored columns with no finite values in "
                    "scored frame, not monitored this batch: "
                    f"{empty_cols}")
            nan_keys = []
            for (stat, sl, col), info in sorted(
                    (self._l2_anchor or {}).items(),
                    key=lambda kv: str(kv[0])):
                if (stat != "slice_mean" or not info["eligible"]
                        or col in empty_cols or col in absent
                        or col not in frame.numeric):
                    continue
                vals = frame.numeric[col][frame.slices == sl]
                if len(vals) and not np.isfinite(vals).any():
                    nan_keys.append((sl, col))
            if nan_keys:
                warnings.append(
                    "slice-columns with no finite values in "
                    "scored frame, not monitored this batch: "
                    f"{nan_keys}")
        if self._auto_mode:
            hot = {k: v for k, v in
                   (getattr(self, "_l2_argmax_share", {}) or {}).items()
                   if v > 0.25}
            if hot:
                warnings.append(
                    "family contamination check: statistic(s) "
                    "attain the family maximum in >25% of "
                    f"calibration windows: {hot}")
        # v0.5 (SPEC §9-A14): an under-determined seasonal fit is a
        # disclosed state, surfaced on every score report while it
        # lasts — the offsets are fitted (shrunk, priced), never
        # silently claimed.
        if self._temporal_fit:
            seas_rec = self._temporal_fit.get("seasonality") or {}
            if seas_rec.get("status") == "underdetermined":
                warnings.append(
                    "temporal seasonal offsets are under-determined "
                    f"({seas_rec.get('reason')}): the null is widened "
                    "by the offset posterior variance rather than "
                    "treating the offsets as known (SPEC §9-A14)")
        # v0.8 (SPEC §9-A17): a sustained drift-guard trip is a
        # disclosed state too — while any CUSUM stands past h,
        # admission is suspended and the calibration may be
        # stale. A status, not a finding: no alpha is spent.
        if self.drift_guard and self._cusum:
            n_tripped = sum(1 for s in self._cusum.values()
                            if s[0] > self.drift_guard_h
                            or s[1] < -self.drift_guard_h)
            if n_tripped:
                warnings.append(
                    "drift guard: admission suspended — calibration "
                    f"may be stale ({n_tripped} statistic(s) past "
                    "the drift threshold, SPEC §9-A17)")
        subsampled = False
        if len(frame) > self.window_size:
            rng = np.random.default_rng(self.seed + 1_000_003 * (self._score_counter + 1))
            idx = np.sort(rng.choice(len(frame), size=self.window_size,
                                     replace=False))
            frame = frame.take(idx)
            subsampled = True
        elif len(frame) < self.window_size:
            warnings.append(
                f"frame has {len(frame)} rows < window_size {self.window_size}: "
                "scored as-is; Layer-2 power is reduced, its alpha is not")
        self._score_counter += 1

        stats = compute_stats(frame, self._meta, self._slice_labels,
                              self._monitored_cols, self.min_slice_rows,
                              psi_min_slice_rows=self.psi_min_slice_rows,
                              median_min_slice_rows=self.median_min_slice_rows,
                              dup_min_slice_rows=self.dup_min_slice_rows,
                              slice_mean_clip=self._slice_mean_clips)
        findings: list[Finding] = []
        # v2.1 (SPEC §9-A32): in temporal mode the
        # Layer-1 PSI / median gates price against the
        # trailing admitted window; the frozen PSI is
        # kept for the drift ledger.
        ledger: list[dict] = []
        robust_override = None
        # v2.12 (SPEC §9-A43 item 4, as revised):
        # season-matching, when active for this
        # score, is the reference strategy — it
        # takes precedence over the trailing
        # window, which would otherwise always be
        # populated at span 308 and leave the
        # class path inert.
        season = None
        if self._l1_season is not None \
                and self._temporal is not None \
                and self._temporal.get("phase_mode") == "date" \
                and self.seasonal_period == 7:
            weekday = self._phase_of(int(self._temporal["next_t"]))
            season = self._l1_season.get(self._season_class(weekday))
        window = None if season is not None \
            else self._trailing_window()
        if window is not None:
            counts_w, medians_w = window
            frozen_psi = {k: v for k, v in stats.items()
                          if k[0] == "psi"}
            self._apply_trailing(stats, frame, counts_w)
            robust_override = self._trailing_robust(medians_w)
            ledger = self._ledger_entries(frozen_psi,
                                          n_rows=len(frame))
        # v2.12 (SPEC §9-A43): season-matched Layer-1
        # pricing — PSI is recomputed against the
        # class meta and the gates price from the
        # class bundles; a class absent at fit
        # leaves the pooled path in force.
        if season is not None:
            self._apply_meta(stats, frame, season["meta"])
            if robust_override is None:
                robust_override = season["robust"]
        gates = self._gates_findings(
            stats, n_rows=len(frame), robust=robust_override,
            l1_bundles=season["by_size"] if season else None,
            l1_sizes=season["sizes"] if season else None)
        # v2.8 (SPEC §9-A39): between-batch pricing —
        # a PSI / slice_median finding flags only
        # above max(its calibrated threshold, its
        # fit-frozen batch price). The recorded
        # threshold is unchanged.
        if self._l1_batch_price:
            for f in gates:
                if f.statistic in ("psi", "slice_median") \
                        and f.threshold is not None:
                    price = self._l1_batch_price.get(
                        (f.statistic, f.slice, f.column))
                    if price is not None and np.isfinite(f.value):
                        f.flagged = bool(
                            f.value > max(f.threshold, price))
        findings.extend(gates)
        # v1.3 (SPEC §9-A22): flagged target-column PSI gates are
        # the tier-2 evidence for swap pair recovery.
        psi_flagged: dict = {}
        for f in gates:
            if (f.statistic == "psi" and f.flagged
                    and f.slice is not None
                    and f.column in self._monitored_cols):
                psi_flagged.setdefault(f.column, {})[f.slice] = f.value
        stat_findings = self._statistical_findings(stats, psi_flagged)
        findings.extend(stat_findings)
        # v2.13 (SPEC §9-A44): the e-detector update —
        # once per scored batch, after its findings
        # are computed. The batch's statistical
        # findings (computed at the nominal alpha)
        # stand only on an alarm batch; on any other
        # batch they are gated off. Temporal mode
        # only; the ACI is inert while it is on.
        if self.experimental_temporal_edetector \
                and self._temporal is not None:
            # v2.17 (SPEC §9-A48): reportable = at
            # least one temporal finding flagged at
            # the family alpha, read before gating;
            # only consulted under the hold switch.
            temporal_fs = [f for f in stat_findings
                           if f.statistic in ("slice_mean",
                                              "slice_volume")]
            if self.experimental_edetect_episode_hold:
                # v2.17 (SPEC §9-A48 addenda): the
                # episode hold — the accumulator's
                # inputs are computed over LIVE keys
                # only; an alarm puts the batch's
                # flagged keys out of control; a
                # batch flagging exclusively
                # out-of-control keys is an ongoing
                # day (logged, never an alert).
                live = [f for f in temporal_fs
                        if (f.statistic, f.slice, f.column)
                        not in self._edetect_ooc]
                alarm = self._edetect_update(
                    [f.p_value for f in live],
                    reportable=any(f.flagged for f in live))
                t_now = int(self._temporal["next_t"])
                flagged_keys = {(f.statistic, f.slice,
                                 f.column)
                                for f in temporal_fs if f.flagged}
                if alarm and flagged_keys:
                    if self._edetect_episode_open is None:
                        self._edetect_episode_open = {
                            "t": t_now,
                            "keys": set(flagged_keys),
                            "ongoing_days": 0}
                        self.ledger_events_.append({
                            "t": t_now,
                            "event": "edetect_episode_onset",
                            "keys": sorted(str(k)
                                           for k in flagged_keys)})
                    else:
                        self._edetect_episode_open["keys"] \
                            |= flagged_keys
                    self._edetect_ooc |= flagged_keys
                elif flagged_keys and not any(
                        f.flagged for f in live):
                    if self._edetect_episode_open is not None:
                        self._edetect_episode_open[
                            "ongoing_days"] += 1
                    self.ledger_events_.append({
                        "t": t_now,
                        "event": "edetect_episode_ongoing",
                        "keys": sorted(str(k)
                                       for k in flagged_keys)})
            else:
                alarm = self._edetect_update(
                    [f.p_value for f in temporal_fs],
                    reportable=any(f.flagged
                                   for f in temporal_fs))
            if not alarm:
                for f in stat_findings:
                    f.flagged = False
        # v2.10 (SPEC §9-A41): the ACI update — once
        # per scored batch, after its findings are
        # computed, on the any-statistical-flag
        # event. Temporal mode only.
        if self.experimental_temporal_aci \
                and not self.experimental_temporal_edetector \
                and self._temporal is not None \
                and self._aci_alpha is not None:
            err = 1.0 if any(f.flagged for f in stat_findings) else 0.0
            self._aci_alpha = float(min(0.05, max(
                0.0005, self._aci_alpha + 0.005 * (self.alpha - err))))
        return ScoreReport(findings=findings, n_rows_input=len(df),
                           n_rows_scored=len(frame), subsampled=subsampled,
                           warnings=warnings, drift_ledger=ledger)

    def _l1_rung(self, n_rows: int) -> int | None:
        """The ladder rung governing a scored frame of ``n_rows``
        rows (SPEC §9-A22): the largest rung ≤ n_rows, else the
        smallest rung."""
        if not self._l1_sizes:
            return None
        rung = self._l1_sizes[0]
        for size in self._l1_sizes:
            if size <= n_rows:
                rung = size
        return rung

    def _l1_lookup(self, family: str, key: tuple, rung: int | None,
                   default, by_size=None, sizes=None):
        """A finding's threshold at the governing rung, falling back
        up the ladder (a finding uncomputable at the rung's
        calibration windows — e.g. a slice below the support floor
        at that size — inherits the next larger rung that priced
        it), then to ``default``. ``by_size``/``sizes`` override
        the pooled bundles (the A43 season classes)."""
        bundles = self._l1_by_size if by_size is None else by_size
        ladder = self._l1_sizes if sizes is None else sizes
        if bundles is None or rung is None:
            return default
        for size in ladder:
            if size >= rung and key in bundles[size][family]:
                return bundles[size][family][key]
        return default

    def _l1_rung_for(self, n_rows: int, sizes: list[int]) -> int | None:
        """The governing rung of ``n_rows`` on an explicit ladder
        (the A43 season classes carry the pooled ladder, but the
        selection is kept local to the bundles in use)."""
        if not sizes:
            return None
        rung = sizes[0]
        for size in sizes:
            if size <= n_rows:
                rung = size
        return rung

    # -------------------------------------------------- v2.1 trailing L1

    def _trailing_entry(self, frame: FrameData):
        """One batch's contribution to the trailing
        Layer-1 window (SPEC §9-A32): per-column bin
        counts (global and per slice, on the fit bins)
        and per-(slice, column) medians."""
        counts: dict = {}
        for name, m in self._meta.items():
            values = frame.numeric.get(name,
                                       frame.categorical.get(name))
            if values is None:
                continue
            idx = _bin_index(values, m)
            nb = len(m.ref_props)
            per_slice = {}
            for s in self._slice_labels:
                sel = idx[frame.slices == s]
                per_slice[s] = np.bincount(
                    sel[sel >= 0], minlength=nb).astype(float)
            counts[name] = (
                np.bincount(idx[idx >= 0],
                            minlength=nb).astype(float),
                per_slice)
        # Per-(slice, column) row reservoirs for the
        # trailing median baselines: the fit scale is a
        # ROW-level scale, so the trailing baseline must
        # pool rows (a scale over per-batch medians is in
        # different units and explodes the z — the first
        # build's bug, EVAL-V21). Up to 128 values per
        # (slice, column) per batch, stride-sampled.
        medians: dict = {}
        for name, values in frame.numeric.items():
            for s in self._slice_labels:
                v = values[frame.slices == s]
                v = v[np.isfinite(v)]
                if len(v) == 0:
                    continue
                if len(v) > 128:
                    v = v[np.linspace(0, len(v) - 1, 128).astype(int)]
                medians[(s, name)] = v
        return counts, medians

    def _trailing_window(self):
        """The active trailing window as (counts, medians)
        entry lists, or None when the trailing reference
        is inactive for this score (SPEC §9-A32/A37).

        Count mode (A32): the stored last-W admitted
        batches. Span mode (A37): the stored admitted
        batches with t > t_now - span, where t_now is
        the temporal next_t — if none survive the span
        (an admission gap longer than the span), the
        window is empty and the frozen reference prices
        the gates for this score."""
        if self._temporal is None or not self._trailing_counts:
            return None
        if self.layer1_trailing_span_batches > 0:
            t_now = int(self._temporal["next_t"])
            span = self.layer1_trailing_span_batches
            pairs = [(c, m) for c, m, t in zip(
                self._trailing_counts, self._trailing_medians,
                self._trailing_ts) if t > t_now - span]
            if not pairs:
                return None
            return [p[0] for p in pairs], [p[1] for p in pairs]
        if self.layer1_trailing_batches > 0:
            return (list(self._trailing_counts),
                    list(self._trailing_medians))
        return None

    def _trailing_active(self) -> bool:
        return self._trailing_window() is not None

    def _trailing_meta(self, counts_list: list) -> dict:
        """Fit bins/categories with proportions pooled
        from the trailing window's counts."""
        pooled: dict = {}
        for name, m in self._meta.items():
            total = None
            per_slice: dict = {}
            for counts in counts_list:
                if name not in counts:
                    continue
                g, ps = counts[name]
                total = g.copy() if total is None else total + g
                for s, c in ps.items():
                    per_slice[s] = (c.copy() if s not in per_slice
                                    else per_slice[s] + c)
            if total is None:
                pooled[name] = m
                continue
            nm = ColumnMeta(name=m.name, kind=m.kind,
                            bin_edges=m.bin_edges,
                            categories=m.categories)
            nm.ref_props = _props_from_counts(total)
            nm.ref_props_by_slice = {
                s: _props_from_counts(c) for s, c in per_slice.items()}
            pooled[name] = nm
        return pooled

    def _apply_trailing(self, stats: dict, frame: FrameData,
                        counts_list: list) -> None:
        """Overwrite the PSI values in ``stats`` with
        trailing-reference values (the frozen values are
        the caller's to keep for the ledger)."""
        self._apply_meta(stats, frame, self._trailing_meta(counts_list))

    def _apply_meta(self, stats: dict, frame: FrameData,
                    meta: dict) -> None:
        """Overwrite the PSI values in ``stats`` with values
        computed against an alternative reference meta (the
        trailing window's, A32; a season class's, A43)."""
        meta_t = meta
        for key in [k for k in stats if k[0] == "psi"]:
            _stat, s, col = key
            if col not in meta_t or not np.isfinite(stats[key]):
                continue
            m = meta_t[col]
            values = frame.numeric.get(col,
                                       frame.categorical.get(col))
            if values is None:
                continue
            idx = _bin_index(values, m)
            if s is not None:
                idx = idx[frame.slices == s]
            nb = len(m.ref_props)
            props = _props(idx, nb)
            ref = (m.ref_props if s is None
                   else m.ref_props_by_slice.get(s))
            if ref is None or not np.isfinite(props).all():
                continue
            stats[key] = _psi(props, ref)

    def _trailing_robust(self, medians_list: list) -> dict:
        """(median, robust scale) per (slice, column)
        from the window's pooled row reservoirs — the
        same formula and units as robust_baselines —
        with the fit baseline where the window has no
        values."""
        out = dict(self._robust)
        if not medians_list:
            return out
        keys = set()
        for med in medians_list:
            keys.update(med.keys())
        # Fit-constant keys keep the fit baseline: their
        # semantics (exact-change pricing, A23) are
        # fit-defined, and a trailing scale would mix
        # units in _gates_findings (round-7 EGM drift).
        keys -= self._constant_median_keys
        for key in keys:
            parts = [med[key] for med in medians_list
                     if key in med]
            if not parts:
                continue
            vals = np.concatenate(parts)
            if len(vals) < self.min_slice_rows:
                continue
            med = float(np.median(vals))
            mad = float(np.median(np.abs(vals - med)))
            q1, q3 = np.quantile(vals, [0.25, 0.75])
            scale = max(1.4826 * mad, float(q3 - q1) / 1.349)
            out[key] = (med, scale)
        return out

    def _ledger_entries(self, frozen_psi: dict,
                        n_rows: int) -> list[dict]:
        """The drift ledger for this score (SPEC §9-A32):
        global frozen PSI values with their levels;
        transitions are logged to ledger_events_."""
        rung = self._l1_rung(n_rows)
        entries = []
        t = (int(self._temporal["next_t"])
             if self._temporal is not None
             else len(self.admission_log_))
        for (stat, s, col), value in sorted(
                frozen_psi.items(),
                key=lambda kv: (str(kv[0][1]), str(kv[0][2]))):
            if s is not None or not np.isfinite(value):
                continue
            thr = self._l1_lookup("psi", (stat, s, col), rung,
                                  self.psi_threshold)
            if not thr or not np.isfinite(thr):
                continue
            ratio = value / thr
            level = (0 if ratio < 1 else 1 if ratio < 2
                     else 2 if ratio < 4 else 3)
            entries.append({"column": col, "psi": float(value),
                            "threshold": float(thr), "level": level})
            old = self._ledger_levels.get(col)
            if old != level and (old is not None or level >= 1):
                # transitions, plus the onset when the
                # first scored batch is already displaced
                self.ledger_events_.append(
                    {"t": t, "column": col,
                     "from_level": old, "to_level": level})
            self._ledger_levels[col] = level
        return entries

    def _gates_findings(self, stats: dict[tuple, float],
                        n_rows: int | None = None,
                        robust: dict | None = None,
                        l1_bundles: dict | None = None,
                        l1_sizes: list | None = None) -> list[Finding]:
        out: list[Finding] = []
        # v1.3 (SPEC §9-A22): budgeted thresholds are selected from
        # the size ladder at the scored frame's size. v2.12
        # (SPEC §9-A43): an explicit bundle set (a season class)
        # replaces the pooled bundles when given.
        by_size = self._l1_by_size if l1_bundles is None else l1_bundles
        ladder = self._l1_sizes if l1_sizes is None else l1_sizes
        rung = (self._l1_rung_for(n_rows, ladder)
                if n_rows is not None else None)
        bundle = by_size.get(rung) if (
            by_size is not None and rung is not None) else None
        # G1 duplicate rule: excess over the reference baseline.
        # Budgeted (A8/A9): baseline = window median, threshold = the
        # calibrated excess at the governing rung. Unbudgeted: A3's
        # p95 baseline + fixed excess.
        if bundle is not None:
            dup_items = [(key, base, exc) for key, (base, exc)
                         in bundle["dup"].items()]
        elif self._dup_thresholds is not None:
            dup_items = [(key, base, exc) for key, (base, exc)
                         in self._dup_thresholds.items()]
        else:
            dup_items = [(key, base, self.duplicate_excess)
                         for key, base in (self._dup_baseline or {}).items()]
        for key, baseline, excess in dup_items:
            value = stats.get(key, float("nan"))
            over = value - baseline if np.isfinite(value) else float("nan")
            out.append(Finding(
                layer=GATES, statistic="duplicate_rate", slice=key[1],
                column=None, value=value, threshold=excess,
                baseline=baseline,
                flagged=bool(np.isfinite(over) and over > excess)))
        # G3 PSI rule: effect-size threshold on the PSI value itself
        # (budgeted: the per-finding calibrated threshold at the
        # governing rung — studentised family price, with A22's
        # per-column floor; the fixed psi_threshold governs only
        # the unbudgeted path, SPEC §9-A22).
        for (stat, s, col), value in sorted(
                stats.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), str(kv[0][2]))):
            if stat != "psi":
                continue
            thr = self.psi_threshold
            if bundle is not None:
                thr = self._l1_lookup("psi", (stat, s, col), rung,
                                      self.psi_threshold,
                                      by_size=by_size, sizes=ladder)
            elif self._psi_thresholds is not None:
                thr = self._psi_thresholds.get((stat, s, col), self.psi_threshold)
            out.append(Finding(
                layer=GATES, statistic="psi", slice=s, column=col,
                value=value, threshold=thr,
                flagged=bool(np.isfinite(value) and value > thr)))
        # G4 unit/range rule: slice median in robust-scale units.
        # Budgeted: the per-finding calibrated threshold at the
        # governing rung (A22). Constant columns (robust scale 0)
        # are priced inside the family on the raw change since
        # v1.4 (SPEC §9-A23) — the price collapses to 0, the old
        # exact-change rule, wherever the reference never moves
        # the median; the unbudgeted path keeps A3's exact-change
        # rule verbatim.
        z_default = self.median_z_threshold if self._median_z_cal is None \
            else self._median_z_cal
        if bundle is not None:
            z_default = bundle["median_default"]
        for (stat, s, col), value in sorted(
                stats.items(), key=lambda kv: (kv[0][0], str(kv[0][1]), str(kv[0][2]))):
            if stat != "slice_median":
                continue
            z_thr = z_default
            if bundle is not None:
                z_thr = self._l1_lookup("median", (stat, s, col), rung,
                                        z_default,
                                        by_size=by_size, sizes=ladder)
            med_ref, scale = (self._robust if robust is None
                              else robust).get((s, col),
                                               (float("nan"),) * 2)
            if not np.isfinite(value) or not np.isfinite(med_ref):
                out.append(Finding(layer=GATES, statistic="slice_median",
                                   slice=s, column=col, value=float("nan"),
                                   threshold=z_thr,
                                   baseline=med_ref, flagged=False))
            elif scale > 0:
                z = abs(value - med_ref) / scale
                out.append(Finding(layer=GATES, statistic="slice_median",
                                   slice=s, column=col, value=z,
                                   threshold=z_thr,
                                   baseline=med_ref,
                                   flagged=bool(z > z_thr)))
            elif bundle is not None:
                # Constant within slice in the reference, budgeted
                # path (A23): the finding's value is the raw change
                # and its threshold is the family's price for it —
                # never the z-scale default, which is in other
                # units. Unpriced at every rung, the price is 0.
                change = abs(value - med_ref)
                thr_c = self._l1_lookup("median", (stat, s, col),
                                        rung, None,
                                        by_size=by_size, sizes=ladder)
                thr_c = 0.0 if thr_c is None else float(thr_c)
                out.append(Finding(layer=GATES, statistic="slice_median",
                                   slice=s, column=col,
                                   value=change, threshold=thr_c,
                                   baseline=med_ref,
                                   flagged=bool(change > thr_c)))
            else:  # constant within slice, unbudgeted: any change is real
                out.append(Finding(layer=GATES, statistic="slice_median",
                                   slice=s, column=col,
                                   value=abs(value - med_ref), threshold=0.0,
                                   baseline=med_ref,
                                   flagged=bool(value != med_ref)))
        return out

    def _statistical_findings(self, stats: dict[tuple, float],
                              psi_flagged=None
                              ) -> list[Finding]:
        """Layer-2 findings. In temporal mode (SPEC §9-A12) they come
        from the trend null; otherwise the v0.3 max-T rule (SPEC
        §9-A11): each eligible statistic's p-value is adjusted against
        the family-max null built from augmented deviations, so the
        family-wise any-slice event is what alpha controls. Statistics
        excluded at fit for lack of support produce no finding."""
        if self._temporal is not None:
            return self._temporal_findings(stats, psi_flagged)
        cal = self._ensure_calibration()
        null = self._l2_null or {"keys": [], "centres": {}, "maxima": None}
        maxima = null["maxima"]
        w = null["windows"]
        out: list[Finding] = []
        mean_info: dict[tuple, tuple] = {}
        for k in null["keys"]:
            value = stats.get(k, float("nan"))
            centre = null["centres"].get(k, float("nan"))
            info = (self._l2_anchor or {})[k]
            finite_windows = int(np.isfinite(cal[k]).sum()) \
                if k in cal else 0
            if np.isfinite(value) and np.isfinite(centre) \
                    and finite_windows >= 100 and maxima is not None:
                t_obs = abs(value - centre) / info["scale"]
                p = float((1.0 + np.sum(maxima >= t_obs)) / (w + 1.0))
                if k[0] == "slice_mean":
                    mean_info[k] = (
                        (value - centre) / info["scale"], value - centre,
                        info["scale"], p,
                        bool(p <= self.alpha))
            else:
                p = float("nan")
            out.append(Finding(
                layer=STATISTICAL, statistic=k[0], slice=k[1], column=k[2],
                value=value, p_value=p,
                flagged=bool(np.isfinite(p) and p <= self.alpha)))
        # v1.3 (SPEC §9-A22): swap pair recovery — a localisation
        # annotation on the flagged slice_mean findings above.
        out.extend(self._swap_pair_findings(mean_info, stats,
                                            psi_flagged))
        return out

    def _edetect_update(self, p_values,
                        reportable=None) -> bool:
        """One e-detector step (SPEC §9-A44): fold a
        scored batch's temporal p-values into the
        Shiryaev–Roberts statistic and report
        whether the batch alarms.

        The batch p-value is Bonferroni-corrected
        (min(1, K * p_min) over the K finite
        p-values), converted by the kappa=0.5
        calibrator e = 0.5 / sqrt(p_batch), and
        accumulated as R <- e * (1 + R). An alarm
        (R >= c, c = 1/0.0747) resets R to 0 —
        restart-after-alarm, the form the
        threshold's derivation assumes. A batch
        with no finite p-value makes no update
        and cannot alarm.

        v2.17 (SPEC §9-A48): with
        experimental_edetect_hold on, two changes.
        The Bonferroni factor is dropped — the
        incoming p-values are already max-T
        adjusted (_temporal_findings prices every
        key against the simulated family maxima),
        so K double-counts the family; p_batch is
        p_min. And a crossing on a batch with no
        reportable finding (reportable=False: no
        temporal finding flagged at the family
        alpha) neither alarms nor resets: R is
        capped at c, and the alarm fires on the
        next reportable batch while R sits at c
        (any such batch has e >= 5, so the
        crossing renews itself). The cap is a
        ceiling, not a latch — a weak batch
        (e < c/(1+c)) still decays R below c by
        the ordinary recursion. An alarm still
        requires a crossing since the last reset,
        so the A44 bound argument is unchanged."""
        if self.experimental_edetect_hold \
                and reportable is None:
            # v2.17 review guard: under the hold,
            # a missing reportable would silently
            # count as non-reportable and no batch
            # could ever alarm. The one caller
            # always passes it.
            raise ValueError(
                "reportable is required under "
                "experimental_edetect_hold")
        finite = [float(p) for p in p_values
                  if p is not None and np.isfinite(p)]
        if not finite:
            return False
        if self.experimental_edetect_hold:
            p_batch = min(finite)
        else:
            p_batch = min(1.0, len(finite) * min(finite))
        e = 0.5 / np.sqrt(max(p_batch, 1e-12))
        self._edetect_sr = float(e * (1.0 + self._edetect_sr))
        if self._edetect_sr >= self._edetect_threshold:
            if self.experimental_edetect_hold \
                    and not reportable:
                self._edetect_sr = float(self._edetect_threshold)
                return False
            self._edetect_sr = 0.0
            return True
        return False

    # ------------------------------------------------------------ update

    def update(self, df: pd.DataFrame) -> None:
        """Append an accepted (unflagged) frame to the rolling calibration
        buffer — the unconditional low-level append, unchanged for
        existing callers. Layer-2 window statistics and centres are
        redrawn from the buffer lazily, at most every
        ``recalibrate_every`` updates; Layer 2's studentising scales
        and centre-uncertainty sds stay anchored at fit (SPEC §9-A11)
        — the part of the yardstick that a drained buffer could
        corrupt does not move. Layer-1 baselines and budgeted
        thresholds stay frozen from fit. For scored batches, the
        screened policy admit() (SPEC §9-A12) is the caller-facing
        route; it decides first and appends through this same path."""
        if not self._fitted:
            raise RuntimeError("call fit() before update()")
        self._append_frame(df)

    def _append_frame(self, df: pd.DataFrame) -> None:
        frame = self._frame(df)
        if (set(frame.numeric) != set(self._buffer.numeric)
                or set(frame.categorical) != set(self._buffer.categorical)):
            raise ValueError("update frame columns differ from the fit frame")
        buf = self._buffer
        merged = FrameData(
            slices=np.concatenate([buf.slices, frame.slices]),
            numeric={k: np.concatenate([buf.numeric[k], frame.numeric[k]])
                     for k in buf.numeric},
            categorical={k: np.concatenate([buf.categorical[k],
                                            frame.categorical[k]])
                         for k in buf.categorical},
            row_hash=np.concatenate([buf.row_hash, frame.row_hash]),
        )
        if len(merged) > self._buffer_cap:
            # Re-shuffle before capping so the retained rows are a uniform
            # subsample (see fit(): ordered eviction corrupts calibration).
            perm = np.random.default_rng(
                self.seed + 41 + self._updates_since_cal).permutation(len(merged))
            merged = merged.take(perm[:self._buffer_cap])
        self._buffer = merged
        self._updates_since_cal += 1
        if self._updates_since_cal >= self.recalibrate_every:
            self._calibration = None
            self._l2_null = None
            self._updates_since_cal = 0

    # ------------------------------------------------------------ admission

    def _l2_signed_deviations(self, df: pd.DataFrame
                              ) -> dict[tuple, float]:
        """Per-statistic *signed* Layer-2 studentised deviations
        of a frame under the active null (SPEC §9-A16) — the
        drift guard's input. Temporal mode: (value - centre) /
        (scale x prediction factor) against the trend null.
        Window mode: (value - centre) / anchored scale over the
        same eligible family _l2_max_deviation screens on."""
        stats = slice_mean_volume(self._frame(df), self._slice_labels,
                                  self._monitored_cols, self.min_slice_rows,
                                  clip=self._slice_mean_clips)
        # v2.6 (SPEC §9-A37): the raw statistic values, kept
        # alongside the deviations — a guard re-baseline
        # records the accepted level in value units.
        self._last_guard_values = {}
        out: dict[tuple, float] = {}
        if self._temporal is not None:
            if self._temporal_dirty or self._temporal_fit is None:
                self._refit_temporal()
            fit = self._temporal_fit or {"keys": [], "per_key": {}}
            t = float((self._temporal or {}).get("next_t", 0))
            for key in fit["keys"]:
                pk = fit["per_key"][key]
                value = stats.get(key, float("nan"))
                if not np.isfinite(value):
                    continue
                self._last_guard_values[key] = float(value)
                centre, factor = self._temporal_centre_factor(pk, t)
                out[key] = (value - centre) / (pk["scale"] * factor)
            return out
        cal = self._ensure_calibration()
        null = self._l2_null or {"keys": [], "centres": {}}
        anchor = self._l2_anchor or {}
        for k in null["keys"]:
            value = stats.get(k, float("nan"))
            centre = null["centres"].get(k, float("nan"))
            if np.isfinite(value) and np.isfinite(centre) \
                    and k in cal and int(np.isfinite(cal[k]).sum()) >= 100:
                self._last_guard_values[k] = float(value)
                out[k] = (value - centre) / anchor[k]["scale"]
        return out

    def _update_drift_guard(self, df: pd.DataFrame) -> tuple[bool, float]:
        """Advance every statistic's CUSUM pair with this batch's
        signed deviations and report (tripped, cusum_max) after
        the update (SPEC §9-A16). Non-finite deviations leave
        that statistic's sums unchanged."""
        k = self.drift_guard_k
        devs = self._l2_signed_deviations(df)
        # v2.6 (SPEC §9-A37): the deviations the guard
        # consumed, kept for the re-centring offsets a
        # re-baseline records.
        self._last_guard_z = dict(devs)
        offsets = self._guard_offsets
        per_key = (self._temporal_fit or {}).get("per_key", {}) \
            if self._temporal is not None else {}
        t_now = float(self._temporal.get("next_t", 0)) \
            if self._temporal is not None else 0.0
        for key, z in devs.items():
            if not np.isfinite(z):
                continue
            off = offsets.get(key) if offsets else None
            if off is not None:
                # Re-centred guard (SPEC §9-A37, value
                # form): the offset is the accepted
                # level's deviation against the CURRENT
                # centre, recomputed per batch. The
                # centre appears in both the deviation
                # and the offset and cancels: the guard
                # consumes (x - v_accepted)/(scale x
                # factor), priced against the single
                # accepted batch's raw value until the
                # next re-baseline. (The z form — a fixed
                # offset — went stale as the centre
                # absorbed the level and re-tripped on
                # the opposite side; A37's correction.)
                if off["value"] is not None and key in per_key:
                    pk = per_key[key]
                    centre, factor = \
                        self._temporal_centre_factor(pk, t_now)
                    denom = pk["scale"] * factor
                    if np.isfinite(denom) and denom != 0:
                        z = z - (off["value"] - centre) / denom
                    else:
                        z = z - off["z"]
                else:
                    z = z - off["z"]
            if self.experimental_guard_self_pricing:
                # v2.7 (SPEC §9-A38, corrected form 2):
                # the guard prices its consumed
                # deviation by the consumed history's
                # own dispersion and dependence —
                # w = MAD(history) * sqrt(LRV(history)),
                # floored at 1, capped at 4, from past
                # batches only (the estimate never sees
                # the current batch), no widening before
                # 16 history points. The measured Power
                # mismatch is mostly scale (consumed sd
                # 2.26-2.44 on two keys), which refit
                # residuals cannot see: the trend centre
                # absorbs the wander in-window, while
                # one-step-ahead deviations keep both
                # the extrapolation error and the
                # dependence.
                hist = self._guard_z_history.setdefault(
                    key, deque(maxlen=120))
                w = 1.0
                if len(hist) >= 16:
                    arr = np.fromiter(hist, dtype=float)
                    med = float(np.median(arr))
                    mad = 1.4826 * float(
                        np.median(np.abs(arr - med)))
                    if mad > 0:
                        lrv = _long_run_variance(arr / mad)
                        self._temporal_lrv[key] = lrv
                        w = float(min(max(
                            mad * float(np.sqrt(lrv)), 1.0), 4.0))
                self._guard_widen[key] = w
                hist.append(float(z))
                z = z / w
            s = self._cusum.setdefault(key, [0.0, 0.0])
            s[0] = max(0.0, s[0] + z - k)
            s[1] = min(0.0, s[1] + z + k)
        self.drift_guard_state_ = {
            str(key): [float(s[0]), float(s[1])]
            for key, s in sorted(self._cusum.items(), key=lambda kv: str(kv[0]))}
        cusum_max = max((max(abs(s[0]), abs(s[1]))
                         for s in self._cusum.values()), default=0.0)
        tripped = any(s[0] > self.drift_guard_h
                      or s[1] < -self.drift_guard_h
                      for s in self._cusum.values())
        return bool(tripped), float(cusum_max)

    def _l2_max_deviation(self, df: pd.DataFrame) -> float:
        """The frame's largest Layer-2 studentised deviation under the
        active null — temporal |T_j|, or window-mode t_obs against the
        current calibration (SPEC §9-A12). The admission screen's
        statistic: sized for defect-sized deviations, far above the
        alpha firing threshold."""
        stats = slice_mean_volume(self._frame(df), self._slice_labels,
                                  self._monitored_cols, self.min_slice_rows,
                                  clip=self._slice_mean_clips)
        if self._temporal is not None:
            vals = [v for v in self._temporal_deviations(stats).values()
                    if np.isfinite(v)]
            return max(vals) if vals else 0.0
        cal = self._ensure_calibration()
        null = self._l2_null or {"keys": [], "centres": {}}
        anchor = self._l2_anchor or {}
        out = 0.0
        for k in null["keys"]:
            value = stats.get(k, float("nan"))
            centre = null["centres"].get(k, float("nan"))
            if np.isfinite(value) and np.isfinite(centre) \
                    and k in cal and int(np.isfinite(cal[k]).sum()) >= 100:
                out = max(out, abs(value - centre) / anchor[k]["scale"])
        return out

    def _constant_key_medians(self, df: pd.DataFrame
                              ) -> dict[tuple, float]:
        """This batch's slice medians for the constant
        keys (SPEC §9-A37): the observed levels the
        shadow tracker consumes. A key with no finite
        value in its slice is unobserved in this batch."""
        frame = self._frame(df)
        out: dict[tuple, float] = {}
        for key in sorted(self._constant_median_keys, key=str):
            s, col = key
            values = frame.numeric.get(col)
            if values is None:
                continue
            v = values[frame.slices == s]
            v = v[np.isfinite(v)]
            if len(v):
                out[key] = float(np.median(v))
        return out

    def _shadow_observe(self, medians: dict[tuple, float]
                        ) -> list[dict]:
        """Advance the constant-key shadow levels with one
        scored batch's observed levels (SPEC §9-A37) and
        adopt any level whose run reaches K. Adoption:
        the level becomes the key's admission reference,
        the drift guard re-baselines (before it consumes
        this batch), and the adoption is ledgered.
        Returns this batch's adoption records."""
        adopted: list[dict] = []
        k = self.experimental_shadow_level_k
        if k <= 0:
            return adopted
        for key, level in medians.items():
            base = self._robust.get(key, (float("nan"), 0.0))[0]
            ref = self._shadow_levels.get(key, base)
            if self.experimental_shadow_predominant:
                # v2.7 (SPEC §9-A38): the predominant
                # form — a level is adopted when it is
                # the most frequent level in the last
                # 2K observations with count >= K
                # (interruptions allowed); ties break
                # to the most recently seen.
                hist = self._shadow_history.setdefault(
                    key, deque(maxlen=2 * k))
                hist.append(level)
                counts: dict[float, int] = {}
                last_seen: dict[float, int] = {}
                for i, lv in enumerate(hist):
                    counts[lv] = counts.get(lv, 0) + 1
                    last_seen[lv] = i
                best = max(counts, key=lambda lv: (
                    counts[lv], last_seen[lv]))
                if counts[best] >= k and best != ref:
                    self._shadow_levels[key] = best
                    adopted.append({
                        "slice": key[0], "column": key[1],
                        "from_level": float(ref),
                        "to_level": float(best)})
                continue
            if level == ref:
                self._shadow_candidate.pop(key, None)
                continue
            cand = self._shadow_candidate.get(key)
            run = cand[1] + 1 if cand is not None \
                and cand[0] == level else 1
            if run >= k:
                self._shadow_levels[key] = level
                self._shadow_candidate.pop(key, None)
                adopted.append({
                    "slice": key[0], "column": key[1],
                    "from_level": float(ref),
                    "to_level": float(level)})
            else:
                self._shadow_candidate[key] = (level, run)
        if adopted:
            t = (int(self._temporal["next_t"])
                 if self._temporal is not None
                 else len(self.admission_log_))
            for rec in adopted:
                self.ledger_events_.append({
                    "t": t, "event": "shadow_level_adopted",
                    "slice": rec["slice"], "column": rec["column"],
                    "from_level": rec["from_level"],
                    "to_level": rec["to_level"]})
            if self.drift_guard:
                for key in self._cusum:
                    self._cusum[key] = [0.0, 0.0]
                self.drift_guard_state_ = {
                    str(key): [0.0, 0.0] for key in
                    sorted(self._cusum, key=str)}
                self._guard_trip_outstanding = False
                if self.experimental_guard_recentering:
                    # The adopting batch is not yet consumed;
                    # the previous batch's deviations are the
                    # accepted level's estimate (A37).
                    self._record_guard_offsets()
        return adopted

    def _record_guard_offsets(self) -> None:
        """Record the re-centring offsets at a guard
        re-baseline (SPEC §9-A37): per statistic, the
        deviation the guard most recently consumed and
        the raw statistic value it came from (the
        accepted level, in value units)."""
        self._guard_offsets = {
            key: {"z": float(z),
                  "value": (None if self._last_guard_values.get(key)
                            is None else
                            float(self._last_guard_values[key]))}
            for key, z in self._last_guard_z.items()}

    def _admission_gate_check(self, f: Finding,
                              shadow_median: float | None = None):
        """The admission gate screen's verdict on one
        finding (SPEC §9-A22 correction 1; §9-A33):
        (violated, floor, budgeted, rule). The screen applies
        the user-set rule floors — PSI above
        ``psi_threshold``, median z above
        ``median_z_threshold``, the constant-column
        exact-change rule, the duplicate rule as
        flagged — not score()'s budgeted thresholds,
        which are a stationary-frame calibration. With
        ``experimental_screen_budget_multiplier`` set
        (A33), a PSI/median finding violates only
        above max(floor, m x its budgeted threshold).
        ``budgeted`` is the finding's own calibrated
        threshold, recorded for attribution."""
        mult = self.experimental_screen_budget_multiplier
        if f.statistic == "psi":
            floor = self.psi_threshold
            budgeted = (float(f.threshold) if f.threshold is not None
                        else float("nan"))
            limit = floor
            rule = "floor"
            if mult is not None and np.isfinite(budgeted):
                limit = max(floor, mult * budgeted)
                rule = "max(floor, m*budgeted)"
            return (bool(np.isfinite(f.value) and f.value > limit),
                    float(floor), budgeted, rule)
        if f.statistic == "slice_median":
            if (f.slice, f.column) in self._constant_median_keys:
                if self.experimental_shadow_level_k > 0 \
                        and shadow_median is not None:
                    # v2.6 (SPEC §9-A37): the shadow screen —
                    # the batch's observed level is judged
                    # against the key's effective reference
                    # (the adopted shadow level, else the fit
                    # baseline), not against the fit baseline
                    # unconditionally. score()'s finding is
                    # untouched: the report flag stays.
                    key = (f.slice, f.column)
                    ref = self._shadow_levels.get(key, f.baseline)
                    rule = ("shadow_level" if key in
                            self._shadow_levels else "exact_change")
                    # v2.8 (SPEC §9-A39): the priced veto —
                    # the change must exceed the key's own
                    # calibration excursion range, not
                    # merely be nonzero. Price 0 (a truly
                    # constant key, or the switch off)
                    # keeps the exact rule.
                    price = (self._veto_price.get(key, 0.0)
                             if self.experimental_screen_priced_veto
                             else 0.0)
                    if price > 0:
                        rule = rule + "_priced"
                    return (bool(np.isfinite(shadow_median)
                                 and abs(shadow_median - ref) > price),
                            float(price),
                            float(f.threshold) if f.threshold
                            is not None else float("nan"), rule)
                # Constant-column rule (A23): the screen keeps the
                # exact-change rule even though score() now prices
                # the change — the finding's value is the raw
                # change in both paths, so any positive value
                # violates. Identified from the fit-time baselines,
                # not the (now priced) threshold.
                # v2.8 (SPEC §9-A39): with the priced veto on,
                # the change must exceed the key's calibration
                # excursion price instead of merely being
                # positive.
                price = (self._veto_price.get((f.slice, f.column), 0.0)
                         if self.experimental_screen_priced_veto
                         else 0.0)
                return (bool(np.isfinite(f.value) and f.value > price),
                        float(price),
                        float(f.threshold) if f.threshold is not None
                        else float("nan"),
                        "exact_change_priced" if price > 0
                        else "exact_change")
            if f.threshold == 0.0:  # degenerate calibrated default
                # The finding's own flag decided it; there
                # is no floor it was judged against.
                return (bool(f.flagged), float("nan"), 0.0, "flag")
            floor = self.median_z_threshold
            budgeted = float(f.threshold)
            limit = floor
            rule = "floor"
            if mult is not None:
                limit = max(floor, mult * budgeted)
                rule = "max(floor, m*budgeted)"
            return (bool(np.isfinite(f.value) and f.value > limit),
                    float(floor), budgeted, rule)
        if f.statistic == "duplicate_rate":
            # The duplicate screen already judges by the
            # budgeted excess (the finding's flag).
            thr = (float(f.threshold) if f.threshold is not None
                   else float("nan"))
            return (bool(f.flagged), thr, thr, "budgeted_excess")
        return (bool(f.flagged), float("nan"), float("nan"), "flag")

    def _admission_gate_violation(self, f: Finding) -> bool:
        return self._admission_gate_check(f)[0]

    def _judge_startup_buffer(self) -> None:
        """v2.9 (SPEC §9-A40): judge the buffered
        start-up sequence against the frozen fit
        extrapolation. For each temporal key a CUSUM
        pair (the guard's k and h, the A18 head
        start) accumulates the standardised
        residuals of the buffered values against
        intercept + slope at their stream positions;
        the first trip is the excision point.
        Batches before it are replayed through
        admit() in order; the rest are excised and
        logged. The placeholder log entries are
        replaced by the replayed decisions."""
        buf = self._startup_buffer
        self._startup_judged = True
        self._startup_buffer = []
        w = len(buf)
        # v2.18 (SPEC §9-A49): buffered batches have
        # consumed their time indices as they were
        # buffered, so the clock stands at the
        # window's end; the window's start is
        # recovered here and the clock is reset to
        # it, so the replay below proceeds at the
        # true positions exactly as before the
        # repair (A45 then closes at t0 + w).
        t0 = int(self._temporal["next_t"]) - w
        self._temporal["next_t"] = t0
        del self.admission_log_[-w:]
        # v2.15 (SPEC §9-A46): the changepoint
        # flavour of the judgement, when enabled.
        if self.experimental_startup_changepoint_judgement \
                and self._temporal_fit:
            self._judge_startup_changepoint(buf, t0, w)
            return
        cut = w
        if self.drift_guard and self._temporal_fit:
            per_key = self._temporal_fit["per_key"]
            series = [
                slice_mean_volume(
                    self._frame(df), self._slice_labels,
                    self._monitored_cols, self.min_slice_rows,
                    clip=self._slice_mean_clips)
                for df, _rep in buf]
            k, h = self.drift_guard_k, self.drift_guard_h
            for key in self._temporal_fit["keys"]:
                pk = per_key.get(key) or {}
                scale = pk.get("scale")
                if not scale or not np.isfinite(scale) \
                        or scale <= 0:
                    continue
                inter = pk.get("intercept", 0.0)
                slope = pk.get("slope", 0.0)
                sp, sm = h / 2.0, -h / 2.0
                for i, st in enumerate(series):
                    v = st.get(key)
                    if v is None or not np.isfinite(v):
                        continue
                    z = (v - (inter + slope * (t0 + i))) / scale
                    sp = max(0.0, sp + z - k)
                    sm = min(0.0, sm + z + k)
                    if sp > h or sm < -h:
                        cut = min(cut, i)
                        break
        for df, rep in buf[:cut]:
            self.admit(df, rep)
        excised = w - cut
        for i in range(excised):
            self.admission_log_.append({
                "t": t0 + cut + i, "admitted": False,
                "forced": False, "gates_fired": False,
                "max_deviation": float("nan"),
                "startup_excised": True})
        # v2.14 (SPEC §9-A45): excised batches consume
        # their time index. The replayed prefix
        # advanced next_t through admit(); without
        # this, the clock lags the true stream
        # position by the excision count for the
        # rest of the stream.
        if self._temporal is not None:
            self._temporal["next_t"] = t0 + w
        if excised:
            self.ledger_events_.append({
                "t": t0 + cut, "event": "startup_buffer_excised",
                "n_excised": int(excised)})

    def _judge_startup_changepoint(self, buf, t0: int,
                                   w: int) -> None:
        """v2.15 (SPEC §9-A46): the changepoint
        judgement. Per temporal key, fit a single
        step on the standardised residuals of the
        buffered values against the frozen fit
        extrapolation (the A40 centre): for each
        candidate changepoint tau, T(tau) =
        |sum_{i>=tau} z_i| / sqrt(n_tau) over the
        segment's finite values; the key's step is
        at the argmax when T >= 3.5 (the committed
        cutoff). The batch cut is the latest
        stepped key's tau — the baseline segment
        must be post-change for every stepped key.
        Batches before the cut are pre-baseline:
        not admitted, logged with their marker,
        and on the time axis (the A45 rule below
        applies unchanged). Batches from the cut
        are replayed through admit() as the
        baseline. A step at tau = 0 admits the
        whole window as the new baseline and logs
        the shift."""
        per_key = self._temporal_fit["per_key"]
        series = [
            slice_mean_volume(
                self._frame(df), self._slice_labels,
                self._monitored_cols, self.min_slice_rows,
                clip=self._slice_mean_clips)
            for df, _rep in buf]
        steps: dict[str, dict] = {}
        for key in self._temporal_fit["keys"]:
            pk = per_key.get(key) or {}
            scale = pk.get("scale")
            if not scale or not np.isfinite(scale) \
                    or scale <= 0:
                continue
            inter = pk.get("intercept", 0.0)
            slope = pk.get("slope", 0.0)
            z: list[float | None] = []
            for i, st in enumerate(series):
                v = st.get(key)
                if v is None or not np.isfinite(v):
                    z.append(None)
                else:
                    z.append((v - (inter + slope * (t0 + i)))
                             / scale)
            best_tau, best_t = None, 0.0
            for tau in range(w):
                seg = [x for x in z[tau:] if x is not None]
                if not seg:
                    continue
                # A46's committed form: sqrt(W - tau);
                # missing values only shrink the sum,
                # which makes the statistic
                # conservative, as committed.
                t_stat = abs(sum(seg)) / np.sqrt(w - tau)
                if t_stat > best_t:
                    best_tau, best_t = tau, t_stat
            if best_tau is not None and best_t >= 3.5:
                steps[str(key)] = {"tau": int(best_tau),
                                   "t_max": float(best_t)}
        cut = max((s["tau"] for s in steps.values()), default=0)
        for i in range(cut):
            self.admission_log_.append({
                "t": t0 + i, "admitted": False,
                "forced": False, "gates_fired": False,
                "max_deviation": float("nan"),
                "startup_prebaseline": True})
        # The pre-baseline batches consume their
        # time indices BEFORE the replay, so the
        # replayed segment is admitted at its true
        # positions (admit() assigns t from
        # next_t). Without this the segment lands
        # cut positions early — the A45 disease in
        # the new branch (found at the round's
        # first COMP9 measurement, EVAL-V35).
        if self._temporal is not None:
            self._temporal["next_t"] = t0 + cut
        for df, rep in buf[cut:]:
            self.admit(df, rep)
        if self._temporal is not None:
            self._temporal["next_t"] = t0 + w
        if steps:
            self.ledger_events_.append({
                "t": t0 + cut, "event": "startup_changepoint",
                "cut": int(cut), "steps": steps,
                "whole_window_shift": bool(cut == 0)})

    # --------------------------------------- v2.16 re-anchor (A47)

    @staticmethod
    def _ranks_and_mask(vals: np.ndarray):
        """Average ranks (1-based, ties averaged) of
        the finite values, placed at their positions,
        and the finite mask as floats. NaN positions
        get rank 0 and mask 0."""
        finite = np.isfinite(vals)
        ranks = np.zeros(len(vals))
        fv = vals[finite]
        if len(fv):
            order = np.argsort(fv, kind="stable")
            sorted_v = fv[order]
            rr = np.empty(len(fv))
            i = 0
            while i < len(fv):
                j = i
                while j + 1 < len(fv) \
                        and sorted_v[j + 1] == sorted_v[i]:
                    j += 1
                rr[i:j + 1] = 0.5 * (i + j) + 1.0
                i = j + 1
            placed = np.empty(len(fv))
            placed[order] = rr
            ranks[finite] = placed
        return ranks, finite.astype(float)

    @classmethod
    def _pettitt_family(cls, values_list):
        """The A47 step statistic (Pettitt 1979):
        per key, for each split, U = sum over
        prefix x segment of sgn(x_seg - x_pre)
        over finite points; the family maximum
        of |U| over keys and splits (the
        published unnormalised form — a
        pair-count-normalised form is
        uninformative, since an edge split
        reaches its ceiling with probability
        2/n per key under the null; A47's
        recorded drafting correction). Returns
        (max, key index, split) — split is the
        position of the first post-step
        point."""
        best = (0.0, -1, -1)
        for ki, vals in enumerate(values_list):
            ranks, mask = cls._ranks_and_mask(vals)
            n = len(vals)
            if mask.sum() < 2 or n < 2:
                continue
            cum_r = np.concatenate(([0.0], np.cumsum(ranks)))
            cum_m = np.concatenate(([0.0], np.cumsum(mask)))
            taus = np.arange(1, n)
            a = cum_m[taus]
            b = cum_m[-1] - a
            wr = cum_r[-1] - cum_r[taus]
            u = 2.0 * (wr - b * (b + 1.0) / 2.0) - a * b
            valid = (a > 0) & (b > 0)
            if not valid.any():
                continue
            stat = np.where(valid, np.abs(u), 0.0)
            j = int(np.argmax(stat))
            if stat[j] > best[0]:
                best = (float(stat[j]), ki, int(taus[j]))
        return best

    @classmethod
    def _pettitt_draw_maxima(cls, vals, idx):
        """One key's Pettitt maximum over splits
        under each row of the position-permutation
        matrix idx (draws x n)."""
        ranks, mask = cls._ranks_and_mask(vals)
        rp = ranks[idx]
        mp = mask[idx]
        cum_r = np.cumsum(rp, axis=1)
        cum_m = np.cumsum(mp, axis=1)
        a = cum_m[:, :-1]
        b = cum_m[:, -1:] - a
        wr = cum_r[:, -1:] - cum_r[:, :-1]
        u = 2.0 * (wr - b * (b + 1.0) / 2.0) - a * b
        stat = np.where((a > 0) & (b > 0), np.abs(u), 0.0)
        return stat.max(axis=1)

    def _step_permutation_p(self, values_list, phases,
                            observed, rng) -> float:
        """Price the observed family step maximum
        by joint permutation within phase class:
        each draw shuffles positions within each
        seasonal-phase class, the same shuffle
        applied to every key (A47 item 1a)."""
        n = len(phases)
        draws = int(self.temporal_sim_draws)
        idx = np.tile(np.arange(n), (draws, 1))
        for cls_ in sorted(set(int(p) for p in phases)):
            cols = np.nonzero(phases == cls_)[0]
            if len(cols) > 1:
                idx[:, cols] = rng.permuted(idx[:, cols], axis=1)
        fam = np.zeros(draws)
        for vals in values_list:
            fam = np.maximum(fam, self._pettitt_draw_maxima(
                vals, idx))
        return (1.0 + float(np.sum(fam >= observed))) \
            / (1.0 + draws)

    @staticmethod
    def _mk_family(values_list):
        """Mann–Kendall family maximum: per key,
        |S| over its finite values in order,
        normalised by the finite pair count."""
        best = (0.0, -1)
        for ki, vals in enumerate(values_list):
            fv = vals[np.isfinite(vals)]
            m = len(fv)
            if m < 2:
                continue
            sgn = np.sign(fv[None, :] - fv[:, None])
            s = float(np.triu(sgn, k=1).sum())
            stat = abs(s) / (m * (m - 1) / 2.0)
            if stat > best[0]:
                best = (float(stat), ki)
        return best

    def _mk_permutation_p(self, values_list, observed,
                          rng) -> float:
        """Price the segment trend maximum by joint
        permutation of the segment's positions
        (one shuffle for every key; not
        phase-restricted — A47 item 1b(iii))."""
        n = len(values_list[0])
        draws = int(self.temporal_sim_draws)
        idx = np.array([rng.permutation(n)
                        for _ in range(draws)])
        fam = np.zeros(draws)
        for vals in values_list:
            pv = vals[idx]
            diff = pv[:, None, :] - pv[:, :, None]
            sgn = np.sign(diff)
            sgn[~np.isfinite(sgn)] = 0.0
            s = np.triu(sgn, k=1).sum(axis=(1, 2))
            cnt = np.isfinite(pv).sum(axis=1)
            pairs = cnt * (cnt - 1) / 2.0
            stat = np.where(pairs > 0,
                            np.abs(s) / np.maximum(pairs, 1.0),
                            0.0)
            fam = np.maximum(fam, stat)
        return (1.0 + float(np.sum(fam >= observed))) \
            / (1.0 + draws)

    def _decide_startup_reanchor(self) -> None:
        """v2.16 (SPEC §9-A47): the one retrospective
        start-up decision. The test series per key
        is the fit points followed by the retained
        window summaries. A re-anchor fires only
        if a step is priced at the family alpha,
        the post-step segment holds at least
        temporal_min_batches finite points of the
        maximising key, and the segment shows no
        significant trend. Firing rebuilds the
        temporal series from the test points at
        or after t_base, resets the guard and
        shadow state to their fit-time values,
        refits, and logs a (never-flagging)
        ledger event. Not firing changes nothing
        — the run stays byte-identical to the
        switch being off."""
        self._reanchor_decided = True
        temporal = self._temporal
        if temporal is None or not self._temporal_fit:
            return
        keys = list(self._temporal_fit["keys"])
        summaries = list(self._reanchor_summaries)
        if not keys or not summaries:
            return
        n_fit = int(temporal["n_fit_batches"])
        points = [(int(t), s, int(ph))
                  for (t, s), ph in zip(
                      temporal["series"][:n_fit],
                      temporal["phases"][:n_fit])]
        points += [(int(t), s, int(ph))
                   for t, s, ph in summaries]
        points.sort(key=lambda p: p[0])
        phases = np.array([p[2] for p in points], dtype=int)
        values_list = [
            np.array([p[1].get(key, np.nan) for p in points],
                     dtype=float) for key in keys]
        rng = np.random.default_rng(self.seed + 555001)
        observed, ki, split = self._pettitt_family(values_list)
        if ki < 0:
            return
        p_step = self._step_permutation_p(
            values_list, phases, observed, rng)
        if p_step > self.alpha:
            return
        seg_key = values_list[ki][split:]
        n_seg = int(np.isfinite(seg_key).sum())
        if n_seg < self.temporal_min_batches:
            return
        seg_list = [v[split:] for v in values_list]
        obs_mk, _mk_ki = self._mk_family(seg_list)
        p_trend = self._mk_permutation_p(seg_list, obs_mk, rng)
        if p_trend <= self.alpha:
            return
        t_base = int(points[split][0])
        keep = [p for p in points if p[0] >= t_base]
        temporal["series"] = [(t, s) for t, s, _ph in keep]
        temporal["phases"] = [ph for _t, _s, ph in keep]
        self._last_series_t = keep[-1][0] if keep else None
        self._startup_t_base = t_base
        # Guard and shadow state back to their
        # fit-time values (the fit() reset list),
        # before the refit — as at fit, the refit
        # itself runs against a clean guard.
        self._cusum = {}
        self.drift_guard_state_ = {}
        self._guard_trip_outstanding = False
        self._guard_widen = {}
        self._guard_z_history = {}
        self._guard_offsets = {}
        self._last_guard_z = {}
        self._last_guard_values = {}
        self._shadow_levels = {}
        self._shadow_candidate = {}
        self._shadow_history = {}
        # The e-detector's Shiryaev-Roberts
        # statistic is likewise fit-time state
        # (fit() resets it); evidence accumulated
        # against the pre-step anchor must not
        # carry across the rebase. Added at the
        # round's EGM review — A47's reset list
        # omitted it; no measured arm runs the
        # e-detector under this switch, so the
        # addition changes no recorded result.
        self._edetect_sr = 0.0
        # v2.17 (SPEC §9-A48 addendum): a
        # re-anchor is also a re-baseline for
        # the episode hold — close any open
        # episode on the record, then clear.
        if self._edetect_episode_open is not None:
            ep = self._edetect_episode_open
            self.ledger_events_.append({
                "t": int(t_base),
                "event": "edetect_episode_closed",
                "keys": sorted(str(k) for k in ep["keys"]),
                "duration_days": int(t_base) - int(ep["t"]),
                "ongoing_days": int(ep["ongoing_days"]),
                "closed_by": "reanchor"})
        self._edetect_ooc = set()
        self._edetect_episode_open = None
        self._refit_temporal()
        if self.drift_guard \
                and self.experimental_drift_guard_head_start \
                and self._temporal_fit is not None:
            half_h = self.drift_guard_h / 2.0
            for key in self._temporal_fit["keys"]:
                self._cusum[key] = [half_h, -half_h]
            self.drift_guard_state_ = {
                str(key): [half_h, -half_h] for key in
                sorted(self._cusum, key=str)}
        self.ledger_events_.append({
            "t": t_base, "event": "startup_reanchor",
            "t_base": t_base, "p_step": float(p_step),
            "p_trend": float(p_trend),
            "key": str(keys[ki]),
            "segment_points": n_seg})

    def admit(self, df: pd.DataFrame, report: ScoreReport) -> bool:
        """Screened admission of one scored batch (SPEC §9-A12).

        Call once per scored batch, in scoring order; each call is
        one time step. The batch is admitted to calibration iff no
        Layer-1 rule floor is violated on it (SPEC §9-A22
        correction 1: the screen applies the user-set rule
        thresholds, not the budgeted score thresholds), its
        largest Layer-2 studentised deviation is at most
        ``admission_z``, and the drift guard's CUSUMs (SPEC
        §9-A16, if enabled) are not tripped by it — unless
        ``admission_max_gap`` consecutive batches have already
        been rejected, in which case it is force-admitted (and
        the event logged), so calibration staleness is bounded
        under any stream. Start-up admission probation (SPEC
        §9-A29/A30, opt-in via ``admission_probation_batches``)
        overrides all of the above inside its window: a
        probation rejection is neither admitted nor
        force-admitted, and is logged with ``probation: True``.
        On admission the rows append to the rolling buffer
        (update()'s path) and, in temporal mode, the batch's
        statistic vector appends to the series at its time index.
        Scored frames must not carry the batch column. Returns
        whether the batch was admitted; every decision is recorded
        in ``admission_log_``."""
        if not self._fitted:
            raise RuntimeError("call fit() before admit()")
        if self._auto_mode:
            raise NotImplementedError(
                "admit() is not supported when target_col is None "
                "in v1 (admission/drift-guard trip rates were "
                "calibrated at the single-column family size); "
                "use frozen calibration or update()")
        # v2.16 (SPEC §9-A47): the re-anchor's
        # window — while it is open, retain this
        # batch's statistic summary and phase.
        # Nothing is held back: the batch proceeds
        # through the ordinary admission path
        # below, exactly as if no window were
        # configured. The snapshot is read-only.
        reanchor_pending = bool(
            self.experimental_startup_reanchor
            and self._temporal is not None
            and self.experimental_startup_buffer_batches > 0
            and not self._reanchor_decided)
        if reanchor_pending:
            t_snap = int(self._temporal["next_t"])
            self._reanchor_summaries.append((
                t_snap,
                slice_mean_volume(
                    self._frame(df), self._slice_labels,
                    self._monitored_cols, self.min_slice_rows,
                    clip=self._slice_mean_clips),
                int(self._phase_of(t_snap))
                if self.seasonal_period > 0 else 0))
        # v2.9 (SPEC §9-A40): the start-up buffer —
        # the first W scored batches are held and
        # judged as a sequence when the window
        # closes (buffer now, judge later). No
        # admission, no guard advance, no rejection
        # counting inside the window. (v2.16: the
        # A47 re-anchor, when configured, governs
        # instead — this branch is not entered.)
        if self._temporal is not None \
                and self.experimental_startup_buffer_batches > 0 \
                and not self.experimental_startup_reanchor \
                and not self._startup_judged:
            self._startup_seen += 1
            self._startup_buffer.append((df, report))
            self.admission_log_.append({
                "t": int(self._temporal["next_t"]),
                "admitted": False, "forced": False,
                "gates_fired": False,
                "max_deviation": float("nan"),
                "startup_buffered": True})
            # v2.18 (SPEC §9-A49): the buffered batch
            # consumes its time index as it is buffered,
            # so the NEXT in-window batch is scored at
            # its true position. Before this repair
            # next_t stood at t0 for the whole window
            # and every in-window score read the frozen
            # t0 extrapolation (the defect recorded in
            # EVAL-V34 §1). The judgement recovers the
            # window's start as next_t - W; its own
            # arithmetic is unchanged.
            self._temporal["next_t"] += 1
            if self._startup_seen >= \
                    self.experimental_startup_buffer_batches:
                self._judge_startup_buffer()
            return False
        # v2.6 (SPEC §9-A37): the shadow tracker consumes
        # the batch before the screens judge it, so an
        # adoption on this batch governs this batch's own
        # constant-key verdicts.
        shadow_medians: dict[tuple, float] = {}
        adoptions: list[dict] = []
        if self.experimental_shadow_level_k > 0 \
                and self._constant_median_keys:
            shadow_medians = self._constant_key_medians(df)
            adoptions = self._shadow_observe(shadow_medians)
        gate_checks = [(
            f, *self._admission_gate_check(
                f, shadow_median=shadow_medians.get(
                    (f.slice, f.column))))
            for f in report.findings if f.layer == GATES]
        gates_fired = any(v for _f, v, _fl, _b, _r in gate_checks)
        max_dev = self._l2_max_deviation(df)
        # v0.7 (SPEC §9-A16): the drift guard's CUSUMs advance on
        # every scored batch — the evidence stream is the scored
        # batches, not the admitted ones — and a tripped guard
        # rejects like any other screen. Forced admission still
        # overrides it (anti-freeze); the sums are not cleared.
        # v1.9 (SPEC §9-A29/A30): the start-up probation
        # state is decided before the guard update, because
        # the freeze ablation arm must not advance it.
        self._admit_calls += 1
        in_window = bool(
            self._temporal is not None
            and self.admission_probation_batches > 0
            and self._admit_calls <= self.admission_probation_batches)
        flag_gated = bool(
            in_window and self.probation_flag_gated)
        freeze_guard = bool(
            in_window and not flag_gated
            and not self.experimental_probation_guard_advance)
        if freeze_guard:
            # A30 ablation arm: the v1.0 freeze baseline —
            # in-window batches neither enter calibration
            # nor advance the guard.
            guard_tripped = False
            cusum_max = max(
                (max(abs(s[0]), abs(s[1]))
                 for s in self._cusum.values()), default=0.0)
        elif self.drift_guard:
            guard_tripped, cusum_max = self._update_drift_guard(df)
        else:
            guard_tripped, cusum_max = (False, 0.0)
        if guard_tripped:
            # v2.5 (SPEC §9-A36): a trip stays outstanding
            # until the guard re-baselines; Arm A's reset
            # rule keys on it.
            self._guard_trip_outstanding = True
        forced = self._consec_rejects >= self.admission_max_gap
        admitted = bool(forced or (not gates_fired
                                   and max_dev <= self.admission_z
                                   and not guard_tripped))
        # Probation rejection (A29; A30's flag-gated form
        # rejects only flagged batches): a probation
        # rejection itself leaves _consec_rejects
        # untouched. In the ungated form every in-window
        # rejection is a probation rejection, so the
        # anti-freeze rule can neither fire inside the
        # window nor inherit a count from it. In the
        # flag-gated form an unflagged batch the screens
        # reject is NOT a probation rejection: it counts
        # toward _consec_rejects as usual, a forced
        # admission can fire inside the window, and if a
        # flagged batch arrives while the counter is at
        # the gap, probation cancels that forced admission
        # without resetting the counter (the next
        # unflagged batch is then force-admitted).
        probation = bool(in_window
                         and (not flag_gated or report.any_flag))
        if probation:
            admitted = False
            forced = False
        t_index = (self._temporal["next_t"] if self._temporal is not None
                   else len(self.admission_log_))
        entry = {
            "t": int(t_index), "admitted": admitted,
            "forced": bool(forced), "gates_fired": bool(gates_fired),
            "max_deviation": float(max_dev)}
        if gates_fired:
            # v2.2 (SPEC §9-A33): the deciding findings,
            # with the floor each was judged against and
            # its budgeted threshold.
            mult = self.experimental_screen_budget_multiplier
            entry["gate_violations"] = [
                {"statistic": f.statistic, "slice": f.slice,
                 "column": f.column, "value": float(f.value),
                 "floor": (None if fl != fl else float(fl)),
                 "budgeted": (None if b != b else float(b)),
                 "limit": (max(fl, mult * b)
                           if r == "max(floor, m*budgeted)"
                           else None if r == "flag" else float(fl)
                           if r == "floor" else float(fl)
                           if r in ("exact_change_priced",
                                    "shadow_level_priced") else 0.0
                           if r in ("exact_change", "shadow_level")
                           else (None if b != b else float(b))),
                 "rule": r}
                for f, v, fl, b, r in gate_checks if v]
        if not admitted:
            # v2.0 (SPEC §9-A31): name every screen that
            # failed, so the log attributes the rejection
            # instead of leaving it to be re-derived.
            # When "probation" is present it is the
            # deciding screen; the rest also failed.
            screens = []
            if probation:
                screens.append("probation")
            if gates_fired:
                screens.append("gates")
            if max_dev > self.admission_z:
                screens.append("deviation")
            if guard_tripped:
                screens.append("drift_guard")
            entry["rejection_screens"] = screens
        elif forced:
            # A forced admission overrode the screens that
            # failed; record them so the override is
            # visible downstream (round-6 Opus review).
            # The key is present only when a screen
            # actually failed (the log's convention).
            overridden = []
            if gates_fired:
                overridden.append("gates")
            if max_dev > self.admission_z:
                overridden.append("deviation")
            if guard_tripped:
                overridden.append("drift_guard")
            if overridden:
                entry["overridden_screens"] = overridden
        if probation:
            entry["probation"] = True
        if adoptions:
            # v2.6 (SPEC §9-A37): the adoption and its
            # guard re-baseline are part of this batch's
            # record (the re-baseline itself happened in
            # _shadow_observe, before the guard update).
            entry["shadow_level_adopted"] = adoptions
            if self.drift_guard:
                entry["drift_guard_rebased"] = True
        if self.drift_guard:
            entry["drift_guard_tripped"] = bool(guard_tripped)
            entry["cusum_max"] = float(cusum_max)
        self.admission_log_.append(entry)
        if admitted:
            self._append_frame(df)
            if self._temporal is not None \
                    and self._trailing_counts is not None:
                # v2.1 (SPEC §9-A32): the admitted batch
                # joins the trailing Layer-1 window.
                counts, medians = self._trailing_entry(
                    self._frame(df))
                self._trailing_counts.append(counts)
                self._trailing_medians.append(medians)
                self._trailing_ts.append(int(t_index))
                if self.layer1_trailing_span_batches > 0:
                    # v2.6 (SPEC §9-A37): span governs the
                    # storage too — entries at or before
                    # t - span can never re-enter the
                    # window (time only moves forward).
                    span = self.layer1_trailing_span_batches
                    keep = [i for i, t in enumerate(
                        self._trailing_ts)
                        if t > int(t_index) - span]
                    self._trailing_counts = [
                        self._trailing_counts[i] for i in keep]
                    self._trailing_medians = [
                        self._trailing_medians[i] for i in keep]
                    self._trailing_ts = [
                        self._trailing_ts[i] for i in keep]
                else:
                    w = self.layer1_trailing_batches
                    del self._trailing_counts[:-w]
                    del self._trailing_medians[:-w]
                    del self._trailing_ts[:-w]
            if self._temporal is not None:
                stats = slice_mean_volume(
                    self._frame(df), self._slice_labels, self._monitored_cols,
                    self.min_slice_rows, clip=self._slice_mean_clips)
                # v0.5 (SPEC §9-A14): the appended point's phase is
                # fixed by cadence extrapolation BEFORE the append
                # moves the anchor.
                phase = (self._phase_of(int(t_index))
                         if self.seasonal_period > 0 else 0)
                # v2.3 (SPEC §9-A34): the series stride —
                # a point is appended only when its batch
                # index is at least
                # temporal_series_stride_batches after
                # the last appended point's. A forced
                # admission always appends: the guard
                # re-baselines on it, and a null that
                # skipped it would keep the old level
                # while the guard accepts the new one
                # (the v0.7 lock pattern).
                if forced or self._last_series_t is None \
                        or int(t_index) - self._last_series_t \
                        >= self.temporal_series_stride_batches:
                    self._temporal["series"].append(
                        (int(t_index), stats))
                    self._temporal["phases"].append(int(phase))
                    self._last_series_t = int(t_index)
                # Refit eagerly: the series is small, and the
                # calibration record then always reflects the series
                # as it stands (score() still refits lazily if a
                # future mutation ever sets the dirty flag).
                self._refit_temporal()
            if self.drift_guard and (forced or (
                    self.experimental_guard_reset_on_admission
                    and self._guard_trip_outstanding)):
                # v0.8 (SPEC §9-A17): a forced admission accepts
                # the current level as the new baseline —
                # re-baseline the guard. Without this the sums
                # stay past h forever after a trip on a trending
                # stream and admission never recovers (the v0.7
                # lock, EVAL-V07 §9). v2.5 (SPEC §9-A36, Arm A):
                # with the experimental switch on, a screen
                # admission while a trip is outstanding
                # re-baselines the same way — the screens have
                # just accepted this batch's level, so the
                # residual CUSUM under h is cleared instead of
                # re-tripping on the next small deviation.
                for key in self._cusum:
                    self._cusum[key] = [0.0, 0.0]
                self.drift_guard_state_ = {
                    str(key): [0.0, 0.0] for key in
                    sorted(self._cusum, key=str)}
                entry["drift_guard_rebased"] = True
                self._guard_trip_outstanding = False
                if self.experimental_guard_recentering:
                    # v2.6 (SPEC §9-A37): the re-baseline
                    # also re-centres the guard on the
                    # level it just accepted.
                    self._record_guard_offsets()
            self._consec_rejects = 0
        elif not probation:
            self._consec_rejects += 1
        if self._temporal is not None:
            self._temporal["next_t"] = int(t_index) + 1
        # v2.17 (SPEC §9-A48 addendum): an
        # admitted batch re-baselines every key
        # — close any open episode on the record
        # (with its duration) and clear the
        # out-of-control set.
        if admitted \
                and self.experimental_edetect_episode_hold \
                and self._edetect_ooc:
            if self._edetect_episode_open is not None:
                ep = self._edetect_episode_open
                self.ledger_events_.append({
                    "t": int(t_index),
                    "event": "edetect_episode_closed",
                    "keys": sorted(str(k) for k in ep["keys"]),
                    "duration_days": int(t_index) - int(ep["t"]),
                    "ongoing_days": int(ep["ongoing_days"]),
                    "closed_by": "admission"})
            self._edetect_ooc = set()
            self._edetect_episode_open = None
        # v2.16 (SPEC §9-A47): the window closed
        # with this batch — take the one
        # retrospective decision now, on the
        # state the ordinary path produced.
        if reanchor_pending and len(self._reanchor_summaries) \
                >= self.experimental_startup_buffer_batches:
            self._decide_startup_reanchor()
        return admitted
