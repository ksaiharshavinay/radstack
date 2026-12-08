"""v0.5 failing-first tests (SPEC §9-A14).

The v0.4 calendar miss (EVAL-V04.md, criterion C8): A12's temporal
null models a linear trend but no periodic structure, so on a
stream whose slice statistics carry a weekly seasonal component
the weekend/Monday batches sit systematically off the fitted line
and fire marginally, all month. The calibration window makes it
worse: 10 daily batches observe each weekday only 1–2 times, so
seasonal offsets are noisy estimates and the null must price them
(posterior-variance widening), not treat them as known — and when
the window holds fewer than two full cycles the detector must say
so, in its calibration record and in every score report.

These tests pin the v0.5 design:

  1. a weekly-seasonal stream (slice-"a" mean drops 0.20 on
     Sat/Sun — ≈ 9x the batch-mean noise — over a mild trend;
     21 calibration days = 3 full cycles): with
     seasonal_period=0 (the A12 null, the control arm) Layer 2
     fires on weekend scored days; with seasonality on it holds
     its rate and no weekend day is flagged;
  2. a short calibration of the same stream (10 days, < 2 cycles):
     the seasonality record reads "underdetermined", score()
     carries the warning, and the prediction factor at the next
     batch is wider than the same stream fit on 21 days — the
     under-determined seasonal component is priced, not hidden;
  3. phase bookkeeping: date labels give phase_mode "date" and an
     "estimated" status at 3 cycles; seasonal_period=0 records
     "disabled" and warns about nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")  # a Monday
WEEKEND_OFFSET = 0.20              # slice-"a" mean drop on Sat/Sun
N_ROWS = 4_000                     # per batch; 2_000 per slice


def _seasonal_stream(n_cal: int, n_scored: int, seed: int = 20261203,
                     date_labels: bool = True):
    """Daily batches from Monday 2024-01-01. Slice counts are fixed
    at half/half, so slice_volume is constant (its calibration
    distribution is degenerate and the statistic is ineligible —
    the family is the two slice means). Slice "a"'s target mean is
    10 + 0.001*t on weekdays and drops by WEEKEND_OFFSET on
    Sat/Sun; slice "b" is flat at 20. Within-slice sd 1.0, so the
    batch-mean noise is 1/sqrt(2000) ~= 0.022 and the weekend
    offset is ~9x it."""

    def make(t: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed + 977 * t)
        weekend = (t % 7) in (5, 6)
        mean_a = 10.0 + 0.001 * t - (WEEKEND_OFFSET if weekend else 0.0)
        half = N_ROWS // 2
        df = pd.DataFrame({
            PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
            TARGET: np.concatenate([
                rng.normal(mean_a, 1.0, half),
                rng.normal(20.0, 1.0, N_ROWS - half)]),
            "x2": rng.normal(100.0, 5.0, N_ROWS)})
        df[BATCH] = (str((DAY0 + pd.Timedelta(days=t)).date())
                     if date_labels else str(t))
        return df

    cal = pd.concat([make(t) for t in range(n_cal)], ignore_index=True)
    scored = [(t, make(t)) for t in range(n_cal, n_cal + n_scored)]
    return cal, scored


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5)
    params.update(kw)
    return LayeredDetector(**params)


def _stat_fires(report) -> bool:
    return any(f.layer == "statistical" and f.flagged
               for f in report.findings)


# ----------------------- 1. seasonal stream: control vs treatment

def test_seasonal_stream_control_fires_treatment_holds():
    cal, scored = _seasonal_stream(n_cal=21, n_scored=21)
    weekend_ts = {t for t, _ in scored if (t % 7) in (5, 6)}
    assert len(weekend_ts) == 6

    # Control arm: seasonal_period=0 is the A12 temporal null.
    det0 = _detector(seasonal_period=0)
    det0.fit(cal, batch_col=BATCH)
    assert det0.layer2_calibration_["mode"] == "temporal"
    control_weekend_fires = 0
    for t, frame in scored:
        rep = det0.score(frame.drop(columns=[BATCH]))
        if t in weekend_ts and _stat_fires(rep):
            control_weekend_fires += 1
        det0.admit(frame.drop(columns=[BATCH]), rep)
    assert control_weekend_fires >= 3, (
        f"A12 null fired on only {control_weekend_fires}/6 weekend "
        "days of a weekly-seasonal stream — the test does not "
        "reproduce the v0.4 calendar failure it is meant to pin")

    # Treatment: seasonality-aware centres.
    det = _detector()
    det.fit(cal, batch_col=BATCH)
    stat_fires = weekend_fires = combined_fires = 0
    for t, frame in scored:
        rep = det.score(frame.drop(columns=[BATCH]))
        stat_fires += _stat_fires(rep)
        combined_fires += rep.any_flag
        if t in weekend_ts and _stat_fires(rep):
            weekend_fires += 1
        det.admit(frame.drop(columns=[BATCH]), rep)
    assert weekend_fires == 0, (
        f"seasonal null still fired on {weekend_fires}/6 weekend "
        "days — the offsets are not absorbing the weekly pattern")
    assert stat_fires <= 1, (
        f"Layer 2 fired on {stat_fires}/21 clean seasonal batches")
    assert combined_fires <= 3, (
        f"combined stack fired on {combined_fires}/21 clean "
        "seasonal batches")


# ------------- 2. short calibration: priced and warned, not hidden

def test_short_calibration_is_underdetermined_priced_and_warned():
    cal_short, scored = _seasonal_stream(n_cal=10, n_scored=1)
    cal_long, _ = _seasonal_stream(n_cal=21, n_scored=0)

    det_short = _detector()
    det_short.fit(cal_short, batch_col=BATCH)
    seas = det_short.layer2_calibration_["temporal"]["seasonality"]
    assert seas["status"] == "underdetermined", (
        f"10 calibration days (< 2 weekly cycles) recorded as "
        f"{seas['status']!r} — the short-calibration state must be "
        "surfaced, not silently modelled")
    assert seas["cycles_in_window"] < 2.0

    det_long = _detector()
    det_long.fit(cal_long, batch_col=BATCH)
    assert det_long.layer2_calibration_["temporal"]["seasonality"][
        "status"] == "estimated"

    key = "('slice_mean', 'a', 'y')"
    stats_short = det_short.layer2_calibration_["temporal"][
        "statistics"][key]
    stats_long = det_long.layer2_calibration_["temporal"][
        "statistics"][key]
    assert stats_short["seasonal_postvar_next_t"] \
        > stats_long["seasonal_postvar_next_t"], (
            "the next batch's phase is thinner-observed in the "
            "short fit, so its offset posterior variance must be "
            "larger — the under-determination is not being priced")
    assert stats_short["pred_factor_next_t"] \
        > stats_long["pred_factor_next_t"], (
            "the short fit's prediction factor at the next batch "
            "must be wider than the long fit's")

    _, frame = scored[0]
    rep = det_short.score(frame.drop(columns=[BATCH]))
    assert any("seasonal" in w and "under-determined" in w
               for w in rep.warnings), (
        f"no seasonal under-determination warning in score(): "
        f"{rep.warnings}")


# -------------------------- 3. phase bookkeeping and the off switch

def test_phase_modes_and_disabled_seasonality():
    cal, _ = _seasonal_stream(n_cal=21, n_scored=0)
    det = _detector()
    det.fit(cal, batch_col=BATCH)
    seas = det.layer2_calibration_["temporal"]["seasonality"]
    assert seas["phase_mode"] == "date"
    assert seas["status"] == "estimated"
    assert seas["cycles_in_window"] >= 2.0

    cal_pos, _ = _seasonal_stream(n_cal=10, n_scored=0,
                                  date_labels=False)
    det_pos = _detector()
    det_pos.fit(cal_pos, batch_col=BATCH)
    assert det_pos.layer2_calibration_["temporal"]["seasonality"][
        "phase_mode"] == "position"

    det_off = _detector(seasonal_period=0)
    det_off.fit(cal, batch_col=BATCH)
    assert det_off.layer2_calibration_["temporal"]["seasonality"][
        "status"] == "disabled"
    rep = det_off.score(cal.drop(columns=[BATCH]).head(N_ROWS))
    assert not any("seasonal" in w for w in rep.warnings)
