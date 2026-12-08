"""v0.6 failing-first tests (SPEC §9-A15).

One of v0.5's two surviving calendar fires (EVAL-V05.md, C8') is
trend-shape error: TLC slice "1"'s share rises steeply over the
calibration days and then saturates, and the unweighted
Theil-Sen centre — a compromise between the rise and the
plateau — extrapolates to 0.861 at Jan 22 against a realised
0.827 (|T| = 3.73, a marginal fire on a clean day). A15 makes
the temporal trend fit recency-weighted: an exponential decay
whose half-life is a fixed fraction of the current refit window,
with the effective sample size priced into the prediction
factor and the residual scale's dof inflation.

These tests pin:

  1. a deterministic-share stream following the realised TLC
     slice-"1" path (the exact day shares of Jan 2024, so the
     series points are the path itself, not a sampling of it):
     with weighting disabled (the A12/A14 fit) the fitted centre
     at the day-21 horizon overshoots the plateau level by
     >= 0.015 and the realised day-21 value sits >= 2.0
     studentised units away — the Jan-22 mechanism, present in
     the fit; with weighting on, the overshoot is at most half
     the control's and the deviation strictly smaller. (The
     stream's residual scale runs wider than the calendar's, so
     the family fire itself is asserted on the calendar
     protocol in EVAL-V06, not here; this test pins the centre
     mechanism A15 changes.)
  2. the control arm is the old fit bit-for-bit: with
     trend_half_life_frac=None, a temporal fit's per-statistic
     slope/intercept equal _theil_sen's on the same series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector
from radstack.detector import _theil_sen

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 20_000
# Realised TLC slice-"1" shares, Jan 1-22 2024 (measured from
# the backtest history): concave rise over days 0-9, plateau
# ~0.84 after, day 21 the low draw 0.8267.
PATH = [0.7738, 0.7716, 0.7820, 0.8052, 0.8068, 0.8138, 0.8225,
        0.8203, 0.8348, 0.8407, 0.8418, 0.8340, 0.8346, 0.8373,
        0.8367, 0.8444, 0.8440, 0.8444, 0.8423, 0.8426, 0.8350,
        0.8267]
PLATEAU = float(np.mean(PATH[10:21]))
KEY = ("slice_volume", "a", None)


def _make(t: int, seed: int = 20261205) -> pd.DataFrame:
    """One batch whose slice-"a" share is PATH[t] exactly
    (deterministic counts), slice means constant."""
    rng = np.random.default_rng(seed + 104729 * t)
    n_a = int(round(PATH[t] * N_ROWS))
    df = pd.DataFrame({
        PARTITION: ["a"] * n_a + ["b"] * (N_ROWS - n_a),
        TARGET: np.concatenate([
            rng.normal(4.0, 2.0, n_a),
            rng.normal(9.0, 2.0, N_ROWS - n_a)]),
        "x2": rng.normal(100.0, 5.0, N_ROWS)})
    df[BATCH] = str((DAY0 + pd.Timedelta(days=t)).date())
    return df


def _detector(**kw):
    # experimental_drift_guard_head_start=False: this test pins the A15 fit's
    # behaviour through the admission path as it stood in
    # v0.6-v0.8; the A18 head start changes which batches are
    # admitted on a trending stream (its disclosed cost, gated
    # by the C8+/C12+ protocols), which is not this test's
    # subject. Assertions below are unchanged.
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5,
                  experimental_drift_guard_head_start=False)
    params.update(kw)
    return LayeredDetector(**params)


def _centre_at_day21(det: LayeredDetector) -> tuple[float, float]:
    """Fit on days 0-9, admit days 10-20, then return (centre,
    |T| of the realised day-21 share) for slice_volume "a" under
    the refit in force at the day-21 horizon."""
    cal = pd.concat([_make(t) for t in range(10)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    for t in range(10, 21):
        frame = _make(t)
        rep = det.score(frame.drop(columns=[BATCH]))
        det.admit(frame.drop(columns=[BATCH]), rep)
    pk = det._temporal_fit["per_key"][KEY]
    centre, factor = det._temporal_centre_factor(pk, 21.0)
    dev = abs(PATH[21] - centre) / (pk["scale"] * factor)
    return centre, dev


# ---------------- 1. saturating stream: overshoot, then fixed

def test_recency_weighting_halves_the_saturation_overshoot():
    det_control = _detector(trend_half_life_frac=None)
    centre_c, dev_c = _centre_at_day21(det_control)
    overshoot_c = centre_c - PLATEAU
    assert overshoot_c >= 0.015, (
        f"control (A12/A14 fit) centre overshoot is only "
        f"{overshoot_c:.4f} — the test stream does not reproduce "
        "the Jan-22 trend-saturation mechanism it is meant to pin")
    assert dev_c >= 2.0, (
        f"control deviation of the realised day-21 share is "
        f"{dev_c:.2f} < 2.0 — mechanism weaker than the "
        "calendar's |T| = 3.73 by too much to pin")

    det = _detector()
    centre_w, dev_w = _centre_at_day21(det)
    overshoot_w = centre_w - PLATEAU
    assert overshoot_w <= 0.5 * overshoot_c, (
        f"recency-weighted centre overshoot {overshoot_w:.4f} is "
        f"more than half the control's {overshoot_c:.4f} — the "
        "weighted fit is not tracking the saturation")
    assert dev_w < dev_c, (
        f"weighted deviation {dev_w:.2f} is not smaller than the "
        f"control's {dev_c:.2f}")


# ------------- 3. B_eff accounting: near-uniform weights -> B

def test_b_eff_approaches_b_as_weights_flatten():
    """With a half-life vastly longer than the window the weights
    are ~uniform, so the recorded effective sample size must sit
    at ~B and the weighted slope/intercept must sit at the
    unweighted fit's (the weighted median's lower-median
    convention keeps this an approximation, hence tolerances —
    B_eff itself is exact arithmetic on the weights). Added
    after the round-1 Opus review noted only the off-path was
    pinned."""
    det = _detector(trend_half_life_frac=1e6)
    cal = pd.concat([_make(t) for t in range(10)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    series = det._temporal["series"]
    for key, pk in det._temporal_fit["per_key"].items():
        b = pk["n_points"]
        assert abs(pk["b_eff"] - b) < 0.01 * b, (
            f"{key}: B_eff {pk['b_eff']:.2f} not ~ B {b} under "
            "near-uniform weights — the effective-sample-size "
            "accounting is wrong")
        pairs = [(t, s[key]) for t, s in series
                 if np.isfinite(s.get(key, np.nan))]
        ts = np.array([p[0] for p in pairs], dtype=float)
        xs = np.array([p[1] for p in pairs], dtype=float)
        slope, intercept = _theil_sen(ts, xs)
        assert abs(pk["slope"] - slope) < 0.05 * max(1.0, abs(slope)), (
            f"{key}: near-uniform weighted slope {pk['slope']} "
            f"far from the unweighted {slope}")


# ---------------- 2. weighting off = the v0.5 fit, bit-for-bit

def test_weighting_disabled_reproduces_theil_sen():
    det = _detector(trend_half_life_frac=None)
    cal = pd.concat([_make(t) for t in range(10)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    series = det._temporal["series"]
    for key, pk in det._temporal_fit["per_key"].items():
        pairs = [(t, s[key]) for t, s in series
                 if np.isfinite(s.get(key, np.nan))]
        ts = np.array([p[0] for p in pairs], dtype=float)
        xs = np.array([p[1] for p in pairs], dtype=float)
        slope, intercept = _theil_sen(ts, xs)
        assert pk["slope"] == slope and pk["intercept"] == intercept, (
            f"{key}: weighting-disabled fit ({pk['slope']}, "
            f"{pk['intercept']}) != _theil_sen ({slope}, "
            f"{intercept}) — the control arm is not the A12 fit")
