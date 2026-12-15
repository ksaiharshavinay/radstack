"""v0.9 failing-first tests (SPEC §9-A18).

The length x placement grid (EVAL-V08 §9) isolated C13's
failure to cold start: ramps beginning at the first scored
batch absorb 0.41-0.79 at every length, while a warm guard
holds every ramp in the grid. In its first scored batches
the CUSUM starts at zero and needs the full h of evidence;
5-6 early ramp batches are screened in meanwhile. A18 gives
the guard the standard SPC fast-initial-response head start
at fit (temporal mode only): every statistic's pair starts
at [+h/2, -h/2], so start-up evidence trips it after ~h/2 of
accumulation, and the head start decays away in ~5
in-control batches. Re-baselines still reset to zero (A17).

These tests pin:

  1. the mechanism: after a temporal fit, every family
     statistic's CUSUM pair stands at the head start
     [+h/2, -h/2] (the cold-start criterion itself is
     carried by the C13+ protocol grid — see the note at
     test 1 for why the toy streams cannot discriminate
     the head start's admission effect);
  2. the head start decays on clean data: a stationary
     stream sees no guard-tripped rejection in 30 batches;
  3. experimental_drift_guard_head_start=False reproduces v0.8's
     cold-start admissions (the head start is the only new
     behaviour).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000
DRIFT = 0.0112          # ~ +0.5 batch-noise units per batch
KEY = ("slice_mean", "a", "y")


def _make(t: int, drift_start: int | None, seed: int = 20261206):
    rng = np.random.default_rng(seed + 104729 * t)
    mean_a = 10.0
    if drift_start is not None and t >= drift_start:
        mean_a += DRIFT * (t - drift_start + 1)
    half = N_ROWS // 2
    df = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(mean_a, 1.0, half),
            rng.normal(20.0, 1.0, N_ROWS - half)]),
        "x2": rng.normal(100.0, 5.0, N_ROWS)})
    df[BATCH] = str((DAY0 + pd.Timedelta(days=t)).date())
    return df


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5)
    params.update(kw)
    return LayeredDetector(**params)


def _run(det, n_cal: int, n_scored: int, drift_start: int | None):
    cal = pd.concat([_make(t, None) for t in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    for t in range(n_cal, n_cal + n_scored):
        frame = _make(t, drift_start).drop(columns=[BATCH])
        rep = det.score(frame)
        det.admit(frame, rep)
    return det


def _follow(det) -> float:
    pk = det._temporal_fit["per_key"][KEY]
    centre, _ = det._temporal_centre_factor(
        pk, float(det._temporal["next_t"]))
    return centre - 10.0


# ---------------- 1. the head start is in place at fit
#
# Note (recorded in SPEC A18's addendum): the toy streams in
# this file cannot discriminate the head start's effect on
# admissions — where the per-batch deviation is large the
# guard trips immediately either way, and where it sits at
# ~k the CUSUM is at its reference-value floor either way
# (the centre chases a slow ramp and z - k ~= 0). The TLC
# cold-start regime lives in the interaction of trend
# extrapolation, seasonal widening and volume statistics, so
# the cold-start criterion is carried by the C13+ protocol
# grid (measured on v0.8 before the fix), and this test pins
# the mechanism itself: the head-start values at fit.

def test_head_start_present_at_fit():
    det = _detector(experimental_drift_guard_head_start=True)
    cal = pd.concat([_make(t, None) for t in range(15)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    state = det.drift_guard_state_
    assert state, "guard state empty after a temporal fit"
    assert all(v == [2.5, -2.5] for v in state.values()), (
        f"CUSUM pairs at fit are not the h/2 head start: {state}")


# ---------------- 2. the head start decays on clean data

def test_head_start_decays_without_tripping_clean_stream():
    det = _run(_detector(experimental_drift_guard_head_start=True), 15, 30,
               drift_start=None)
    tripped = [e for e in det.admission_log_
               if e.get("drift_guard_tripped")]
    assert not tripped, (
        f"guard tripped on a stationary clean stream "
        f"({len(tripped)} rejections) — the h/2 head start is "
        "not decaying as SPC start-up behaviour requires")


# ---------------- 3b. C13+ on the default path (strict xfail)
#
# The committed cold-start criterion (SPEC A18): a 10-day
# +5%/day ramp starting at the first scored batch must absorb
# <= 0.28. On the shipped default it absorbs 0.7934 (EVAL-V09
# §1). The round-4 review required this failure to live in
# the suite as a strict xfail, not only in the EVAL: an
# unexpected pass fails the suite and forces re-examination.
# The cell replicates eval/diag_ramps_grid.py's construction
# on the January history (build_history's filters verbatim).

import pytest

from radstack.backtest import BacktestConfig, replay, split_batches

_TLC_RAW = ("/home/hatch/workspace/eb1a/part-ad-pilot/data/raw/"
            "yellow_tripdata_2024-01.parquet")
_KEY_COLS = ["tpep_pickup_datetime", "tpep_dropoff_datetime",
             "PULocationID", "DOLocationID", "passenger_count",
             "fare_amount"]
_FEATS = ["tip_amount", "trip_distance", "fare_amount", "extra",
          "mta_tax", "tolls_amount", "improvement_surcharge",
          "congestion_surcharge", "total_amount", "passenger_count"]


@pytest.mark.xfail(
    reason="C13+ cold-start gate unmet on the shipped default: "
           "10-day day-11 ramp absorbs 0.7934 vs the <= 0.28 "
           "bound (EVAL-V09 §1). With the experimental head "
           "start it absorbs 0.4885 — still unmet. v1.9 "
           "(EVAL-V19): start-up admission probation passes "
           "this cell in both forms (ungated -0.0743, "
           "flag-gated 0.1608) but ships opt-in — both forms "
           "break the committed January clean bound. Strict: "
           "an unexpected pass fails the suite. Re-check "
           "trigger: any change to admission, the guard, or "
           "the trend fit.",
    strict=True)
def test_cold_start_absorption_gate():
    df = pd.read_parquet(_TLC_RAW)
    df = df[(df["fare_amount"] > 0) & (df["tip_amount"] >= 0)
            & (df["trip_distance"] >= 0)
            & (df["passenger_count"] >= 1)]
    df = df[(df["tpep_pickup_datetime"] >= "2024-01-01")
            & (df["tpep_pickup_datetime"] < "2024-02-01")]
    df = df.sort_values("tpep_pickup_datetime").reset_index(drop=True)
    keep = list(dict.fromkeys(_FEATS + ["payment_type"] + _KEY_COLS))
    hist = df[keep].copy()
    hist["payment_type"] = hist["payment_type"].astype(str)
    hist["pickup_date"] = df["tpep_pickup_datetime"].dt.date.astype(str)
    labels = sorted(hist["pickup_date"].unique())

    ramped = hist[hist["pickup_date"].isin(set(labels[:21]))].copy()
    for k in range(1, 11):
        lab = labels[10 + k - 1]
        mask = (ramped["pickup_date"] == lab) \
            & (ramped["payment_type"] == "1")
        ramped.loc[mask, "tip_amount"] *= 1.05 ** k
    config = BacktestConfig(
        partition_col="payment_type", target_col="tip_amount",
        secondary_col="trip_distance", batch_col="pickup_date",
        calibration_batches=10, duplicate_keys=tuple(_KEY_COLS),
        keys_monitored=False, temporal=True, admission="screened",
        seed=0)
    det = LayeredDetector(partition_col="payment_type",
                          target_col="tip_amount", alpha=0.01,
                          window_size=10_000, seed=0, clean_budget=0.02,
                          duplicate_keys=tuple(_KEY_COLS),
                          keys_monitored=False)
    replay(split_batches(ramped, batch_col="pickup_date",
                         batch_size=None),
           config, detector=det)
    rec = det.layer2_calibration_["temporal"]["statistics"][
        "('slice_mean', '1', 'tip_amount')"]
    centre = rec["intercept"] + rec["slope"] * 20
    d = hist[hist["pickup_date"] == labels[20]]
    base = float(d.loc[d["payment_type"] == "1",
                       "tip_amount"].mean())
    absorbed = (centre - base) / (base * (1.05 ** 10 - 1.0))
    assert absorbed <= 0.28, (
        f"cold-start absorbed fraction {absorbed:.4f} > 0.28")


# ---------------- 3. head start off = v0.8 cold-start behaviour

def test_head_start_disabled_matches_v08():
    det = _run(_detector(experimental_drift_guard_head_start=False), 15, 20,
               drift_start=15)
    first10 = sum(1 for e in det.admission_log_[:10] if e["admitted"])
    assert first10 == 9, (
        f"head-start-off admitted {first10} of the first 10 "
        "cold-start drift batches (v0.8: 9) — disabling the "
        "head start does not reproduce v0.8")
    fresh = _detector(experimental_drift_guard_head_start=False)
    cal = pd.concat([_make(t, None) for t in range(15)],
                    ignore_index=True)
    fresh.fit(cal, batch_col=BATCH)
    assert all(v == [0.0, 0.0]
               for v in fresh.drift_guard_state_.values()), (
        "head-start-off fit() initialised non-zero CUSUM sums")
