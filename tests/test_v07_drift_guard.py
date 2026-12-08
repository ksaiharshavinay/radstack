"""v0.7 failing-first tests (SPEC §9-A16).

v0.6's recency-weighted centre fixed the calendar bound and
broke the ramp gate (EVAL-V06, C11'': absorbed 0.3275 > 0.28):
the admission screens are per-batch, so a slow defect whose
per-batch deviation sits at 1-4 passes every screen, is
admitted, and — under recency weighting — dominates the
centre's recent end. A16 adds a cumulative guard at admission:
per-statistic two-sided CUSUMs over the signed Layer-2
deviations of scored batches (k = 0.5, h = 5.0, the standard
SPC constants), blocking admission while the drift evidence
stands. The guard flags nothing; it only keeps drifted batches
out of calibration.

These tests pin:

  1. a temporal stream whose slice-"a" mean drifts +0.025 per
     batch (~ +1.1 batch-noise units) after a flat calibration:
     with the guard off, screened batches keep being admitted
     while their deviations stay under the 6.0 screen and the
     fitted centre follows the drift; with the guard on, the
     CUSUM trips, guard-tripped rejections appear in the
     admission log, admissions stop early, and the centre's
     follow is at most half the guard-off follow;
  2. a stationary clean stream (60 scored batches): the guard
     blocks at most 2 admissions — its false trips must cost
     calibration freshness rarely, or it is a freeze machine
     with extra steps;
  3. with drift_guard=False the drift stream's admissions are
     the v0.6 ones (the guard is the only new blocker).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000
DRIFT_PER_BATCH = 0.025
KEY = ("slice_mean", "a", "y")


def _make(t: int, drift_start: int | None, seed: int = 20261206):
    rng = np.random.default_rng(seed + 104729 * t)
    mean_a = 10.0
    if drift_start is not None and t >= drift_start:
        mean_a += DRIFT_PER_BATCH * (t - drift_start + 1)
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
        frame = _make(t, drift_start)
        rep = det.score(frame.drop(columns=[BATCH]))
        det.admit(frame.drop(columns=[BATCH]), rep)
    return det


def _centre_follow(det, base: float = 10.0) -> float:
    """The fitted centre for slice-"a"'s mean at the next time
    index, minus the pre-drift level — how much of the drift
    the centre has followed."""
    pk = det._temporal_fit["per_key"][KEY]
    centre, _ = det._temporal_centre_factor(
        pk, float(det._temporal["next_t"]))
    return centre - base


# ---------------- 1. slow drift: the guard blocks what screens pass

def test_drift_guard_blocks_slow_drift_admissions():
    n_cal, n_scored = 15, 20

    off = _run(_detector(drift_guard=False), n_cal, n_scored,
               drift_start=n_cal)
    admitted_off = sum(1 for e in off.admission_log_ if e["admitted"])
    follow_off = _centre_follow(off)
    assert admitted_off >= 8, (
        f"guard-off admitted only {admitted_off}/20 drift batches "
        "— the stream does not reproduce the v0.6 admission "
        "pathway (screens passing sub-threshold drift)")
    assert follow_off >= 0.25, (
        f"guard-off centre followed only {follow_off:.3f} of the "
        f"{DRIFT_PER_BATCH * n_scored:.2f} drift — the absorption "
        "mechanism is not reproduced")

    on = _run(_detector(), n_cal, n_scored, drift_start=n_cal)
    admitted_on = sum(1 for e in on.admission_log_ if e["admitted"])
    tripped = sum(1 for e in on.admission_log_
                  if e.get("drift_guard_tripped"))
    follow_on = _centre_follow(on)
    assert tripped >= 5, (
        f"guard tripped on only {tripped} drift batches — the "
        "CUSUM is not accumulating the persistent same-sign "
        "deviations")
    assert admitted_on <= admitted_off - 4, (
        f"guard-on admitted {admitted_on} vs guard-off "
        f"{admitted_off} — the block is not early enough to matter")
    assert follow_on <= 0.5 * follow_off, (
        f"guard-on centre follow {follow_on:.3f} is more than "
        f"half the guard-off {follow_off:.3f} — blocked admissions "
        "are not protecting the centre")


# ---------------- 2. clean stream: false trips are rare

def test_drift_guard_rarely_blocks_clean_admissions():
    det = _run(_detector(), 15, 60, drift_start=None)
    blocked = [e for e in det.admission_log_
               if e.get("drift_guard_tripped") and not e["forced"]]
    assert len(blocked) <= 2, (
        f"guard blocked {len(blocked)} of 60 clean admissions — "
        "at k=0.5, h=5.0 its in-control behaviour is far worse "
        "than the SPC constants promise")


# ---------------- 3. guard off = v0.6 admission behaviour

def test_drift_guard_disabled_matches_v06_admissions():
    on = _run(_detector(drift_guard=True), 15, 20, drift_start=15)
    off = _run(_detector(drift_guard=False), 15, 20, drift_start=15)
    assert not any("drift_guard_tripped" in e or "cusum_max" in e
                   for e in off.admission_log_), (
        "guard-off admission log carries guard fields — the off "
        "path is not the v0.6 path")
    assert sum(1 for e in off.admission_log_ if e["admitted"]) \
        > sum(1 for e in on.admission_log_ if e["admitted"]), (
            "guard-off admitted no more than guard-on on a drift "
            "stream — the guard is not the only new blocker")
