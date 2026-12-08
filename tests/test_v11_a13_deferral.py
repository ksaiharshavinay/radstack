"""v1.1 failing-first tests (SPEC §9-A20).

A19's A13 gate is global and unbounded: any statistic's
trip defers every statistic's exclusion, and a heavy-tailed
statistic's own spikes can hold its own deferral open
forever. A20 narrows it on both axes: the deferral applies
only to the statistic whose OWN CUSUM stands past h, and
only for a13_deferral_cap (3) consecutive deferred refits,
after which the exclusion lands regardless.

These tests pin:

  1. isolation: statistic B's series is poisoned while only
     statistic A's CUSUM is tripped — B is excluded (A19's
     global gate protects it; this fails there);
  2. self-trip with cap: the candidate's own deviations,
     run through the guard's real update on a spiked frame,
     trip its CUSUM; refits defer up to the cap, then the
     exclusion lands while the guard still stands tripped;
  3. the escape hatch: with a13_guard_gating=False the
     poisoned statistic is excluded at the first refit even
     with its own CUSUM tripped (pre-A19 behaviour).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000
KEY_A = ("slice_mean", "a", "y")
KEY_B = ("slice_mean", "b", "y")


def _make(t: int, seed: int = 20261208):
    rng = np.random.default_rng(seed + 104729 * t)
    half = N_ROWS // 2
    df = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(10.0, 1.0, half),
            rng.normal(20.0, 1.0, N_ROWS - half)]),
        "x2": rng.normal(100.0, 5.0, N_ROWS)})
    df[BATCH] = str((DAY0 + pd.Timedelta(days=t)).date())
    return df


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5)
    params.update(kw)
    det = LayeredDetector(**params)
    cal = pd.concat([_make(t) for t in range(15)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def _poison(det, key, spike: float = 2.0):
    base = dict(det._temporal["series"][-1][1])
    for j in range(1, 11):
        t = 14 + j
        stats = dict(base)
        if j in (3, 6, 9):
            stats[key] = base[key] + spike
        det._temporal["series"].append((t, stats))
        det._temporal["phases"].append(
            det._phase_of(t) if det.seasonal_period > 0 else 0)


def _excluded(det, key) -> bool:
    return key in det._temporal_fit["excluded"]


# ---------------- 1. isolation: another statistic's trip doesn't protect

def test_deferral_is_per_statistic():
    det = _detector()
    _poison(det, KEY_B)
    det._cusum[KEY_A] = [10.0, 0.0]      # only A stands tripped
    det._refit_temporal()
    assert _excluded(det, KEY_B), (
        "statistic B was protected by statistic A's trip — "
        "the gate is still global")
    assert not _excluded(det, KEY_A), (
        "statistic A's clean series was excluded")


# ---------------- 2. self-trip, deferred to the cap, then lands

def test_self_trip_deferral_is_capped():
    det = _detector()
    _poison(det, KEY_A)
    # The candidate's own deviations cause the trip, through
    # the guard's real update: a frame whose slice-"a" mean
    # sits ~90 batch-noise units out.
    rng = np.random.default_rng(99)
    half = N_ROWS // 2
    spiked = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(12.0, 1.0, half),
            rng.normal(20.0, 1.0, N_ROWS - half)]),
        "x2": rng.normal(100.0, 5.0, N_ROWS)})
    tripped, _ = det._update_drift_guard(spiked)
    assert tripped and det._cusum[KEY_A][0] > det.drift_guard_h, (
        "the spiked frame did not trip the candidate's own "
        "CUSUM through the guard update")
    for i in range(3):
        det._refit_temporal()
        assert not _excluded(det, KEY_A), (
            f"excluded on deferred refit {i + 1} — the cap "
            "should allow 3 deferrals")
    det._refit_temporal()
    assert _excluded(det, KEY_A), (
        "exclusion did not land after the deferral cap — a "
        "self-feeding series can hold the gate open")


# ---------------- 3. escape hatch restores pre-A19 behaviour

def test_gating_disabled_excludes_immediately():
    det = _detector(a13_guard_gating=False)
    _poison(det, KEY_A)
    det._cusum[KEY_A] = [10.0, 0.0]
    det._refit_temporal()
    assert _excluded(det, KEY_A), (
        "with a13_guard_gating=False the poisoned statistic "
        "was not excluded at the first refit")
