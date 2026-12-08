"""v1.0 failing-first tests (SPEC §9-A19).

A13's shape screen can eject the very statistic under
attack: the drift guard freezes the centre, the attacked
statistic's admitted series turns heavy-tailed, and the
screen reads drift as bad shape (EVAL-V09 §4: three grid
cells, ratios 5.1-5.9). A19 gates the screen on the guard:
while any CUSUM stands past h, a statistic eligible at the
previous fit is not newly excluded; the exclusion is
deferred to the first untripped refit, not cancelled.

The construction is white-box, in this suite's style: a
flat temporal fit, then ten appended series points for
slice_mean "a" carrying three isolated +2.0 spikes (the
TLC pattern: isolated admitted outliers against a quiet
series — a smooth run is followed by the robust line and
never trips the screen). Untripped, the refit excludes the
statistic at ratio ~33.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000
KEY = ("slice_mean", "a", "y")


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


def _poisoned_detector():
    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=N_ROWS,
                          n_windows=200, seed=3, recalibrate_every=5)
    cal = pd.concat([_make(t) for t in range(15)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    base = dict(det._temporal["series"][-1][1])
    for j in range(1, 11):
        t = 14 + j
        stats = dict(base)
        if j in (3, 6, 9):
            stats[KEY] = base[KEY] + 2.0
        det._temporal["series"].append((t, stats))
        det._temporal["phases"].append(
            det._phase_of(t) if det.seasonal_period > 0 else 0)
    return det


def _excluded(det) -> bool:
    return KEY in det._temporal_fit["excluded"]


# ---------------- the screen fires untripped (construction sanity)

def test_shape_screen_excludes_poisoned_series_untripped():
    det = _poisoned_detector()
    det._refit_temporal()
    assert _excluded(det), (
        "construction failed: the spiked series was not "
        "excluded by A13 in the untripped state")


# ---------------- gating: no new exclusion while tripped

def test_shape_screen_gated_while_guard_tripped():
    det = _poisoned_detector()
    det._cusum[KEY] = [10.0, 0.0]     # guard stands tripped
    det._refit_temporal()
    assert not _excluded(det), (
        "statistic was newly excluded while the drift guard "
        "stood tripped — A19 gating is absent")
    assert KEY in det._temporal_fit["per_key"], (
        "gated statistic was not fitted as usual")


# ---------------- the deferred exclusion lands when calm

def test_deferred_exclusion_lands_when_guard_clears():
    det = _poisoned_detector()
    det._cusum[KEY] = [10.0, 0.0]
    det._refit_temporal()
    assert not _excluded(det)
    det._cusum[KEY] = [0.0, 0.0]      # trip clears
    det._refit_temporal()
    assert _excluded(det), (
        "the deferred exclusion did not land at the first "
        "untripped refit — gating became a permanent exemption")


# ---------------- gating never protects the already-excluded

def test_gating_does_not_protect_already_excluded():
    det = _poisoned_detector()
    det._refit_temporal()
    assert _excluded(det)
    det._cusum[KEY] = [10.0, 0.0]     # now trip the guard
    det._refit_temporal()
    assert _excluded(det), (
        "a statistic excluded before the trip was resurrected "
        "by the gated refit — gating must protect only the "
        "previously eligible")
