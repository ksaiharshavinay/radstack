"""v1.2 failing-first test (SPEC §9-A21).

A20 counts *consecutive* deferred refits and resets the
count whenever a refit evaluates the statistic without the
screen triggering. A statistic flickering around the screen
threshold — heavy-tailed statistics are exactly the
flickering population — resets its count on every clean
flicker and can be deferred indefinitely. A21 counts per
episode: the used count clears only after 3 consecutive
screen-clean refits.

Construction (white-box series surgery): fit flat; hold the
statistic's CUSUM tripped throughout; alternate poisoned
refits (the spiked series — defer) with single clean refits
(the restored clean series — flicker). On A20 the exclusion
never lands; on A21 it lands at the (cap + 1)-th poisoned
refit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000
KEY = ("slice_mean", "a", "y")
CAP = 3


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


def test_deferral_cap_survives_threshold_flicker():
    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=N_ROWS,
                          n_windows=200, seed=3, recalibrate_every=5)
    cal = pd.concat([_make(t) for t in range(15)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    clean_series = list(det._temporal["series"])
    clean_phases = list(det._temporal["phases"])
    base = dict(clean_series[-1][1])

    def poison():
        series = list(clean_series)
        phases = list(clean_phases)
        for j in range(1, 11):
            stats = dict(base)
            if j in (3, 6, 9):
                stats[KEY] = base[KEY] + 2.0
            series.append((14 + j, stats))
            phases.append(det._phase_of(14 + j)
                          if det.seasonal_period > 0 else 0)
        det._temporal["series"] = series
        det._temporal["phases"] = phases

    def clean():
        det._temporal["series"] = list(clean_series)
        det._temporal["phases"] = list(clean_phases)

    det._cusum[KEY] = [10.0, 0.0]     # tripped throughout
    for cycle in range(CAP):
        poison()
        det._refit_temporal()
        assert KEY not in det._temporal_fit["excluded"], (
            f"excluded on poisoned refit {cycle + 1} — the "
            "deferral should still be open")
        clean()
        det._refit_temporal()          # the flicker
        assert KEY not in det._temporal_fit["excluded"]
    poison()
    det._refit_temporal()
    assert KEY in det._temporal_fit["excluded"], (
        "exclusion never landed across flickering cycles — "
        "the deferral count is being reset by the flicker "
        "(A20 semantics)")
    assert det.a13_deferrals_total_ == CAP, (
        f"public deferral total reads {det.a13_deferrals_total_}, "
        f"expected {CAP}")


def test_clean_streak_boundary_two_does_not_clear_three_does():
    """The reset boundary itself (round-7 review, F5): after a
    deferral, 2 consecutive screen-clean refits must NOT clear
    the used count — a further poisoned refit defers against
    the SAME episode (total reaches 2) — while 3 consecutive
    clean refits DO clear it, so the next poisoned refit opens
    a new episode (the poisoned refit after the clear defers
    as used=1 again, and three more poisoned refits are
    needed before the exclusion lands)."""
    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=N_ROWS,
                          n_windows=200, seed=3, recalibrate_every=5)
    cal = pd.concat([_make(t) for t in range(15)], ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    clean_series = list(det._temporal["series"])
    clean_phases = list(det._temporal["phases"])
    base = dict(clean_series[-1][1])

    def poison():
        series = list(clean_series)
        phases = list(clean_phases)
        for j in range(1, 11):
            stats = dict(base)
            if j in (3, 6, 9):
                stats[KEY] = base[KEY] + 2.0
            series.append((14 + j, stats))
            phases.append(det._phase_of(14 + j)
                          if det.seasonal_period > 0 else 0)
        det._temporal["series"] = series
        det._temporal["phases"] = phases

    def clean():
        det._temporal["series"] = list(clean_series)
        det._temporal["phases"] = list(clean_phases)

    det._cusum[KEY] = [10.0, 0.0]
    poison(); det._refit_temporal()
    assert det.a13_deferrals_total_ == 1
    clean(); det._refit_temporal()
    clean(); det._refit_temporal()          # streak 2: no clear
    poison(); det._refit_temporal()
    assert det.a13_deferrals_total_ == 2, (
        "2 clean refits cleared the episode — the reset "
        "boundary is below the committed 3")
    assert KEY not in det._temporal_fit["excluded"]
    clean(); det._refit_temporal()
    clean(); det._refit_temporal()
    clean(); det._refit_temporal()          # streak 3: clears
    for expected in (3, 4, 5):
        poison(); det._refit_temporal()
        assert det.a13_deferrals_total_ == expected
        assert KEY not in det._temporal_fit["excluded"], (
            "excluded before a fresh episode's cap — the "
            "3-clean-refit clear did not happen")
    poison(); det._refit_temporal()
    assert KEY in det._temporal_fit["excluded"], (
        "exclusion did not land at the fresh episode's cap")
