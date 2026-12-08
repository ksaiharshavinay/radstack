"""v1.5 (SPEC §9-A25) — the F3 slice band and the
calibration record, added during the round-1 FIX-FIRST
pass on the Opus review's F3 finding and the EGM drift
report's record-test ask.

Geometry: two slices at ~54/46, n_cal = 761. A scored
frame of 456 rows holds ~210-250 rows of each slice —
above the PSI support floor (200), so per-slice PSI keys
are scored and ladder-priced. But each slice's
calibration rows (~350-410) split into halves of
~175-205, at or below the floor — so the split-half
delta form that A25 first shipped gave these keys no
allowance at all, exactly where the reference error is
largest (verified directly on that implementation: the
calibration record held deltas for all 24 global keys
and for no per-slice key). The multiplicative form
(threshold x (1 + s_j/n_j)) has no such hole; this test
guards the band's clean rate and the calibration
record's applied flag in both modes.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector
from test_v15_reference_allowance import _population, _draw

SEED = 20261202


def _band_detector():
    rng = np.random.default_rng(SEED + 7)
    probs = _population(rng)
    cal = _draw(rng, probs, 761, slice_b_share=0.46)
    det = LayeredDetector(partition_col="grp", target_col="c0",
                          alpha=0.01, window_size=456, n_windows=2000,
                          seed=SEED, recalibrate_every=25,
                          n_budget_windows=500).fit(cal)
    return det, rng, probs


def test_psi_clean_rate_in_the_slice_band():
    det, rng, probs = _band_detector()
    fires = 0
    frames = 60
    for _ in range(frames):
        rep = det.score(_draw(rng, probs, 456, slice_b_share=0.46))
        if any(f.flagged and f.statistic == "psi" for f in rep.findings):
            fires += 1
    assert fires / frames <= 0.05, (
        f"clean PSI family rate {fires}/{frames} in the F3 slice "
        "band exceeds the family budget share")


def test_reference_allowance_record_applied_in_pooled_fit():
    det, _rng, _probs = _band_detector()
    record = det.layer1_calibration_["psi"]["reference_allowance"]
    assert record["applied"] is True
    assert "1 + s_j/n_j" in record["form"]


def test_reference_allowance_not_applied_with_batch_price():
    # A temporal fit with >= 4 reference batches: A23's
    # between-batch price runs and the allowance must not
    # stack (A25 item 3, as corrected under F4).
    rng = np.random.default_rng(11)
    parts = []
    for b in range(6):
        n_a = n_b = 60
        df = pd.DataFrame({
            "grp": ["a"] * n_a + ["b"] * n_b,
            "y": np.concatenate([rng.normal(100.0, 10.0, n_a),
                                 rng.normal(50.0, 8.0, n_b)]),
            "x": rng.normal(0.0, 1.0, n_a + n_b),
            "day": f"2024-01-{b + 1:02d}",
        })
        parts.append(df)
    det = LayeredDetector(partition_col="grp", target_col="y",
                          window_size=120, n_windows=200,
                          n_budget_windows=200, seed=5,
                          temporal_sim_draws=1000)
    det.fit(pd.concat(parts, ignore_index=True), batch_col="day")
    record = det.layer1_calibration_["psi"]["reference_allowance"]
    assert record["applied"] is False
