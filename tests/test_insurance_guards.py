"""Insurance thin-slice guards (2026-12-14 overnight, opt-in).

Mechanisms (insurance-2026-12-14/DIAGNOSIS.md):
1. Rare-count thin slice: calibration slice with 149 rows and
   1 claim passed row/atom eligibility, centre near zero, ordinary
   clean frames flagged that slice in 44% of frames (freMTPL2 R26).
   Guard F1a (calibration events) / F1b (frame events) must make
   such a slice_mean ineligible when enabled, with a reason.
2. Heavy-tail small slice: bootstrap window slice means dominated
   by duplicated outliers inflate the family max-T null and mask
   real shifts. Guard F2 (window sd/MAD tail ratio, frame mode)
   must exclude such a statistic when enabled.
3. Continuous well-supported slices: guards are a no-op.
4. Default off: calibration record identical to explicit zeros.
5. Temporal mode: F1b/F2 are frame-scoped and must not prune the
   temporal candidate set; F1a may apply (documented opt-in).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

GUARDS = dict(l2_min_cal_events=30, l2_min_frame_rows=50,
              l2_min_frame_events=25, l2_max_tail_ratio=5.0)


def _det(**kw):
    base = dict(partition_col="grp", target_col="y", window_size=1000,
                n_windows=300, seed=0)
    base.update(kw)
    return LayeredDetector(**base)


def _rare_count_frame(rng, n_big=4000, n_small=150, small_events=1):
    y_big = (rng.random(n_big) < 0.05).astype(float)
    y_small = np.zeros(n_small); y_small[:small_events] = 1.0
    return pd.DataFrame({
        "grp": ["big"] * n_big + ["small"] * n_small,
        "y": np.concatenate([y_big, y_small]),
        "x2": rng.normal(100, 5, n_big + n_small)})


def _elig(det, slice_):
    return det.layer2_calibration_["statistics"][
        str(("slice_mean", slice_, "y"))]


def test_rare_count_thin_slice_ineligible_with_guards():
    rng = np.random.default_rng(1)
    ref = _rare_count_frame(rng)
    off = _det().fit(ref)
    assert _elig(off, "small")["eligible"]  # documents the bug regime
    on = _det(**GUARDS).fit(ref)
    e = _elig(on, "small")
    assert not e["eligible"]
    assert "events" in e["reason"]
    assert _elig(on, "big")["eligible"]


def test_heavy_tail_small_slice_ineligible_with_tail_guard():
    # R22 regime: small calibration slice, most claims ~1204, one
    # 203k claim; bootstrap windows duplicate it into a ~31-row
    # frame slice, window sd/MAD tail ratio > 5 (measured 5.69 on
    # freMTPL2sev R22, 8.44 in this construction).
    rng = np.random.default_rng(2)
    n_norm, n_heavy = 13000, 164
    y_heavy = np.concatenate([np.full(100, 1204.0),
                              rng.lognormal(7, 1.0, 63), [203172.0]])
    y_norm = rng.lognormal(7, 1.2, n_norm); y_norm[:26] = 200000.0
    y = np.concatenate([y_norm, y_heavy])
    ref = pd.DataFrame({"grp": ["norm"] * n_norm + ["heavy"] * n_heavy,
                        "y": y, "x2": rng.normal(100, 5, n_norm + n_heavy)})
    on = _det(window_size=2500, n_windows=2000,
              l2_max_tail_ratio=5.0).fit(ref)
    e = _elig(on, "heavy")
    assert not e["eligible"]
    assert "tail ratio" in e["reason"]
    assert _elig(on, "norm")["eligible"]


def test_continuous_well_supported_noop():
    rng = np.random.default_rng(3)
    n = 6000
    ref = pd.DataFrame({"grp": ["a"] * 3000 + ["b"] * 3000,
                        "y": rng.normal(10, 2, n),
                        "x2": rng.normal(100, 5, n)})
    off = _det().fit(ref); on = _det(**GUARDS).fit(ref)
    for s in ["a", "b"]:
        assert _elig(off, s)["eligible"] and _elig(on, s)["eligible"]


def test_default_off_identical_calibration():
    rng = np.random.default_rng(4)
    ref = _rare_count_frame(rng)
    a = _det().fit(ref)
    b = _det(l2_min_cal_events=0, l2_min_frame_rows=0,
             l2_min_frame_events=0, l2_max_tail_ratio=None).fit(ref)
    assert a.layer2_calibration_ == b.layer2_calibration_


def test_temporal_frame_guards_do_not_prune():
    rng = np.random.default_rng(5)
    frames = []
    for day in range(20):
        f = _rare_count_frame(rng, n_big=400, n_small=15, small_events=1)
        f["day"] = day
        frames.append(f)
    ref = pd.concat(frames, ignore_index=True)
    # F1b/F2 only (no F1a): temporal eligibility must match guards-off
    kw = dict(l2_min_frame_rows=50, l2_min_frame_events=25,
              l2_max_tail_ratio=5.0)
    off = _det(window_size=415).fit(ref, batch_col="day")
    on = _det(window_size=415, **kw).fit(ref, batch_col="day")
    assert off.layer2_calibration_["mode"] == "temporal"
    assert on.layer2_calibration_["mode"] == "temporal"
    assert _elig(off, "small")["eligible"]
    for s in ["big", "small"]:
        assert _elig(off, s)["eligible"] == _elig(on, s)["eligible"]


def test_winsorise_opt_out_for_count_target():
    # ClaimNb regime: [0.001,0.999] clip hi = 2 truncates a x5 count
    # spike's mean shift from +41% to +9%. Opt-out must remove clip.
    rng = np.random.default_rng(6)
    n = 20000
    y = np.zeros(n); y[:1000] = 1; y[1000:1050] = 2; rng.shuffle(y)
    ref = pd.DataFrame({"grp": ["a"] * 10000 + ["b"] * 10000, "y": y,
                        "x2": rng.normal(100, 5, n)})
    on = _det(window_size=5000).fit(ref)
    assert on._slice_mean_clip is not None
    off = _det(window_size=5000, slice_mean_winsorise=False).fit(ref)
    assert off._slice_mean_clip is None
    assert off.layer2_calibration_["slice_mean_clip"] is None


def test_frame_guards_apply_when_temporal_does_not_start():
    # Opus review B4: batch_col with < temporal_min_batches batches
    # stays in window mode; frame guards must not switch off silently.
    rng = np.random.default_rng(7)
    frames = []
    for day in range(5):
        f = _rare_count_frame(rng, n_big=800, n_small=30, small_events=1)
        f["day"] = day
        frames.append(f)
    ref = pd.concat(frames, ignore_index=True)
    kw = dict(l2_min_frame_rows=50, l2_min_frame_events=25)
    on = _det(window_size=830, **kw).fit(ref, batch_col="day")
    assert on.layer2_calibration_["mode"] == "window"
    assert not _elig(on, "small")["eligible"]
