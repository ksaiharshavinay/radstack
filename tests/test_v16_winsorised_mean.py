"""v1.6 (SPEC §9-A26): slice_mean on reference-winsorised
values.

Failing-first geometry, committed in A26 / C-V16-1 (the
Belgium construction from the Retail diagnosis): a small
slice (1.5% of rows) of a heavy-tailed target. The
calibration buffer is drawn from the base distribution
only; scored frames come from the same base plus a rare
extreme component (0.4% of rows, large negative values —
a big return) that the buffer never contained. On v1.5
the raw slice mean is a lottery on those rows and clean
frames fire slice_mean far above budget; winsorising the
target at the buffer's own [0.001, 0.999] quantiles
bounds any single row's contribution and the rate must
return to budget. A genuine shift of the small slice's
typical values must still fire on both versions.

Buffer 30,000 rows / frames of 5,000 keep the fit near a
minute; the small slice has ~450 buffer rows and ~75
rows per frame, mirroring the Retail geometry.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

SEED = 20261203


def _base(rng, n):
    return rng.lognormal(0.0, 0.6, n)


def _frame(rng, n, extremes=True, shift_b=1.0):
    slices = np.where(rng.random(n) < 0.015, "b", "a")
    y = _base(rng, n)
    if shift_b != 1.0:
        y = np.where(slices == "b", y * shift_b, y)
    if extremes:
        hit = rng.random(n) < 0.004
        y = np.where(hit, -rng.uniform(25.0, 50.0, n), y)
    return pd.DataFrame({"grp": slices, "y": y,
                         "x": rng.normal(0.0, 1.0, n)})


def _detector(cal):
    return LayeredDetector(partition_col="grp", target_col="y",
                           alpha=0.01, window_size=5000,
                           n_windows=2000, seed=SEED,
                           recalibrate_every=25,
                           n_budget_windows=200).fit(cal)


def test_unseen_extremes_do_not_fire_slice_mean():
    rng = np.random.default_rng(SEED)
    cal = _frame(rng, 30_000, extremes=False)
    det = _detector(cal)
    fires = 0
    frames = 40
    for _ in range(frames):
        rep = det.score(_frame(rng, 5_000, extremes=True))
        if any(f.flagged and f.statistic == "slice_mean"
               for f in rep.findings):
            fires += 1
    assert fires / frames <= 0.05, (
        f"clean slice_mean family rate {fires}/{frames} with "
        "unseen extremes exceeds the family budget share")


def test_clip_leaves_other_statistics_unchanged():
    # Round-2 Opus review F1/F3: the clip must touch
    # slice_mean ONLY. compute_stats is pure, so score one
    # frame with and without bounds — constructed so a
    # slice sits entirely above the upper bound (the
    # corner where an in-place clip leaked into the
    # target column's slice_median) — and require every
    # non-slice_mean key to be identical.
    from radstack.stats import FrameData, build_meta, compute_stats
    rng = np.random.default_rng(SEED + 3)
    n = 400
    slices = np.array(["a"] * 200 + ["b"] * 200)
    y = np.concatenate([rng.lognormal(0.0, 0.6, 200),
                        np.full(200, 500.0)])
    frame = FrameData(slices=slices,
                      numeric={"y": y, "x": rng.normal(0, 1, n)},
                      categorical={})
    meta = build_meta(frame, ["a", "b"])
    raw = compute_stats(frame, meta, ["a", "b"], "y", 10)
    clipped = compute_stats(frame, meta, ["a", "b"], "y", 10,
                            slice_mean_clip=(0.1, 10.0))
    for k, v in raw.items():
        if k[0] == "slice_mean":
            continue
        w = clipped[k]
        assert (np.isnan(v) and np.isnan(w)) or v == w, (
            f"clip changed {k}: {v} -> {w}")
    # slice b's median is its raw median, not the bound.
    assert clipped[("slice_median", "b", "y")] == 500.0
    # and slice_mean did move (the clip is not inert here).
    assert clipped[("slice_mean", "b", "y")] == 10.0
    assert raw[("slice_mean", "b", "y")] == 500.0


def test_small_buffer_gets_no_clip():
    # A26 design correction: below 1,000 reference rows
    # the [0.001, 0.999] quantiles are the sample range,
    # not a tail estimate — no bounds are computed and
    # slice_mean stays the raw mean (the Heart case).
    rng = np.random.default_rng(SEED + 2)
    cal = _frame(rng, 600, extremes=False)
    det = LayeredDetector(partition_col="grp", target_col="y",
                          alpha=0.01, window_size=300,
                          n_windows=200, seed=SEED,
                          recalibrate_every=25,
                          n_budget_windows=50).fit(cal)
    assert det._slice_mean_clip is None
    assert det.layer2_calibration_["slice_mean_clip"] is None


def test_typical_value_shift_still_fires():
    rng = np.random.default_rng(SEED + 1)
    cal = _frame(rng, 30_000, extremes=False)
    det = _detector(cal)
    rep = det.score(_frame(rng, 5_000, extremes=True, shift_b=2.2))
    assert any(f.flagged and f.statistic == "slice_mean"
               and f.slice == "b" for f in rep.findings), \
        "shifted small slice did not fire slice_mean"
