"""v0.4 failing-first tests (SPEC §9-A12).

The calendar failure (BACKTEST-V03-ADDENDUM.md): on a stream whose
slice shares genuinely trend, v0.3's Layer 2 fires on every batch —
its null is built from row-bootstrap windows, which measure
row-sampling variability, while calendar batches vary by population
movement between temporal units. Clean-only admission then starves:
nothing is ever admitted, calibration freezes on the fit window.

These tests pin the v0.4 design:

  1. temporal mode holds its rate on a clean trending stream
     (share of slice "a" trends 0.60 -> ~0.80; per-slice target
     distributions are identical, so ONLY volume trends — the exact
     statistic that fired on the calendar);
  2. screened admission cannot freeze on that stream: batches are
     admitted, no forced admissions are needed, and the trend
     centre tracks the stream's level;
  3. a defect batch does not enter calibration: a gates-visible
     defect (D-C) and a gates-silent one (a whole-slice level shift
     of +0.5 sd — its PSI ~0.1 sits below the gates' 0.25 floor and
     its median z is ~0.5 against a floor of 10, so the Layer-2
     deviation screen must do the rejecting) are both refused by
     admit(), and the null is measurably uncontaminated afterwards;
  4. forced admission bounds staleness: on a stream the screens
     reject wholesale, admission still happens on schedule;
  5. too few batches at fit -> Layer 2 stays in window mode.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"


def _trending_stream(n_cal: int = 12, n_scored: int = 30,
                     n_rows: int = 2_000, seed: int = 20261202):
    """Batches whose slice-"a" share trends linearly (0.60, +0.005
    per batch) while both slices' target distributions are the same
    N(10, 2) — volume is the only trending statistic."""
    rng = np.random.default_rng(seed)

    def make(t: int) -> pd.DataFrame:
        p_a = 0.60 + 0.005 * t
        grp = np.where(rng.random(n_rows) < p_a, "a", "b")
        return pd.DataFrame({PARTITION: grp,
                             TARGET: rng.normal(10.0, 2.0, n_rows),
                             "x2": rng.normal(100.0, 5.0, n_rows)})

    cal = []
    for t in range(n_cal):
        f = make(t)
        f[BATCH] = t
        cal.append(f)
    scored = [make(t) for t in range(n_cal, n_cal + n_scored)]
    return pd.concat(cal, ignore_index=True), scored


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=2_000, n_windows=400,
                  seed=3, recalibrate_every=5)
    params.update(kw)
    return LayeredDetector(**params)


def _stat_fires(report) -> bool:
    return any(f.layer == "statistical" and f.flagged
               for f in report.findings)


# ------------------------------------------ 1. rate on a trend

def test_temporal_mode_holds_rate_on_trending_stream():
    cal, scored = _trending_stream()
    det = _detector()
    det.fit(cal, batch_col=BATCH)
    assert det.layer2_calibration_["mode"] == "temporal"
    stat_fires = combined_fires = 0
    for frame in scored:
        rep = det.score(frame)
        stat_fires += _stat_fires(rep)
        combined_fires += rep.any_flag
        det.admit(frame, rep)
    assert stat_fires <= 3, (
        f"Layer 2 fired on {stat_fires}/30 clean trending batches — "
        "the temporal null is not absorbing the trend")
    assert combined_fires <= 3, (
        f"combined stack fired on {combined_fires}/30 clean trending "
        "batches")


# --------------------------------- 2. admission cannot freeze

def test_admission_cannot_freeze_and_centre_tracks_trend():
    cal, scored = _trending_stream(n_scored=48)
    det = _detector()
    det.fit(cal, batch_col=BATCH)
    admitted = 0
    for frame in scored:
        rep = det.score(frame)
        admitted += bool(det.admit(frame, rep))
    log = det.admission_log_
    assert len(log) == 48
    assert admitted >= 38, (
        f"only {admitted}/48 clean trending batches admitted — "
        "calibration can still starve on a trend")
    assert not any(e["forced"] for e in log), (
        "forced admission fired on a clean stream — the screens are "
        "rejecting ordinary trend batches")
    # The trend centre must track: after 60 batches the predicted
    # centre for slice "a"'s volume at the next time step sits at
    # the stream's current level (share at t=60 is 0.90).
    det.score(scored[-1])  # force the lazy refit + record refresh
    temporal = det.layer2_calibration_["temporal"]
    centre = temporal["statistics"]["('slice_volume', 'a', None)"][
        "centre_next_t"]
    assert abs(centre - 0.90) <= 0.035, (
        f"trend centre at next t is {centre:.3f}, stream level 0.90 — "
        "the centre is not tracking the trend")


# ----------------------------- 3. defect batches stay out

def _stationary_stream(n_cal: int = 10, n_rows: int = 1_000,
                       seed: int = 7):
    rng = np.random.default_rng(seed)

    def make() -> pd.DataFrame:
        grp = np.array(["a"] * (n_rows // 2) + ["b"] * (n_rows // 2))
        y = np.concatenate([rng.normal(10.0, 1.0, n_rows // 2),
                            rng.normal(20.0, 1.0, n_rows - n_rows // 2)])
        return pd.DataFrame({PARTITION: grp, TARGET: y,
                             "x2": rng.normal(100.0, 5.0, n_rows)})

    cal = []
    for t in range(n_cal):
        f = make()
        f[BATCH] = t
        cal.append(f)
    return pd.concat(cal, ignore_index=True), make


def test_defect_batches_do_not_enter_calibration():
    cal, make = _stationary_stream()
    det = _detector(window_size=1_000)
    det.fit(cal, batch_col=BATCH)
    points0 = det.layer2_calibration_["temporal"]["series_points"]

    clean = make()
    rep = det.score(clean)
    assert det.admit(clean, rep) is True
    assert det.layer2_calibration_["temporal"]["series_points"] \
        == points0 + 1

    # D-C: slice "a" target x100 — gates-visible and deviation-huge.
    d_c = make()
    d_c.loc[d_c[PARTITION] == "a", TARGET] *= 100.0
    rep_c = det.score(d_c)
    assert det.admit(d_c, rep_c) is False

    # A floor-silent, deviation-loud batch: the whole slice-"a"
    # target shifted by +0.5 sd (slice mean 10 -> 10.5, ~10
    # studentised units at this batch size). Its PSI (~0.1) sits
    # below the gates' 0.25 floor and its median z (~0.5) far below
    # the floor of 10, so the Layer-2 deviation screen must reject
    # it. (A D-A-style x5 corruption does NOT isolate the screen
    # here: PSI's global bins give slice "a" ~zero reference mass
    # where the corrupted rows land, so gates fire on it — measured
    # PSI 0.71 during test development.)
    # AMENDED for v1.3 (SPEC §9-A22, recorded in EVAL-V13): under
    # A22 the batch's PSI (~0.1) exceeds its budgeted score
    # threshold, so score() flags it — the premise is now stated
    # at the rule floors, which is what the admission screen
    # applies (A22 correction 1).
    d_a = make()
    d_a.loc[d_a[PARTITION] == "a", TARGET] += 0.5
    rep_a = det.score(d_a)
    assert not any(f.layer == "gates" and det._admission_gate_violation(f)
                   for f in rep_a.findings), (
        "test premise broken: a rule floor fired on the D-A batch, "
        "so this no longer isolates the deviation screen")
    assert det.admit(d_a, rep_a) is False

    # Neither defect entered the series, and the null is intact: a
    # clean batch scores clean and the slice-"a" mean centre is
    # still at the population level.
    assert det.layer2_calibration_["temporal"]["series_points"] \
        == points0 + 1
    clean2 = make()
    rep2 = det.score(clean2)
    assert not _stat_fires(rep2)
    centre = det.layer2_calibration_["temporal"]["statistics"][
        "('slice_mean', 'a', 'y')"]["centre_next_t"]
    assert abs(centre - 10.0) <= 0.2, (
        f"slice-'a' mean centre moved to {centre:.3f} — a defect "
        "batch contaminated the calibration")


# -------------------------- 4. forced admission bounds staleness

def test_forced_admission_bounds_calibration_staleness():
    cal, make = _stationary_stream()
    det = _detector(window_size=1_000, admission_max_gap=5)
    det.fit(cal, batch_col=BATCH)
    # Every scored batch is defect-sized (slice "a" x100): the
    # screens reject them all, so only forced admission can move
    # calibration.
    for _ in range(12):
        frame = make()
        frame.loc[frame[PARTITION] == "a", TARGET] *= 100.0
        rep = det.score(frame)
        det.admit(frame, rep)
    log = det.admission_log_
    assert len(log) == 12
    assert not any(e["admitted"] for e in log[:5])
    assert log[5]["admitted"] and log[5]["forced"], (
        "after 5 consecutive rejections the 6th batch must be "
        "force-admitted — calibration froze instead")
    assert sum(e["admitted"] for e in log) >= 2


# ------------- 6. calibration and scoring use the same yardstick

def test_slice_mean_scored_for_small_slices_consistently():
    """SPEC §9-A13: compute_stats (score path) dropped slice_mean
    for slices below the 50-row median floor while the calibration
    path (slice_mean_volume) computed it — score() was blind to a
    statistic admit() could see. A 30-row slice must produce the
    same finite slice_mean on both paths."""
    from radstack.stats import (build_meta, compute_stats,
                                frame_from_df, slice_mean_volume)
    rng = np.random.default_rng(4)
    n_big, n_small = 2_000, 30
    df = pd.DataFrame({
        PARTITION: ["a"] * n_big + ["s"] * n_small,
        TARGET: np.concatenate([rng.normal(10.0, 1.0, n_big),
                                rng.normal(3.0, 0.5, n_small)]),
        "x2": rng.normal(0.0, 1.0, n_big + n_small)})
    frame = frame_from_df(df, PARTITION)
    meta = build_meta(frame, ["a", "s"])
    st = compute_stats(frame, meta, ["a", "s"], TARGET,
                       min_slice_rows=10, median_min_slice_rows=50)
    cheap = slice_mean_volume(frame, ["a", "s"], TARGET,
                              min_slice_rows=10)
    key = ("slice_mean", "s", TARGET)
    assert np.isfinite(st[key]), (
        "compute_stats returned NaN slice_mean for a 30-row slice "
        "that slice_mean_volume measures — the two paths disagree")
    assert st[key] == cheap[key]


# ------------- 7. rare-event batch series is excluded, not fired on

def test_rare_event_series_excluded_from_temporal_family():
    """SPEC §9-A13: a statistic whose batch means are carried by
    rare rows (series ~0 on most batches, jumping when a rare row
    lands) has residual sd >> MAD scale — the trend null's shape
    assumption fails for it. It must be excluded from the temporal
    family with the reason recorded, not studentised by a
    microscopic scale into hundreds-of-sigma deviations."""
    rng = np.random.default_rng(21)
    n = 1_000
    cal = []
    for t in range(10):
        grp = np.array(["a"] * (n // 2) + ["r"] * (n - n // 2))
        y = np.concatenate([rng.normal(10.0, 1.0, n // 2),
                            np.zeros(n - n // 2)])
        if t == 3:  # one calibration batch carries the rare rows
            y[n // 2: n // 2 + 100] = 5.0
        f = pd.DataFrame({PARTITION: grp, TARGET: y,
                          "x2": rng.normal(100.0, 5.0, n)})
        f[BATCH] = t
        cal.append(f)
    det = _detector(window_size=1_000)
    det.fit(pd.concat(cal, ignore_index=True), batch_col=BATCH)
    rec = det.layer2_calibration_["temporal"]["statistics"][
        "('slice_mean', 'r', 'y')"]
    assert rec["eligible"] is False
    assert "rare-event" in rec["reason"]
    # A jump batch (rare rows present again) produces no statistical
    # finding for the excluded statistic, while slice "a" stays
    # monitored.
    jump = pd.DataFrame({
        PARTITION: np.array(["a"] * (n // 2) + ["r"] * (n - n // 2)),
        TARGET: np.concatenate([rng.normal(10.0, 1.0, n // 2),
                                np.concatenate([np.full(100, 5.0),
                                                np.zeros(n // 2 - 100)])]),
        "x2": rng.normal(100.0, 5.0, n)})
    rep = det.score(jump)
    assert not any(f.statistic == "slice_mean" and f.slice == "r"
                   for f in rep.findings)
    assert any(f.layer == "statistical" and f.slice == "a"
               for f in rep.findings)


# -------------------------- 8. too few batches -> window mode

def test_too_few_batches_falls_back_to_window_mode():
    rng = np.random.default_rng(11)
    frames = []
    for t in range(4):  # only 4 distinct batches < the minimum of 8
        n = 1_000
        grp = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
        f = pd.DataFrame({PARTITION: grp,
                          TARGET: rng.normal(10.0, 1.0, n),
                          "x2": rng.normal(0.0, 1.0, n)})
        f[BATCH] = t
        frames.append(f)
    det = _detector(window_size=500)
    det.fit(pd.concat(frames, ignore_index=True), batch_col=BATCH)
    assert det.layer2_calibration_["mode"] == "window"
    rep = det.score(frames[0].drop(columns=[BATCH]))
    assert any(f.layer == "statistical" for f in rep.findings)
