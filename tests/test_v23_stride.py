"""v2.3 (SPEC §9-A34): the temporal series stride.

Committed in A34 / C-V23-1. On v2.2 code there is no
temporal_series_stride_batches parameter. Pinned
here: a series point is appended iff the batch-index
gap to the last appended point reaches the stride,
or the admission is forced; stride 1 appends every
admission (pre-A34 behaviour); a fresh fit re-arms
the stride from the last calibration point; the
shipped default is 1.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(t: int, seed: int = 20261209):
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
    return LayeredDetector(**params)


def _fit(det, n_cal=15):
    cal = pd.concat([_make(t) for t in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def _admit(det, t):
    frame = _make(t).drop(columns=[BATCH])
    return det.admit(frame, det.score(frame))


def test_stride_appends_only_on_gap():
    det = _fit(_detector(temporal_series_stride_batches=3))
    base = len(det._temporal["series"])
    assert base == 15
    for t in range(15, 24):
        _admit(det, t)
    ts = [t for t, _ in det._temporal["series"]]
    assert ts[:15] == list(range(15))
    appended = ts[15:]
    assert appended and appended[0] == 17, (
        f"the first stride-3 append after t=14 must be "
        f"at t=17: {appended}")
    gaps = [b - a for a, b in zip([14] + appended, appended)]
    assert all(g >= 3 for g in gaps), (
        f"an appended point violates the stride: {appended}")
    # every appended point was admitted, and the
    # converse: replaying the rule over the log, an
    # admitted batch whose gap reaches the stride
    # (or that was forced) is always in the series
    admitted = [(e["t"], bool(e.get("forced")))
                for e in det.admission_log_ if e["admitted"]]
    assert all(t in [a for a, _ in admitted] for t in appended)
    last = 14
    for t, forced in admitted:
        if forced or t - last >= 3:
            assert t in appended, (
                f"admitted batch {t} satisfied the stride "
                f"but was not appended")
            last = t


def test_stride_one_appends_every_admission():
    det = _fit(_detector(temporal_series_stride_batches=1))
    n0 = len(det._temporal["series"])
    admitted = sum(bool(_admit(det, t)) for t in range(15, 20))
    assert admitted == 5
    assert len(det._temporal["series"]) == n0 + 5


def test_fit_rearms_stride():
    det = _fit(_detector(temporal_series_stride_batches=5))
    for t in range(15, 20):
        _admit(det, t)
    _fit(det)  # fresh fit: last series point is t=14 again
    assert det._last_series_t == 14
    _admit(det, 15)
    assert len(det._temporal["series"]) == 15, (
        "the first post-refit admission (gap 1 < 5) "
        "must not append")


def test_forced_admission_always_appends():
    # Round-9 Opus review, fix 4: at a stride above
    # admission_max_gap + 1 a forced admission could
    # be skipped by the stride; the guard re-baselines
    # on it, so the null must take the point.
    det = _fit(_detector(temporal_series_stride_batches=25,
                         admission_max_gap=2))
    n0 = len(det._temporal["series"])
    appended_forced = False
    for t in range(15, 30):
        frame = _make(t).drop(columns=[BATCH])
        doubled = pd.concat([frame, frame], ignore_index=True)
        rep = det.score(doubled)
        before = len(det._temporal["series"])
        det.admit(doubled, rep)
        entry = det.admission_log_[-1]
        if entry.get("forced"):
            assert len(det._temporal["series"]) == before + 1, (
                "a forced admission was skipped by the stride")
            appended_forced = True
            break
    assert appended_forced, "no forced admission occurred"
    assert len(det._temporal["series"]) > n0


def test_shipped_default_stride_is_one():
    det = LayeredDetector(partition_col=PARTITION,
                          target_col=TARGET)
    assert det.temporal_series_stride_batches == 1
    import pytest
    with pytest.raises(ValueError):
        _detector(temporal_series_stride_batches=0)
