"""v1.9 (SPEC §9-A29): start-up admission probation.

Failing-first, committed in A29 / C-V19-5: on v1.8 code
LayeredDetector has no admission_probation_batches
parameter at all. The mechanism pinned here: for the
first P admit() calls after a temporal fit, admit()
returns False and appends nothing, whatever the
screens say; the drift guard still advances on those
batches; _consec_rejects is untouched inside the
window (the forced-admission rule cannot fire there);
with P = 0 the admission sequence is the pre-A29 one.
The cold-start criterion itself is C-V19-1 (the C13+
cell in test_v09_fir.py).
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(t: int, drift_start: int | None, seed: int = 20261206):
    rng = np.random.default_rng(seed + 104729 * t)
    mean_a = 10.0
    if drift_start is not None and t >= drift_start:
        mean_a += 0.0112 * (t - drift_start + 1)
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
    # These tests pin A29's ungated form; A30 ships the
    # flag-gated form as the default, so opt out here.
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5,
                  probation_flag_gated=False)
    params.update(kw)
    return LayeredDetector(**params)


def _fit(det, n_cal=15):
    cal = pd.concat([_make(t, None) for t in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def _score_admit(det, t, drift_start=None):
    frame = _make(t, drift_start).drop(columns=[BATCH])
    rep = det.score(frame)
    return det.admit(frame, rep)


def test_probation_rejects_first_p_and_logs():
    det = _fit(_detector(admission_probation_batches=3))
    out = [_score_admit(det, t) for t in range(15, 21)]
    assert out[:3] == [False, False, False], (
        f"probation admissions {out} — the first 3 admit "
        "calls after fit must be rejected")
    entries = det.admission_log_[:3]
    assert all(e.get("probation") for e in entries), (
        f"probation rejections not logged as such: {entries}")
    # the forced-admission counter is untouched inside
    # the window, and the 4th call is the screen's own
    # decision (this clean batch is admitted)
    assert out[3] is True
    assert not det.admission_log_[3].get("probation")
    assert det._consec_rejects == 0, (
        "the anti-freeze counter moved during or after "
        "the probation window on a clean stream — in the "
        "ungated form it must stay 0 throughout the "
        "window (C-V19-5)")


def test_guard_advances_during_probation():
    det = _fit(_detector(admission_probation_batches=5))
    before = {k: list(v) for k, v in det.drift_guard_state_.items()}
    for t in range(15, 20):
        _score_admit(det, t, drift_start=15)
    after = det.drift_guard_state_
    moved = any(after.get(k) != v for k, v in before.items())
    cusum_seen = max(e.get("cusum_max", 0.0)
                     for e in det.admission_log_)
    assert moved or cusum_seen > 0, (
        "the drift guard did not advance during probation "
        "— its evidence stream must be the scored batches, "
        "probation or not")


def test_probation_zero_is_pre_a29_behaviour():
    det = _fit(_detector(admission_probation_batches=0))
    out = [_score_admit(det, t) for t in range(15, 21)]
    assert not any(e.get("probation") for e in det.admission_log_)
    assert out == [True] * 6, (
        f"with P=0 the clean stream's admission sequence "
        f"must be the pre-A29 one (all admitted): {out}")


def test_fit_rearms_probation():
    det = _fit(_detector(admission_probation_batches=2))
    for t in range(15, 19):
        _score_admit(det, t)
    _fit(det)  # a fresh fit is a new start-up
    out = [_score_admit(det, t) for t in range(15, 18)]
    assert out[:2] == [False, False], (
        "probation did not re-arm on a fresh fit()")
