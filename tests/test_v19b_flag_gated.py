"""v1.9 (SPEC §9-A30): flag-gated start-up admission
and the freeze ablation arm.

Committed in A30 / C-V19b-5. On pre-A30 code the two
experimental flags do not exist. Pinned here: inside
the window a flagged batch is probation-rejected and
an unflagged clean batch is admitted on the screens'
merits; the guard advances in flag-gated mode;
_consec_rejects is untouched by probation rejections;
the freeze arm (guard advance off) leaves the guard
state unchanged across the window.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(t: int, seed: int = 20261206):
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
                  seed=3, recalibrate_every=5,
                  admission_probation_batches=5)
    params.update(kw)
    return LayeredDetector(**params)


def _fit(det, n_cal=15):
    cal = pd.concat([_make(t) for t in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def _frame(t, spike=False):
    df = _make(t).drop(columns=[BATCH])
    if spike:
        mask = df[PARTITION] == "a"
        df.loc[mask, TARGET] = df.loc[mask, TARGET] * 4.0
    return df


def test_flag_gated_rejects_flagged_admits_unflagged():
    det = _fit(_detector(probation_flag_gated=True))
    clean = _frame(15)
    rep_clean = det.score(clean)
    assert not rep_clean.any_flag, (
        "construction error: the clean toy batch flags")
    assert det.admit(clean, rep_clean) is True, (
        "flag-gated probation admitted no unflagged batch "
        "inside the window — it must take the screens' "
        "merits")
    spiked = _frame(16, spike=True)
    rep_spike = det.score(spiked)
    assert rep_spike.any_flag, (
        "construction error: the spiked batch does not flag")
    assert det.admit(spiked, rep_spike) is False
    entry = det.admission_log_[-1]
    assert entry.get("probation"), (
        f"flagged in-window rejection not logged as "
        f"probation: {entry}")
    assert det._consec_rejects == 0, (
        "a probation rejection touched _consec_rejects")


def test_freeze_arm_leaves_guard_unchanged():
    det = _fit(_detector(
        probation_flag_gated=False,
        experimental_probation_guard_advance=False))
    before = {k: list(v) for k, v in
              det.drift_guard_state_.items()}
    for t in range(15, 20):
        frame = _frame(t, spike=True)
        det.admit(frame, det.score(frame))
    assert det.drift_guard_state_ == before, (
        "the freeze arm advanced the drift guard inside "
        "the window — it must reproduce the cold-guard "
        "freeze baseline")
    assert all(e.get("probation") for e in det.admission_log_), (
        "freeze-arm in-window rejections not logged as "
        "probation")


def test_flag_gated_counter_semantics_in_window():
    # Round-5 Opus review, Q1: in flag-gated mode the
    # anti-freeze counter is live inside the window for
    # non-probation rejections. Pinned semantics: a
    # flagged batch arriving with the counter at the gap
    # has its forced admission cancelled by probation
    # WITHOUT resetting the counter; the next unflagged
    # batch is then force-admitted inside the window.
    det = _fit(_detector(
        probation_flag_gated=True, admission_max_gap=2))
    det._consec_rejects = det.admission_max_gap
    spiked = _frame(15, spike=True)
    rep = det.score(spiked)
    assert rep.any_flag
    assert det.admit(spiked, rep) is False
    assert det.admission_log_[-1].get("probation")
    assert det._consec_rejects == det.admission_max_gap, (
        "probation reset or consumed the anti-freeze "
        "counter — it must leave it untouched")
    clean = _frame(16)
    rep_clean = det.score(clean)
    assert not rep_clean.any_flag
    assert det.admit(clean, rep_clean) is True, (
        "the pending forced admission did not fire on "
        "the next unflagged in-window batch")
    assert det.admission_log_[-1].get("forced"), (
        "the in-window admission was not the forced one")


def test_flag_gated_guard_still_advances():
    det = _fit(_detector(probation_flag_gated=True))
    before = {k: list(v) for k, v in
              det.drift_guard_state_.items()}
    for t in range(15, 20):
        frame = _frame(t, spike=True)
        det.admit(frame, det.score(frame))
    after = det.drift_guard_state_
    moved = any(after.get(k) != v for k, v in before.items())
    cusum_seen = max(e.get("cusum_max", 0.0)
                     for e in det.admission_log_)
    assert moved or cusum_seen > 0, (
        "the guard did not advance in flag-gated mode")
