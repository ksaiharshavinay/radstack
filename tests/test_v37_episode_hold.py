"""v2.17 failing-first tests (SPEC §9-A48
addendum): the episode hold, approved by
Harsha's decision 1 (loop5-2026-12-06/
decisions.md) after the COMP11 measurement.

Design (Fable's rank 2): an ongoing episode
counts as ONE alarm (the onset). After an
alarm the offending keys are "out of
control" and raise no new alarm until
admission re-baselines them. The switch is
experimental_edetect_episode_hold (only with
the e-detector on): the accumulator's inputs
are computed over live keys only; on an
alarm the batch's flagged temporal keys join
the out-of-control set; a batch flagging
exclusively out-of-control keys logs a
never-flagging edetect_episode_ongoing
ledger event and counts no alert; the next
admitted batch clears the set.

These tests pin:
  1. an alarm puts the flagged keys out of
     control;
  2. a repeat of the same shift raises no
     new alarm: findings gated off, an
     ongoing event logged, the key still
     out of control;
  3. admission re-baselines: after a clean
     batch is admitted the set is empty and
     the same shift alarms again;
  4. switch off = no tracking (the set
     stays empty, COMP11 behaviour);
  5. episode switch on but e-detector off
     = inert;
  6. fit resets the set;
  7. duration tracking (A48 addendum 2,
     Harsha's refinement): the episode's
     onset is logged, ongoing days are
     counted, and admission closes the
     episode with its duration in scored
     batches (t_close - t_onset) reported
     in the closed event;
  8. an episode still open carries its
     ongoing-day count on the open record.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector


def _frame(rng, mu_a, n=60):
    rows = []
    for s, mu in (("a", mu_a), ("b", 20.0), ("c", 30.0)):
        for v in rng.normal(mu, 0.5, size=n):
            rows.append({"part": s, "y": float(v), "c": 7.0})
    return pd.DataFrame(rows)


def _detector(**kw):
    base = dict(partition_col="part", target_col="y", alpha=0.01,
                window_size=4000, seed=3, clean_budget=0.02,
                temporal_min_batches=6)
    base.update(kw)
    return LayeredDetector(**base)


def _fit(det, seed=0):
    rng = np.random.default_rng(seed)
    frames = [_frame(rng, 10.0) for _ in range(10)]
    cal = pd.concat(frames, ignore_index=True)
    cal["batch"] = np.repeat([f"b{i}" for i in range(10)],
                             [len(f) for f in frames])
    det.fit(cal, batch_col="batch")
    return det


def _episode_det():
    return _fit(_detector(
        experimental_temporal_edetector=True,
        experimental_edetect_hold=True,
        experimental_edetect_episode_hold=True))


def _stat_flagged(rep):
    return [f for f in rep.findings
            if f.layer == "statistical" and f.flagged]


def _ongoing_events(det):
    return [e for e in det.ledger_events_
            if e.get("event") == "edetect_episode_ongoing"]


def test_alarm_puts_flagged_keys_out_of_control():
    det = _episode_det()
    rep = det.score(_frame(np.random.default_rng(1), 16.0))
    assert _stat_flagged(rep), "the shifted batch must alarm"
    assert ("slice_mean", "a", "y") in det._edetect_ooc, \
        det._edetect_ooc


def test_repeat_shift_is_ongoing_not_a_new_alarm():
    det = _episode_det()
    det.score(_frame(np.random.default_rng(1), 16.0))
    assert det._edetect_ooc
    rep = det.score(_frame(np.random.default_rng(2), 16.0))
    assert not _stat_flagged(rep), \
        "an ongoing episode must not raise a new alarm"
    assert _ongoing_events(det), \
        "the ongoing day must be logged as ongoing"
    assert ("slice_mean", "a", "y") in det._edetect_ooc


def test_admission_rebaselines_and_the_key_can_alarm_again():
    det = _episode_det()
    det.score(_frame(np.random.default_rng(1), 16.0))
    det.score(_frame(np.random.default_rng(2), 16.0))
    assert det._edetect_ooc
    clean = _frame(np.random.default_rng(3), 10.0)
    rep = det.score(clean)
    assert det.admit(clean, rep) is True
    assert det._edetect_ooc == set(), \
        "admission must re-baseline the out-of-control set"
    rep2 = det.score(_frame(np.random.default_rng(4), 16.0))
    assert _stat_flagged(rep2), \
        "after re-baselining the same shift must alarm again"


def test_switch_off_no_tracking():
    det = _fit(_detector(experimental_temporal_edetector=True,
                         experimental_edetect_hold=True))
    rep = det.score(_frame(np.random.default_rng(1), 16.0))
    assert _stat_flagged(rep)
    assert det._edetect_ooc == set()
    assert not _ongoing_events(det)


def test_episode_switch_inert_without_edetector():
    det = _fit(_detector(experimental_edetect_episode_hold=True))
    rep = det.score(_frame(np.random.default_rng(1), 16.0))
    assert _stat_flagged(rep), \
        "without the e-detector the batch flags at nominal alpha"
    assert det._edetect_ooc == set()


def test_fit_resets_the_set():
    det = _episode_det()
    det.score(_frame(np.random.default_rng(1), 16.0))
    assert det._edetect_ooc
    _fit(det, seed=5)
    assert det._edetect_ooc == set()


def _events(det, name):
    return [e for e in det.ledger_events_
            if e.get("event") == name]


def test_episode_duration_tracked_and_reported_on_close():
    det = _episode_det()
    # onset at t=10 (the first scored batch);
    # the shifted batches are rejected, so the
    # episode stays open across t=11 and t=12
    for seed in (1, 2, 3):
        frame = _frame(np.random.default_rng(seed), 16.0)
        rep = det.score(frame)
        assert det.admit(frame, rep) is False
    onset = _events(det, "edetect_episode_onset")
    assert len(onset) == 1 and onset[0]["t"] == 10, onset
    assert len(_ongoing_events(det)) == 2
    # clean batches follow until one is admitted
    # (the guard state left by the shifted
    # batches can screen the first ones out);
    # the admitting batch re-baselines and
    # closes the episode on the record
    t_admit = None
    for seed in range(4, 12):
        clean = _frame(np.random.default_rng(seed), 10.0)
        rep = det.score(clean)
        t_before = int(det._temporal["next_t"])
        if det.admit(clean, rep):
            t_admit = t_before
            break
    assert t_admit is not None, "no clean batch was admitted"
    assert t_admit >= 13
    closed = _events(det, "edetect_episode_closed")
    assert len(closed) == 1, closed
    assert closed[0]["t"] == t_admit, closed
    assert closed[0]["duration_days"] == t_admit - 10, closed
    assert closed[0]["ongoing_days"] == 2, closed
    assert closed[0]["closed_by"] == "admission", closed
    assert det._edetect_episode_open is None
    assert det._edetect_ooc == set()


def test_open_episode_carries_its_ongoing_count():
    det = _episode_det()
    det.score(_frame(np.random.default_rng(1), 16.0))
    det.score(_frame(np.random.default_rng(2), 16.0))
    assert det._edetect_episode_open is not None
    assert det._edetect_episode_open["ongoing_days"] == 1
    assert det._edetect_episode_open["t"] == 10
