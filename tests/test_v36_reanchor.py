"""v2.16 failing-first tests (SPEC §9-A47).

Loop 5 round 1 (D3): Fable's retrospective
re-anchor. No quarantine: the first W scored
batches are admitted live exactly as COMP4
admits them; at the end of the window ONE
decision is taken — a Pettitt-type rank step
test over the fit + window points per key,
priced by joint permutation within weekday
class at the existing family alpha — and the
baseline re-anchors at the step only if the
post-step segment has at least
temporal_min_batches points and no
significant trend. When no re-anchor fires
the output is byte-identical to the switch
being off.

These tests pin:
  1. no-fire byte-equivalence: a clean window
     under the switch produces the identical
     admission log and statistical flag
     pattern as live admission without it;
  2. a step inside the window with >= 8
     stable post-step points fires: event,
     t_base, series truncated to >= t_base,
     guard state back at its fit-time values;
  3. a step with < temporal_min_batches
     post-step points does not fire;
  4. a step whose segment keeps trending
     does not fire;
  5. a monotone ramp spanning the window
     does not fire;
  6. switch off = the A40 buffer judgement
     (the excision scenario still excises);
     re-anchor with window 0 is inert;
  7. a step inside the fit days re-anchors
     (added at the round's Opus review — the
     geometry that fired on real data);
  8. a ramp that levels off inside the
     window anchors at the step the test
     finds (A47 item 1e's third case).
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
                window_size=4000, seed=3, clean_budget=0.02)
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


def _run(det, mus, seed=1):
    """Score + admit each batch; return the per-batch
    statistical flag pattern (True = any statistical
    finding flagged)."""
    rng = np.random.default_rng(seed)
    pattern = []
    for mu in mus:
        f = _frame(rng, mu)
        rep = det.score(f)
        pattern.append(any(fl.flagged for fl in rep.findings
                           if fl.layer == "statistical"))
        det.admit(f, rep)
    return pattern


def _events(det, name="startup_reanchor"):
    return [e for e in det.ledger_events_
            if e.get("event") == name]


def test_no_fire_byte_equivalence():
    on = _fit(_detector(experimental_startup_buffer_batches=10,
                        experimental_startup_reanchor=True))
    off = _fit(_detector())
    pat_on = _run(on, [10.0] * 14)
    pat_off = _run(off, [10.0] * 14)
    assert pat_on == pat_off
    assert on.admission_log_ == off.admission_log_, \
        [(a, b) for a, b in zip(on.admission_log_,
                                off.admission_log_) if a != b]
    assert not _events(on)
    assert on._startup_t_base is None


def test_step_with_stable_segment_reanchors():
    det = _fit(_detector(experimental_startup_buffer_batches=10,
                         experimental_startup_reanchor=True))
    guard_at_fit = {k: list(v) for k, v in
                    det.drift_guard_state_.items()}
    _run(det, [10.0] * 2 + [14.0] * 8)
    ev = _events(det)
    assert len(ev) == 1, det.ledger_events_
    # combined points: fit t=0..9, window t=10..19;
    # the step is at window position 2 -> t_base 12,
    # post-step segment 8 points = temporal_min_batches.
    assert ev[0]["t_base"] == 12, ev
    assert det._startup_t_base == 12
    ts = [t for t, _s in det._temporal["series"]]
    assert ts and min(ts) >= 12, ts
    assert len(ts) >= 8, ts
    # the guard was exercised by the stepped batches
    # (they deviate hugely); the re-anchor resets it
    # to its fit-time state.
    assert det.drift_guard_state_ == guard_at_fit, \
        (det.drift_guard_state_, guard_at_fit)
    # the clock never moved backward or skipped:
    # 10 fit + 10 window batches consumed.
    assert det._temporal["next_t"] == 20


def test_step_with_short_segment_does_not_fire():
    det = _fit(_detector(experimental_startup_buffer_batches=10,
                         experimental_startup_reanchor=True))
    _run(det, [10.0] * 6 + [14.0] * 4)
    assert not _events(det), det.ledger_events_
    assert det._startup_t_base is None


def test_step_with_trending_segment_does_not_fire():
    det = _fit(_detector(experimental_startup_buffer_batches=10,
                         experimental_startup_reanchor=True))
    # step at window position 2, then the level keeps
    # climbing: the segment trends, so the re-anchor
    # must be blocked by the trend check.
    _run(det, [10.0] * 2
         + [14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0])
    assert not _events(det), det.ledger_events_
    assert det._startup_t_base is None


def test_monotone_ramp_window_does_not_fire():
    det = _fit(_detector(experimental_startup_buffer_batches=10,
                         experimental_startup_reanchor=True))
    _run(det, [10.0 + float(i) for i in range(10)])
    assert not _events(det), det.ledger_events_
    assert det._startup_t_base is None


def test_step_in_fit_days_reanchors():
    # The only geometry that fired on real data
    # in the round's composition: the step sits
    # inside the fit days (last two fit batches
    # already at the new level), the window is
    # flat at that level. Added at the round's
    # Opus review — the first form of this file
    # stepped only inside the window.
    det = _detector(experimental_startup_buffer_batches=10,
                    experimental_startup_reanchor=True)
    rng = np.random.default_rng(0)
    frames = [_frame(rng, 10.0) for _ in range(8)] \
        + [_frame(rng, 14.0) for _ in range(2)]
    cal = pd.concat(frames, ignore_index=True)
    cal["batch"] = np.repeat([f"b{i}" for i in range(10)],
                             [len(f) for f in frames])
    det.fit(cal, batch_col="batch")
    _run(det, [14.0] * 10)
    ev = _events(det)
    assert len(ev) == 1, det.ledger_events_
    assert ev[0]["t_base"] == 8, ev
    assert det._startup_t_base == 8


def test_ramp_then_plateau_anchors_at_the_step():
    # A47 item 1e's third case: a ramp that
    # levels off inside the window may anchor —
    # at the step the test finds (the argmax
    # split), with the flat segment behind it.
    det = _fit(_detector(
        experimental_startup_buffer_batches=10,
        experimental_startup_reanchor=True))
    _run(det, [10.0, 12.0] + [14.0] * 8)
    ev = _events(det)
    assert len(ev) == 1, det.ledger_events_
    assert ev[0]["t_base"] in (11, 12), ev


def test_switch_off_keeps_buffer_judgement():
    det = _fit(_detector(experimental_startup_buffer_batches=6,
                         experimental_startup_reanchor=False))
    rng = np.random.default_rng(1)
    for i in range(6):
        f = _frame(rng, 10.0 + 2.0 * (i + 1))
        det.admit(f, det.score(f))
    assert det._startup_judged
    assert any(e.get("startup_excised")
               for e in det.admission_log_)
    assert not _events(det)


def test_reanchor_inert_without_window():
    det = _fit(_detector(experimental_startup_buffer_batches=0,
                         experimental_startup_reanchor=True))
    _run(det, [10.0] * 2 + [14.0] * 8)
    assert not _events(det), det.ledger_events_
    assert det._startup_t_base is None
