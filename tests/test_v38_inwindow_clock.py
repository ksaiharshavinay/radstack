"""v2.18 failing-first tests (SPEC §9-A49).

Loop 6 round 1 (D3 close-out): the in-window
clock defect, recorded since EVAL-V34 §1.
During the start-up buffer window, buffered
admit() calls did not advance next_t, so every
in-window batch was SCORED against the temporal
null extrapolated to t0 — the centre, phase and
ledger all read next_t at score time — and the
replayed prefix's admission decisions consumed
reports computed at that stale t. A49 repairs
it as a plain defect: each buffered batch
consumes its time index as it is buffered, so
the k-th in-window batch (0-based) is scored at
t = t0 + k; the judgement recovers the window's
start as next_t - W and its arithmetic (replay
from t0, A45's closing next_t = t0 + W) is
unchanged.

The scenario: the fit's slice-'a' means climb
+1.0 per batch, so the temporal fit carries a
slope of about +1. In-window batches continue
the climb exactly. Scored at their true
positions their standardised deviations are
noise-sized and the (slice_mean, 'a') finding
does not flag; scored at the frozen t0 the
deviation grows by about one slope unit per
batch — tens of residual scales — and the
finding flags from the second batch on.

These tests pin:
  1. the score-time clock: before the k-th
     in-window score, next_t == t0 + k, and the
     trending key's finding does not flag on
     any in-window batch;
  2. the judgement is preserved: the window
     still judges at W, nothing is excised in
     this scenario, and the clock closes at
     t0 + W (the A45 outcome);
  3. the control: with no buffer configured,
     the same trending batches score unflagged
     (passes before and after the repair).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

KEY = ("slice_mean", "a", "y")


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


def _fit_trending(det, seed=0):
    """Fit on 10 batches whose slice-'a' mean
    climbs +1.0 per batch (10, 11, ..., 19)."""
    rng = np.random.default_rng(seed)
    frames = [_frame(rng, 10.0 + i) for i in range(10)]
    cal = pd.concat(frames, ignore_index=True)
    cal["batch"] = np.repeat([f"b{i}" for i in range(10)],
                             [len(f) for f in frames])
    det.fit(cal, batch_col="batch")
    return det


def _key_finding(report):
    for f in report.findings:
        if (f.statistic, f.slice, f.column) == KEY:
            return f
    raise AssertionError("the trending key produced no finding")


def test_inwindow_batches_are_scored_at_their_true_t():
    det = _fit_trending(
        _detector(experimental_startup_buffer_batches=6))
    assert det._temporal["next_t"] == 10
    rng = np.random.default_rng(1)
    for k in range(6):
        # The k-th in-window batch sits at stream
        # position t0 + k; its score must be taken
        # against the null extrapolated there.
        assert det._temporal["next_t"] == 10 + k, (
            f"in-window batch {k} scored at "
            f"t={det._temporal['next_t']}, expected {10 + k}")
        f = _frame(rng, 20.0 + k)
        rep = det.score(f)
        finding = _key_finding(rep)
        assert not finding.flagged, (
            f"in-window batch {k}: the trending key "
            f"flagged (p={finding.p_value}) — its score "
            f"was taken at a stale t")
        assert finding.p_value > 0.05, (
            f"in-window batch {k}: p={finding.p_value} "
            f"is the stale-t signature, not noise")
        det.admit(f, rep)


def test_judgement_and_closing_clock_preserved():
    det = _fit_trending(
        _detector(experimental_startup_buffer_batches=6))
    rng = np.random.default_rng(1)
    for k in range(6):
        f = _frame(rng, 20.0 + k)
        det.admit(f, det.score(f))
    assert det._startup_judged
    # The window follows the fit's own trend, so
    # the CUSUM judgement has nothing to excise.
    assert not any(e.get("startup_excised")
                   for e in det.admission_log_)
    # The replayed window batches were admitted
    # at t = 10..15 (the non-placeholder entries).
    # A45's replay already produced these times;
    # what the repair changes is that the reports
    # they were admitted on were also scored at
    # those t (test 1), not at t0.
    replay_ts = sorted(
        e["t"] for e in det.admission_log_
        if not e.get("startup_buffered")
        and 10 <= e["t"] <= 15)
    assert replay_ts == [10, 11, 12, 13, 14, 15]
    # A45's closing outcome is unchanged.
    assert det._temporal["next_t"] == 16
    # And the next batch is logged at its true t.
    f = _frame(rng, 26.0)
    det.admit(f, det.score(f))
    assert det.admission_log_[-1]["t"] == 16


def test_no_buffer_control_scores_unflagged():
    det = _fit_trending(_detector())
    rng = np.random.default_rng(1)
    for k in range(6):
        f = _frame(rng, 20.0 + k)
        rep = det.score(f)
        assert not _key_finding(rep).flagged
        det.admit(f, rep)
