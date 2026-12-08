"""v2.15 failing-first tests (SPEC §9-A46).

Loop 4 round 5 (D3): the changepoint judgement
for the start-up buffer. Instead of the guard
CUSUM's first-trip excision, fit one step per
temporal key on the buffered values'
standardised residuals: batches from the latest
stepped key's changepoint are replayed as the
baseline; earlier batches are pre-baseline
(not admitted, distinct marker, on the time
axis). A whole-window shift admits the whole
window as the new baseline and logs the shift.

These tests pin:
  1. a clean window admits all, with no
     pre-baseline entries and no event;
  2. a step at tau=5 of 10: batches 0-4 are
     pre-baseline, 5-9 are replayed decisions,
     the changepoint event records the cut;
  3. a whole-window shift: everything is
     replayed, the event marks the shift;
  4. the clock: next_t advances by the full
     window under the new judgement (A45);
  5. switch off = the A40 CUSUM judgement
     (the v29 excision scenario still excises).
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
                temporal_min_batches=6,
                experimental_startup_buffer_batches=10,
                experimental_startup_changepoint_judgement=True)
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
    rng = np.random.default_rng(seed)
    for mu in mus:
        f = _frame(rng, mu)
        det.admit(f, det.score(f))
    assert det._startup_judged


def test_clean_window_admits_all():
    det = _fit(_detector())
    _run(det, [10.0] * 10)
    log = det.admission_log_
    assert len(log) == 10
    assert all(e["admitted"] for e in log), log
    assert not any(e.get("startup_prebaseline") for e in log)
    assert not any(e.get("event") == "startup_changepoint"
                   for e in det.ledger_events_)


def test_step_window_cuts_at_the_step():
    det = _fit(_detector())
    _run(det, [10.0] * 5 + [13.0] * 5)
    log = det.admission_log_
    pre = [e for e in log if e.get("startup_prebaseline")]
    rest = [e for e in log if not e.get("startup_prebaseline")]
    assert len(pre) == 5 and len(rest) == 5, log
    assert all(not e["admitted"] for e in pre)
    assert [e["t"] for e in pre] == [10, 11, 12, 13, 14]
    assert not any(e.get("startup_excised") for e in log)
    ev = [e for e in det.ledger_events_
          if e.get("event") == "startup_changepoint"]
    assert ev and ev[0]["cut"] == 5, det.ledger_events_


def test_latest_tau_across_keys_sets_the_cut():
    # Two keys step at different taus: slice "a"
    # at tau=3, slice "b" at tau=6. The committed
    # rule takes the LATEST stepped key's tau
    # (the baseline must be post-change for every
    # stepped key): cut == 6. Added at the Opus
    # review — the first form's tests stepped
    # only one key, so max() vs min() was
    # indistinguishable.
    def frame2(rng, mu_a, mu_b, n=60):
        rows = []
        for s, mu in (("a", mu_a), ("b", mu_b), ("c", 30.0)):
            for v in rng.normal(mu, 0.5, size=n):
                rows.append({"part": s, "y": float(v), "c": 7.0})
        return pd.DataFrame(rows)

    det = _fit(_detector())
    rng = np.random.default_rng(1)
    mus = [(10.0, 20.0)] * 3 + [(13.0, 20.0)] * 3 \
        + [(13.0, 23.0)] * 4
    for mu_a, mu_b in mus:
        f = frame2(rng, mu_a, mu_b)
        det.admit(f, det.score(f))
    assert det._startup_judged
    ev = [e for e in det.ledger_events_
          if e.get("event") == "startup_changepoint"]
    assert ev and ev[0]["cut"] == 6, det.ledger_events_
    pre = [e for e in det.admission_log_
           if e.get("startup_prebaseline")]
    assert len(pre) == 6


def test_replayed_segment_lands_at_true_positions():
    # The replayed batches must be logged at
    # t0+cut .. t0+W-1, not from t0 — the
    # pre-baseline batches consume their indices
    # first (admit() assigns the series point
    # the same t_index it logs). Added after the
    # first COMP9 measurement exposed the shift.
    det = _fit(_detector())
    _run(det, [10.0] * 5 + [13.0] * 5)
    log = det.admission_log_
    replayed = [e for e in log
                if not e.get("startup_prebaseline")]
    assert [e["t"] for e in replayed] == [15, 16, 17, 18, 19], \
        [(e["t"], e["admitted"]) for e in log]


def test_whole_window_shift_admits_all_and_logs():
    det = _fit(_detector())
    _run(det, [13.0] * 10)
    log = det.admission_log_
    assert not any(e.get("startup_prebaseline") for e in log)
    assert not any(e.get("startup_excised") for e in log)
    ev = [e for e in det.ledger_events_
          if e.get("event") == "startup_changepoint"]
    assert ev and ev[0]["cut"] == 0
    assert ev[0].get("whole_window_shift") is True


def test_clock_advances_by_full_window():
    det = _fit(_detector())
    _run(det, [10.0] * 5 + [13.0] * 5)
    assert det._temporal["next_t"] == 20


def test_aligned_denominator_with_missing_values():
    # A46's committed form divides by sqrt(W - tau),
    # not sqrt(finite count): a segment of three
    # positions with one missing value and two
    # batches at z ~ 2.6 must NOT step
    # (5.2/sqrt(3) = 3.0 < 3.5), where the
    # unaligned form would (5.2/sqrt(2) = 3.7).
    # With all three present at the same z it
    # must step (7.8/sqrt(3) = 4.5). Added at the
    # EGM review — no earlier test pinned the
    # denominator.
    det0 = _fit(_detector(experimental_startup_buffer_batches=4))
    key = ("slice_mean", "a", "y")
    scale = det0._temporal_fit["per_key"][key]["scale"]
    mu = 10.0 + 2.6 * scale

    def run(drop_middle: bool):
        det = _fit(_detector(experimental_startup_buffer_batches=4))
        rng = np.random.default_rng(1)
        for i in range(4):
            f = _frame(rng, mu if i >= 1 else 10.0)
            if drop_middle and i == 2:
                # slice "a" absent this batch: its
                # mean/volume values are missing
                f = f[f["part"] != "a"]
            det.admit(f, det.score(f))
        return [e for e in det.ledger_events_
                if e.get("event") == "startup_changepoint"]

    ev_missing = run(drop_middle=True)
    assert all("('slice_mean', 'a', 'y')" not in e["steps"]
               for e in ev_missing), ev_missing
    ev_full = run(drop_middle=False)
    assert ev_full and \
        "('slice_mean', 'a', 'y')" in ev_full[0]["steps"]


def test_switch_off_keeps_cusum_judgement():
    det = _fit(_detector(
        experimental_startup_buffer_batches=6,
        experimental_startup_changepoint_judgement=False))
    rng = np.random.default_rng(1)
    for i in range(6):
        f = _frame(rng, 10.0 + 2.0 * (i + 1))
        det.admit(f, det.score(f))
    assert det._startup_judged
    assert any(e.get("startup_excised")
               for e in det.admission_log_)
    assert not any(e.get("startup_prebaseline")
                   for e in det.admission_log_)
