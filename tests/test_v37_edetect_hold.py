"""v2.17 failing-first tests (SPEC §9-A48).

Loop 5 round 2 (D2): Fable's P2 rank-1 tripwire
rebuild, minus its decision-gated parts. The
switch `experimental_edetect_hold` (only with
`experimental_temporal_edetector` on) changes
_edetect_update in two ways: the Bonferroni
factor K is dropped (the incoming p-values are
already max-T adjusted — _temporal_findings
prices every key against the simulated family
maxima), and a crossing with no reportable
finding neither alarms nor resets: R is capped
at c and the alarm fires on the next reportable
batch while R sits at c. The Irwin-Hall
threshold and the episode hold are NOT built
(blocked on Harsha's decisions; A48 item 2).

These tests pin:
  1. switch off = the A44 behaviour exactly
     (alarm pattern and R trajectory match a
     hand-rolled legacy simulation, with the
     reportable argument passed and ignored);
  2. the K-drop arithmetic (p_batch = p_min);
  3. the silent-crossing hold: cap at c, no
     alarm, no reset; a further non-reportable
     batch stays capped; a reportable batch
     then alarms and resets;
  4. a reportable crossing below the cap
     behaves as at A44 (alarm + reset);
  5. a weak batch (e < c/(1+c)) decays R out
     of the held state by the ordinary
     recursion — the cap is a ceiling, not a
     latch;
  6. a batch with no finite p-value at the
     cap makes no update;
  7. end-to-end: both switches on — a clean
     batch does not flag, a strongly shifted
     batch alarms and flags.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

C = 1.0 / 0.0747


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


def _legacy_sim(script):
    """The A44 rule, hand-rolled: Bonferroni
    batch p, kappa=0.5 calibrator, SR recursion,
    reset on any crossing."""
    R = 0.0
    out = []
    for ps in script:
        finite = [p for p in ps if p is not None
                  and np.isfinite(p)]
        if not finite:
            out.append((False, R))
            continue
        p_batch = min(1.0, len(finite) * min(finite))
        e = 0.5 / np.sqrt(max(p_batch, 1e-12))
        R = float(e * (1.0 + R))
        if R >= C:
            R = 0.0
            out.append((True, R))
        else:
            out.append((False, R))
    return out


def _hold_det():
    return _fit(_detector(experimental_temporal_edetector=True,
                          experimental_edetect_hold=True))


def _drive_to_cap(det):
    # p_min = 0.04, e = 2.5: R = 2.5, 8.75, then
    # 24.375 >= c on a non-reportable batch.
    assert det._edetect_update([0.04, 0.5],
                               reportable=False) is False
    assert det._edetect_update([0.04, 0.5],
                               reportable=False) is False
    assert det._edetect_update([0.04, 0.5],
                               reportable=False) is False
    assert det._edetect_sr == C


def test_switch_off_is_legacy():
    script = [[0.25], [0.01, 0.02, 0.03], [0.9], [0.0016],
              [0.04, 0.5], [float("nan")], [0.25], [0.0009]]
    flags = [False, True, False, False, True, False, False, True]
    det = _fit(_detector(experimental_temporal_edetector=True))
    expected = _legacy_sim(script)
    for ps, rep, (alarm, r) in zip(script, flags, expected):
        got = det._edetect_update(ps, reportable=rep)
        assert got is alarm, (ps, got, alarm)
        assert abs(det._edetect_sr - r) < 1e-9, (ps, det._edetect_sr, r)


def test_k_dropped_arithmetic():
    det = _hold_det()
    # three finite p-values, min 0.04: with K the
    # batch p would be 0.12 (e = 1.443); without
    # K it is 0.04 and e = 0.5/sqrt(0.04) = 2.5.
    assert det._edetect_update([0.04, 0.5, 0.9],
                               reportable=False) is False
    assert abs(det._edetect_sr - 2.5) < 1e-12


def test_silent_crossing_holds_at_cap():
    det = _hold_det()
    _drive_to_cap(det)
    # a further non-reportable batch with a
    # strong e stays capped, still no alarm
    assert det._edetect_update([0.04, 0.5],
                               reportable=False) is False
    assert det._edetect_sr == C
    # the next reportable batch alarms and resets
    assert det._edetect_update([0.005],
                               reportable=True) is True
    assert det._edetect_sr == 0.0


def test_reportable_crossing_below_cap_is_legacy():
    det = _hold_det()
    assert det._edetect_update([0.04, 0.5],
                               reportable=False) is False
    assert det._edetect_update([0.04, 0.5],
                               reportable=False) is False
    assert abs(det._edetect_sr - 8.75) < 1e-12
    # reportable batch crosses: alarm + reset
    assert det._edetect_update([0.04],
                               reportable=True) is True
    assert det._edetect_sr == 0.0


def test_weak_batch_decays_out_of_hold():
    det = _hold_det()
    _drive_to_cap(det)
    # p_min = 0.9: e = 0.527 < c/(1+c) = 0.9305,
    # so R decays below c by the recursion.
    assert det._edetect_update([0.9],
                               reportable=False) is False
    expected = 0.5 / np.sqrt(0.9) * (1.0 + C)
    assert abs(det._edetect_sr - expected) < 1e-9
    assert det._edetect_sr < C


def test_no_finite_p_at_cap_makes_no_update():
    det = _hold_det()
    _drive_to_cap(det)
    assert det._edetect_update([float("nan")],
                               reportable=True) is False
    assert det._edetect_update([], reportable=True) is False
    assert det._edetect_sr == C


def test_end_to_end_gating_with_hold():
    rng = np.random.default_rng(1)
    det = _fit(_detector(experimental_temporal_edetector=True,
                         experimental_edetect_hold=True))
    clean = det.score(_frame(rng, 10.0))
    assert not any(f.flagged for f in clean.findings
                   if f.layer == "statistical")
    shifted = det.score(_frame(rng, 16.0))
    assert any(f.flagged for f in shifted.findings
               if f.layer == "statistical"), \
        "a strongly shifted batch must alarm and flag"
