"""v2.13 failing-first tests (SPEC §9-A44).

Loop 4 round 3 (D2): the e-detector — a
Shiryaev–Roberts evidence accumulator over the
temporal Layer-2 family's p-values, replacing
the sliding ACI level. The threshold is derived
from the committed tripwire bound by the
restart-after-alarm expectation, c = 1/0.0747,
never from a stream.

These tests pin:
  1. the SR recursion, the Bonferroni batch
     p-value, the kappa=0.5 calibrator, the
     alarm and the restart — by direct calls to
     the update with known p-values;
  2. the committed threshold value;
  3. the no-finite-p no-update rule;
  4. end-to-end gating: a clean batch does not
     flag statistically under the switch, a
     strongly shifted batch alarms and flags;
  5. switch off = inert; ACI inert while the
     e-detector is on.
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


def test_threshold_is_the_committed_derivation():
    det = _fit(_detector(experimental_temporal_edetector=True))
    assert det._edetect_threshold == C
    assert det._edetect_sr == 0.0


def test_sr_recursion_bonferroni_and_restart():
    det = _fit(_detector(experimental_temporal_edetector=True))
    # one p of 0.25: e = 0.5/sqrt(0.25) = 1.0; R = 1*(1+0) = 1
    assert det._edetect_update([0.25]) is False
    assert abs(det._edetect_sr - 1.0) < 1e-12
    # again: R = 1*(1+1) = 2
    assert det._edetect_update([0.25]) is False
    assert abs(det._edetect_sr - 2.0) < 1e-12
    # Bonferroni: three p-values, min 0.01 -> p_batch 0.03,
    # e = 0.5/sqrt(0.03) = 2.8868; R = e*(1+2) = 8.660
    assert det._edetect_update([0.01, 0.02, 0.03]) is False
    assert abs(det._edetect_sr - 2.886751345948129 * 3) < 1e-9
    # a tiny p: e = 0.5/sqrt(0.0016) = 12.5;
    # R = 12.5*(1+8.660) = 120.75 >= c -> alarm, restart to 0
    assert det._edetect_update([0.0016]) is True
    assert det._edetect_sr == 0.0


def test_no_finite_p_no_update():
    det = _fit(_detector(experimental_temporal_edetector=True))
    det._edetect_update([0.25])
    before = det._edetect_sr
    assert det._edetect_update([float("nan"), float("nan")]) is False
    assert det._edetect_update([]) is False
    assert det._edetect_sr == before


def test_end_to_end_gating():
    rng = np.random.default_rng(1)
    det = _fit(_detector(experimental_temporal_edetector=True))
    clean = det.score(_frame(rng, 10.0))
    assert not any(f.flagged for f in clean.findings
                   if f.layer == "statistical")
    shifted = det.score(_frame(rng, 16.0))
    assert any(f.flagged for f in shifted.findings
               if f.layer == "statistical"), \
        "a strongly shifted batch must alarm and flag"
    # control: the same shifted batch flags with the switch off
    det_off = _fit(_detector())
    rep = det_off.score(_frame(np.random.default_rng(1), 16.0))
    assert any(f.flagged for f in rep.findings
               if f.layer == "statistical")


def test_nominal_flag_gated_off_below_threshold():
    # A batch that flags at the nominal alpha (switch
    # off: slice-"a" mean 11.3, p_min = 0.005) is
    # gated off under the e-detector: its evidence
    # (p_batch = 6 * 0.005 = 0.03, e = 2.89) leaves
    # R = 2.89 < c. Added at the round's Opus review
    # — the first form of the end-to-end test never
    # exercised the gate itself.
    frame = _frame(np.random.default_rng(7), 11.3)
    det_off = _fit(_detector())
    rep_off = det_off.score(frame)
    assert any(f.flagged for f in rep_off.findings
               if f.layer == "statistical"), \
        "control: the batch must flag at nominal alpha"
    det_on = _fit(_detector(experimental_temporal_edetector=True))
    rep_on = det_on.score(frame)
    assert not any(f.flagged for f in rep_on.findings
                   if f.layer == "statistical")
    assert 0.0 < det_on._edetect_sr < det_on._edetect_threshold


def test_switch_off_inert_and_aci_inert_under_edetector():
    rng = np.random.default_rng(2)
    det = _fit(_detector())
    det.score(_frame(rng, 16.0))
    assert det._edetect_sr == 0.0
    both = _fit(_detector(experimental_temporal_edetector=True,
                          experimental_temporal_aci=True))
    both.score(_frame(rng, 16.0))
    assert both._aci_alpha == both.alpha, \
        "the ACI level must neither apply nor update under the e-detector"
