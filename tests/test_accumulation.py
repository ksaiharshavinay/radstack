"""Multi-batch accumulation monitor (opt-in, measured 2026-12-15).

Rule shipped exactly as measured in
INSURANCE-MULTIBATCH-ACCUMULATION-2026-12-15.md: per-segment
slice_mean p-values Fisher-combined over batches 1..t, alarm first
t>=2 with combined p <= 0.001, horizon 10 batches.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from radstack import AccumulationMonitor, LayeredDetector, fisher_combined_p
from radstack.types import Finding, ScoreReport


def _report(p_by_seg):
    findings = [
        Finding(layer="statistical", statistic="slice_mean", slice=s,
                column="y", value=0.0, p_value=p, flagged=p <= 0.01)
        for s, p in p_by_seg.items() if p is not None
    ]
    return ScoreReport(findings=findings, n_rows_input=100,
                       n_rows_scored=100)


def _monitor(**kw):
    return AccumulationMonitor(detector=None, **kw)


def test_fisher_exact_values_and_edges():
    assert fisher_combined_p([0.05]) == pytest.approx(0.05)
    assert fisher_combined_p([1.0, 1.0, 1.0]) == 1.0
    want = math.exp(-9.210340371976184) * (1 + 9.210340371976184)
    assert fisher_combined_p([0.01, 0.01]) == pytest.approx(want)
    # p=0 is clipped, not -inf/nan; result is a valid tiny p
    p0 = fisher_combined_p([0.0, 0.0])
    assert 0.0 <= p0 < 1e-20
    with pytest.raises(ValueError):
        fisher_combined_p([])
    with pytest.raises(ValueError):
        fisher_combined_p([1.5])
    with pytest.raises(ValueError):
        fisher_combined_p([float("nan")])


def test_single_batch_never_alarms():
    mon = _monitor()
    r = mon.observe_report(_report({"E": 0.0001, "A": 0.9}))
    assert not r.alarmed
    assert r.batches_seen == 1
    assert r.combined_p["E"] == pytest.approx(0.0001)


def test_clean_sequence_no_alarm():
    mon = _monitor()
    for _ in range(10):
        r = mon.observe_report(_report({"E": 0.5, "A": 0.8}))
    assert not r.alarmed
    assert r.alarm_batch is None
    assert r.crossing_segments == []


def test_sustained_shift_alarms_naming_right_segment():
    mon = _monitor()
    r1 = mon.observe_report(_report({"E": 0.01, "A": 0.9}))
    assert not r1.alarmed
    r2 = mon.observe_report(_report({"E": 0.005, "A": 0.9}))
    assert r2.alarmed
    assert r2.alarm_batch == 2
    assert r2.crossing_segments == ["E"]
    assert r2.combined_p["E"] <= 0.001
    # first alarm latches even if later evidence weakens
    r3 = mon.observe_report(_report({"E": 0.99, "A": 0.9}))
    assert r3.alarmed and r3.alarm_batch == 2
    assert r3.first_alarmed_segments == ["E"]


def test_threshold_and_horizon_config():
    mon = _monitor(threshold=0.05, horizon=3, min_batches=3)
    mon.observe_report(_report({"E": 0.01}))
    r = mon.observe_report(_report({"E": 0.01}))
    assert not r.alarmed  # min_batches=3 not reached
    r = mon.observe_report(_report({"E": 0.01}))
    assert r.alarmed and r.alarm_batch == 3
    with pytest.raises(RuntimeError, match="horizon"):
        mon.observe_report(_report({"E": 0.01}))
    mon.reset()
    assert mon.batches_seen == 0
    r = mon.observe_report(_report({"E": 0.01}))
    assert not r.alarmed and r.batches_seen == 1


def test_invalid_config_rejected():
    with pytest.raises(ValueError):
        _monitor(threshold=0.0)
    with pytest.raises(ValueError):
        _monitor(threshold=1.0)
    with pytest.raises(ValueError):
        _monitor(horizon=1)
    with pytest.raises(ValueError):
        _monitor(min_batches=1)
    with pytest.raises(ValueError):
        _monitor(horizon=3, min_batches=4)


def test_missing_excluded_segment_never_invented():
    mon = _monitor()
    # F excluded by thin-slice guard: no slice_mean finding for it
    mon.observe_report(_report({"E": 0.01, "F": None}))
    r = mon.observe_report(_report({"E": 0.005, "F": None}))
    assert r.crossing_segments == ["E"]
    assert "F" not in r.combined_p
    state = mon.segment_state()
    assert state["E"]["n_observed"] == 2
    # a segment appearing late needs min_batches of its own evidence
    mon2 = _monitor()
    mon2.observe_report(_report({"E": 0.9}))
    r = mon2.observe_report(_report({"E": 0.9, "G": 0.0001}))
    assert not r.alarmed  # G has only 1 observed p-value
    r = mon2.observe_report(_report({"E": 0.9, "G": 0.0001}))
    assert r.alarmed and r.crossing_segments == ["G"]


def test_observe_scores_through_detector_and_off_is_unchanged():
    rng = np.random.default_rng(7)
    n = 6000
    ref = pd.DataFrame({
        "grp": ["a"] * 3000 + ["b"] * 3000,
        "y": rng.normal(10, 2, n),
        "x2": rng.normal(100, 5, n)})
    det = LayeredDetector(partition_col="grp", target_col="y",
                          window_size=1000, n_windows=300,
                          seed=0).fit(ref)
    batch = ref.iloc[:1000].copy()
    plain = det.score(batch)
    mon = AccumulationMonitor(det)
    r = mon.observe(batch)
    # monitor returns the underlying report untouched
    assert [repr(f) for f in r.report.findings] \
        == [repr(f) for f in plain.findings]
    assert r.batches_seen == 1 and not r.alarmed
    assert r.missing_segments == ["b"]  # absent from batch: NaN p
    # sustained shift in slice a alarms within horizon, naming a
    shifted = batch.copy()
    shifted.loc[shifted.grp == "a", "y"] += 3.0
    alarmed_at = None
    for t in range(2, 8):
        r = mon.observe(shifted)
        if r.alarmed:
            alarmed_at = t
            break
    assert alarmed_at is not None
    assert r.first_alarmed_segments == ["a"]


def test_invalid_pvalue_leaves_state_unchanged():
    mon = _monitor()
    mon.observe_report(_report({"E": 0.5}))
    with pytest.raises(ValueError):
        mon.observe_report(_report({"E": 1.5}))
    assert mon.batches_seen == 1
    assert mon.segment_state()["E"]["p_values"] == (0.5,)


def test_only_slice_mean_statistical_findings_accumulate():
    mon = _monitor()
    noise = ScoreReport(findings=[
        Finding(layer="statistical", statistic="slice_volume",
                slice="E", column=None, value=0.0, p_value=0.0001,
                flagged=True),
        Finding(layer="gates", statistic="psi", slice="E",
                column="y", value=9.0, p_value=None, flagged=True),
    ], n_rows_input=100, n_rows_scored=100)
    mon.observe_report(noise)
    r = mon.observe_report(noise)
    assert not r.alarmed and r.combined_p == {}
    assert r.batches_seen == 2  # empty batches use a horizon slot


def test_duplicate_finding_raises_state_unchanged():
    mon = _monitor()
    dup = _report({"E": 0.01})
    dup.findings.append(dup.findings[0])
    with pytest.raises(ValueError, match="duplicate"):
        mon.observe_report(dup)
    assert mon.batches_seen == 0


def test_horizon_refusal_before_scoring_and_remaining():
    class ExplodingDetector:
        _slice_labels = ["E"]
        def score(self, df):
            raise AssertionError("score must not be called")
    mon = AccumulationMonitor(ExplodingDetector(), horizon=2)
    assert mon.remaining == 2 and not mon.exhausted
    mon.observe_report(_report({"E": 0.5}))
    mon.observe_report(_report({"E": 0.5}))
    assert mon.remaining == 0 and mon.exhausted
    with pytest.raises(RuntimeError, match="horizon"):
        mon.observe(object())


def test_fisher_input_hygiene():
    with pytest.raises((TypeError, ValueError)):
        fisher_combined_p("0.05")
    with pytest.raises((TypeError, ValueError)):
        fisher_combined_p(0.05)
    with pytest.raises((TypeError, ValueError)):
        fisher_combined_p([True, 0.5])
