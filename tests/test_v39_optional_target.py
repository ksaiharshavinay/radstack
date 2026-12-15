"""Optional monitored column (target_col=None): auto-monitor all
eligible numeric columns per slice. Failing-first, 2026-12-15."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radstack import AccumulationMonitor, LayeredDetector
from radstack.types import Finding, ScoreReport
from conftest import make_frame


def _auto(**kw):
    params = dict(partition_col="grp", alpha=0.01, window_size=500,
                  n_windows=500, seed=7)
    params.update(kw)
    return LayeredDetector(**params)


def test_no_target_fit_score_names_slice_and_column(reference):
    det = _auto().fit(reference)
    assert set(det.monitored_columns_) == {"y", "x2", "zeros"}
    rng = np.random.default_rng(999)
    fr = make_frame(rng, n=500)
    # break secondary column x2 in slice b only
    fr.loc[fr.grp == "b", "x2"] += 40.0
    rep = det.score(fr)
    flagged = {(f.slice, f.column) for f in rep.findings
               if f.layer == "statistical"
               and f.statistic == "slice_mean" and f.flagged}
    assert ("b", "x2") in flagged
    assert ("b", "x2") in rep.flagged_slice_columns


def test_no_target_clean_quiet(reference, clean_frame):
    det = _auto().fit(reference)
    rep = det.score(clean_frame)
    stat_flagged = [f for f in rep.findings
                    if f.layer == "statistical" and f.flagged]
    assert stat_flagged == []


def test_single_numeric_column_equivalence():
    rng = np.random.default_rng(42)
    ref = make_frame(rng, n=4000)[["grp", "y", "cat"]]
    fr = make_frame(np.random.default_rng(123), n=500)[["grp", "y", "cat"]]
    auto = _auto().fit(ref)
    named = LayeredDetector(partition_col="grp", target_col="y",
                            alpha=0.01, window_size=500,
                            n_windows=500, seed=7).fit(ref)
    ra, rn = auto.score(fr), named.score(fr)
    fa = [(f.layer, f.statistic, f.slice, f.column, f.value,
           f.p_value, f.flagged) for f in ra.findings]
    fn = [(f.layer, f.statistic, f.slice, f.column, f.value,
           f.p_value, f.flagged) for f in rn.findings]
    assert fa == fn


def test_eligibility_exclusions_recorded():
    rng = np.random.default_rng(1)
    n = 4000
    df = pd.DataFrame({
        "grp": ["a", "b"] * (n // 2),
        "y": rng.normal(10, 1, n),
        "policy_id": np.arange(n, dtype=float),
        "const": np.full(n, 3.0),
        "mostly_missing": np.where(rng.random(n) < 0.9, np.nan,
                                   rng.normal(0, 1, n)),
        "amount": rng.gamma(2.0, 100.0, n),  # continuous, near-unique
        "cat": rng.choice(["u", "v"], n),
    })
    det = _auto().fit(df)
    assert "y" in det.monitored_columns_
    assert "amount" in det.monitored_columns_
    assert det.excluded_columns_["policy_id"]
    assert det.excluded_columns_["const"]
    assert det.excluded_columns_["mostly_missing"]
    assert "cat" not in det.monitored_columns_


def test_no_eligible_columns_raises():
    df = pd.DataFrame({"grp": ["a", "b"] * 500,
                       "cat": ["u", "v"] * 500})
    with pytest.raises(ValueError, match="no eligible"):
        _auto().fit(df)


def test_monitor_exclude_overrides(reference):
    det = _auto(monitor_cols=("x2",)).fit(reference)
    assert det.monitored_columns_ == ["x2"]
    det2 = _auto(exclude_cols=("x2", "zeros")).fit(reference)
    assert det2.monitored_columns_ == ["y"]
    with pytest.raises(ValueError):
        _auto(monitor_cols=("x2",), exclude_cols=("y",))
    with pytest.raises(ValueError):
        LayeredDetector(partition_col="grp", target_col="y",
                        monitor_cols=("x2",))


def test_auto_guard_defaults_and_winsorise_count_like():
    rng = np.random.default_rng(2)
    n = 20000
    df = pd.DataFrame({
        "grp": rng.choice(list("ABCDEF"), n,
                          p=[.3, .25, .2, .12, .1, .03]),
        "claims": (rng.random(n) < 0.05).astype(float)
        + (rng.random(n) < 0.005).astype(float),
        "density": rng.gamma(1.5, 500.0, n),
    })
    det = LayeredDetector(partition_col="grp", window_size=10000,
                          n_windows=300, seed=3).fit(df)
    rec = det.layer2_calibration_
    assert rec["guard_defaults"]["l2_min_cal_events"] == 30
    # count-like claims never clipped; heavy-tail density clipped
    assert rec["slice_mean_clips"]["claims"] is None
    assert rec["slice_mean_clips"]["density"] is not None


def test_temporal_and_admit_rejected_in_auto(reference):
    fr = reference.copy()
    fr["day"] = "2026-12-01"
    with pytest.raises(ValueError, match="batch_col"):
        _auto().fit(fr, batch_col="day")
    det = _auto().fit(reference)
    rep = det.score(reference.head(500))
    with pytest.raises(NotImplementedError, match="admit"):
        det.admit(reference.head(500), rep)


def test_missing_monitored_column_warns(reference):
    det = _auto().fit(reference)
    fr = make_frame(np.random.default_rng(5), n=500).drop(
        columns=["x2"])
    rep = det.score(fr)
    assert any("x2" in w and "absent" in w for w in rep.warnings)


def _report_multi(pairs):
    findings = [Finding(layer="statistical", statistic="slice_mean",
                        slice=s, column=c, value=0.0, p_value=p,
                        flagged=p <= 0.01)
                for (s, c), p in pairs.items()]
    return ScoreReport(findings=findings, n_rows_input=100,
                       n_rows_scored=100)


def test_accumulation_slice_column_keys():
    mon = AccumulationMonitor(detector=None, key_kind="slice_column")
    r1 = mon.observe_report(_report_multi(
        {("E", "ClaimNb"): 0.01, ("E", "Exposure"): 0.9,
         ("A", "ClaimNb"): 0.9}))
    assert not r1.alarmed and r1.key_kind == "slice_column"
    r2 = mon.observe_report(_report_multi(
        {("E", "ClaimNb"): 0.005, ("E", "Exposure"): 0.9,
         ("A", "ClaimNb"): 0.9}))
    assert r2.alarmed
    assert r2.first_alarmed_segments == [("E", "ClaimNb")]
    assert r2.combined_p[("E", "ClaimNb")] <= 0.001


def test_accumulation_auto_detector_keys(reference):
    det = _auto().fit(reference)
    mon = AccumulationMonitor(det)
    assert mon.key_kind == "slice_column"
    fr = make_frame(np.random.default_rng(999), n=500)
    fr.loc[fr.grp == "b", "x2"] += 40.0
    mon.observe(fr)
    r = mon.observe(fr)
    assert r.alarmed
    assert ("b", "x2") in r.first_alarmed_segments


def test_target_given_still_requires_numeric(reference):
    with pytest.raises(ValueError, match="must be numeric"):
        LayeredDetector(partition_col="grp",
                        target_col="cat").fit(reference)


def test_positional_target_given_call_unchanged():
    # v2.25 added monitor_cols/exclude_cols at the END of the
    # signature: positional alpha must keep its meaning.
    det = LayeredDetector("grp", "y", 0.05)
    assert det.alpha == 0.05
    det2 = LayeredDetector("grp", None, 0.05)
    assert det2.alpha == 0.05


def test_all_nan_monitored_column_warns(reference):
    det = _auto().fit(reference)
    fr = make_frame(np.random.default_rng(5), n=500)
    fr["x2"] = np.nan
    rep = det.score(fr)
    assert any("x2" in w and "no finite" in w for w in rep.warnings)


def test_all_nan_slice_column_warns(reference):
    det = _auto().fit(reference)
    fr = make_frame(np.random.default_rng(5), n=500)
    fr.loc[fr.grp == "b", "x2"] = np.nan
    rep = det.score(fr)
    assert any("no finite" in w and "x2" in w for w in rep.warnings)


def test_monitor_cols_records_unselected_as_excluded(reference):
    det = _auto(monitor_cols=["y"]).fit(reference)
    assert det.monitored_columns_ == ["y"]
    assert det.excluded_columns_["x2"] == "not in monitor_cols"


def test_accumulation_default_rejects_multi_column_report():
    mon = AccumulationMonitor(detector=None)
    with pytest.raises(ValueError, match="key_kind='slice_column'"):
        mon.observe_report(_report_multi(
            {("E", "ClaimNb"): 0.01, ("E", "Exposure"): 0.9}))
