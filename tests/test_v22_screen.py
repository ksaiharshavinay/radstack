"""v2.2 (SPEC §9-A33): deciding-finding attribution
and the budgeted admission screen.

Committed in A33 / C-V22-1 (and the multiplier's
rule). On v2.1 code: admission log entries carry no
gate_violations, and there is no screen multiplier.
Pinned here: a gates rejection records the deciding
findings with value, floor and budgeted threshold;
a non-gates rejection records none; the multiplier
rule (violation only above max(floor, m x budgeted))
holds per finding; the shipped default is off.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector
from radstack.types import Finding

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(t: int, seed: int = 20261208):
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
                  seed=3, recalibrate_every=5)
    params.update(kw)
    return LayeredDetector(**params)


def _fit(det, n_cal=15):
    cal = pd.concat([_make(t) for t in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def test_gates_rejection_records_deciding_findings():
    det = _fit(_detector())
    frame = _make(15).drop(columns=[BATCH])
    mask = frame[PARTITION] == "a"
    frame.loc[mask, "x2"] = frame.loc[mask, "x2"] + 60.0
    rep = det.score(frame)
    assert det.admit(frame, rep) is False
    entry = det.admission_log_[-1]
    assert entry["gates_fired"]
    viols = entry.get("gate_violations")
    assert viols, f"no gate_violations recorded: {entry}"
    psi = [v for v in viols if v["statistic"] == "psi"
           and v["column"] == "x2"]
    assert psi, f"the x2 PSI violation is not attributed: {viols}"
    v = psi[0]
    assert v["floor"] == det.psi_threshold
    assert v["value"] > v["floor"]
    assert v["budgeted"] is not None and v["budgeted"] > 0


def test_non_gates_rejection_records_no_violations():
    det = _fit(_detector(admission_probation_batches=3,
                         probation_flag_gated=False))
    frame = _make(15).drop(columns=[BATCH])
    rep = det.score(frame)
    assert det.admit(frame, rep) is False  # probation
    entry = det.admission_log_[-1]
    assert not entry["gates_fired"]
    assert "gate_violations" not in entry


def test_multiplier_rule_per_finding():
    det = _fit(_detector(
        experimental_screen_budget_multiplier=2.0))
    f = Finding(layer="gates", statistic="psi", slice=None,
                column="c", value=3.0, threshold=4.0)
    violated, floor, budgeted, rule = det._admission_gate_check(f)
    assert floor == det.psi_threshold and budgeted == 4.0
    assert rule == "max(floor, m*budgeted)"
    assert not violated, (
        "value 3.0 is above the floor but below "
        "2 x budgeted (8.0) — the multiplier must clear it")
    f2 = Finding(layer="gates", statistic="psi", slice=None,
                 column="c", value=9.0, threshold=4.0)
    assert det._admission_gate_check(f2)[0], (
        "value 9.0 exceeds 2 x budgeted — must violate")
    det_off = _fit(_detector())
    v_off = det_off._admission_gate_check(f)
    assert v_off[0] and v_off[3] == "floor", (
        "with the multiplier off, value 3.0 > floor "
        "must violate under the floor rule (the A22 screen)")


def test_multiplier_below_one_is_rejected():
    import pytest
    with pytest.raises(ValueError):
        _detector(experimental_screen_budget_multiplier=0.5)


def test_gate_violations_recorded_with_multiplier_on():
    # Through admit() and the log, not only the check:
    # the +60 x2 shift still violates at m=2 (its PSI
    # dwarfs 2 x budgeted), and the log records the
    # deciding findings under the multiplier rule.
    frame = _make(15).drop(columns=[BATCH])
    mask = frame[PARTITION] == "a"
    frame.loc[mask, "x2"] = frame.loc[mask, "x2"] + 60.0
    det_on = _fit(_detector(
        experimental_screen_budget_multiplier=2.0))
    rep = det_on.score(frame)
    assert det_on.admit(frame, rep) is False
    entry = det_on.admission_log_[-1]
    viols = entry.get("gate_violations")
    assert viols, f"no violations recorded at m=2: {entry}"
    for v in viols:
        assert set(v) >= {"statistic", "slice", "column",
                          "value", "floor", "budgeted", "rule"}
        assert v["rule"] in ("floor", "max(floor, m*budgeted)",
                             "exact_change", "budgeted_excess",
                             "flag")
    assert any(v["rule"] == "max(floor, m*budgeted)"
               for v in viols), (
        f"no violation was judged under the multiplier "
        f"rule: {viols}")


def test_constant_and_duplicate_records():
    # Direct checks of the remaining rule vocabulary.
    cal = pd.concat([_make(t) for t in range(15)],
                    ignore_index=True)
    cal["c0"] = 7.0  # a constant column
    det = _detector()
    det.fit(cal, batch_col=BATCH)
    f_const = Finding(layer="gates", statistic="slice_median",
                      slice="a", column="c0", value=0.5,
                      threshold=0.25, flagged=True)
    v = det._admission_gate_check(f_const)
    assert v[0] and v[1] == 0.0 and v[3] == "exact_change", v
    f_dup = Finding(layer="gates", statistic="duplicate_rate",
                    slice=None, column=None, value=0.4,
                    threshold=0.3, flagged=True)
    v2 = det._admission_gate_check(f_dup)
    assert v2[0] and v2[1] == v2[2] == 0.3 \
        and v2[3] == "budgeted_excess", v2
    f_med = Finding(layer="gates", statistic="slice_median",
                    slice="a", column="x2", value=30.0,
                    threshold=4.0, flagged=True)
    det_m = _fit(_detector(
        experimental_screen_budget_multiplier=2.0))
    v3 = det_m._admission_gate_check(f_med)
    assert v3[0] and v3[3] == "max(floor, m*budgeted)", v3


def test_forced_entry_carries_gate_violations():
    det = _fit(_detector(admission_max_gap=1))
    frame = _make(15).drop(columns=[BATCH])
    doubled = pd.concat([frame, frame], ignore_index=True)
    rep = det.score(doubled)
    assert det.admit(doubled, rep) is False  # dup gate
    frame2 = _make(16).drop(columns=[BATCH])
    doubled2 = pd.concat([frame2, frame2], ignore_index=True)
    rep2 = det.score(doubled2)
    admitted = det.admit(doubled2, rep2)
    entry = det.admission_log_[-1]
    assert admitted and entry.get("forced"), entry
    assert entry.get("gate_violations"), (
        f"a forced admission over a failing gate screen "
        f"must carry its deciding findings: {entry}")


def test_shipped_default_is_multiplier_off():
    det = LayeredDetector(partition_col=PARTITION,
                          target_col=TARGET)
    assert det.experimental_screen_budget_multiplier is None
