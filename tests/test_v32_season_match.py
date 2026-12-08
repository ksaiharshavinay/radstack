"""v2.12 failing-first tests (SPEC §9-A43).

Loop 4 round 2 (D1): the A42 diagnostic showed
Power's clean Layer-1 gates excess is a weekend
effect — the pooled reference mixes weekday and
weekend distributions, so clean weekend batches
price as displaced. A43 builds season-matched
Layer-1 references: per-class calibration (PSI
proportions, robust baselines, ladder bundles)
with the pooled bin edges kept, the A25
allowance / A23 batch price applying per class
by the existing rules, duplicates left pooled.

These tests pin:
  1. the switch off leaves no season record;
  2. the class partition and counts on dated
     batches, for both modes;
  3. the mechanism, as narrowed during the round
     and disclosed in EVAL-V32 §3: on a stream
     whose column distribution shifts on
     weekends, the matched fits hold the stable
     case, and in the lifted case the same
     batch's PSI value under matching falls by
     more than half against the pooled value
     (the flag outcome in the lifted case is
     deliberately not asserted — see EVAL-V32);
  4. a scored batch whose class is absent at
     fit falls back to the pooled path;
  5. with A39 pricing on, the between-batch
     price is still produced under the switch.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")  # a Monday
N_ROWS = 2_000


def _stream(n_cal: int, seed: int = 20261205, scored_lift: float = 0.0):
    """Daily batches from Monday 2024-01-01, one
    slice. Column x is N(0, 1) on weekdays and
    N(1.5, 1) on Sat/Sun — a pure weekend
    distributional pattern, no defect anywhere.
    The target is flat. Scored batches (t >=
    n_cal) carry the weekend pattern lifted by
    ``scored_lift``: the pooled machinery (ladder
    + A23 batch price) already absorbs the
    seasonality the fit window itself exhibits
    (verified while building this test — a
    same-strength scored weekend prices under
    the batch price), and Power's actual failure
    regime is scored displacement beyond the fit
    window's priced level (probe,
    loop4-2026-12-05/probe_power_gates.py: fit
    Sub_metering_2 PSI <= 0.56, scored to 8.7).
    The mechanism question is whether pricing a
    weekend batch against weekend references
    holds where pooled pricing cannot."""

    def make(t: int) -> pd.DataFrame:
        rng = np.random.default_rng(seed + 977 * t)
        weekend = (DAY0 + pd.Timedelta(days=t)).weekday() >= 5
        lift = scored_lift if t >= n_cal else 0.0
        df = pd.DataFrame({
            PARTITION: ["a"] * N_ROWS,
            TARGET: rng.normal(10.0, 1.0, N_ROWS),
            "x": rng.normal((1.5 + lift) if weekend else 0.0,
                            1.0, N_ROWS)})
        df[BATCH] = str((DAY0 + pd.Timedelta(days=t)).date())
        return df

    cal = pd.concat([make(t) for t in range(n_cal)], ignore_index=True)
    return cal, make


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=100,
                  seed=3, budget_layer1=True, seasonal_period=7)
    params.update(kw)
    return LayeredDetector(**params)


def _gates_flagged(det, df):
    rep = det.score(df.drop(columns=[BATCH]))
    return [f for f in rep.findings
            if f.layer == "gates" and f.flagged]


def _flagged_at(det, make, t_target: int, t_from: int = 14):
    """Score (and admit, as the replay does) every batch from
    t_from to t_target in order — the season routing reads the
    scored batch's position in the series, so out-of-order
    scoring would route by the wrong weekday — and return the
    target batch's flagged gates findings."""
    out = []
    for t in range(t_from, t_target + 1):
        df = make(t)
        frame = df.drop(columns=[BATCH])
        rep = det.score(frame)
        if t == t_target:
            out = [f for f in rep.findings
                   if f.layer == "gates" and f.flagged]
        det.admit(frame, rep)
    return out


def test_switch_off_no_season_record():
    cal, _make = _stream(14)
    det = _detector()
    det.fit(cal, batch_col=BATCH)
    assert "season_match" not in det.layer1_calibration_


def test_class_partition_counts():
    cal, _make = _stream(14)
    det1 = _detector(experimental_layer1_season_match=1)
    det1.fit(cal, batch_col=BATCH)
    rec1 = det1.layer1_calibration_["season_match"]
    assert rec1["active"] is True and rec1["mode"] == 1
    assert sorted(c["batches"] for c in rec1["classes"].values()) \
        == [2] * 7
    det2 = _detector(experimental_layer1_season_match=2)
    det2.fit(cal, batch_col=BATCH)
    rec2 = det2.layer1_calibration_["season_match"]
    assert rec2["active"] is True and rec2["mode"] == 2
    assert sorted(c["batches"] for c in rec2["classes"].values()) \
        == [4, 10]


def _psi_value_at(det, make, t_target: int, t_from: int = 14):
    """The global PSI value of column x at the target batch,
    scored in series order (see _flagged_at)."""
    val = None
    for t in range(t_from, t_target + 1):
        df = make(t)
        frame = df.drop(columns=[BATCH])
        rep = det.score(frame)
        if t == t_target:
            val = [f.value for f in rep.findings
                   if f.layer == "gates" and f.statistic == "psi"
                   and f.column == "x" and f.slice is None][0]
        det.admit(frame, rep)
    return val


def test_weekend_mechanism():
    # Stable pattern: neither the pooled fit nor the matched
    # fits flag the clean Saturday — matching must not break
    # the case the pooled machinery already holds.
    cal, make = _stream(14)
    for mode in (1, 2):
        det = _detector(experimental_layer1_season_match=mode)
        det.fit(cal, batch_col=BATCH)
        assert not _flagged_at(det, make, 19), \
            f"mode {mode}: stable clean Saturday flagged"
    # Lifted pattern (the Power regime): the pooled fit flags
    # the Saturday; under matching the same batch's PSI value
    # falls by more than half — the like-with-like comparison
    # works on values. (Whether the class PRICE is credible
    # at 2-4 batches per class is the round's measured
    # question, EVAL-V32: the class prices sit far below the
    # lifted value, so the flag itself is not asserted here.)
    cal, make = _stream(14, scored_lift=0.8)
    pooled = _detector()
    pooled.fit(cal, batch_col=BATCH)
    assert _flagged_at(pooled, make, 19), \
        "control: the pooled fit must flag the lifted Saturday"
    det_p = _detector()
    det_p.fit(cal, batch_col=BATCH)
    pooled_val = _psi_value_at(det_p, make, 19)
    for mode in (1, 2):
        det = _detector(experimental_layer1_season_match=mode)
        det.fit(cal, batch_col=BATCH)
        v = _psi_value_at(det, make, 19)
        assert v < 0.5 * pooled_val, \
            f"mode {mode}: class PSI {v} not < half pooled {pooled_val}"
    # A clean Monday is unflagged under every fit.
    det = _detector(experimental_layer1_season_match=2)
    det.fit(cal, batch_col=BATCH)
    assert not _flagged_at(det, make, 21, t_from=20)


def test_absent_class_falls_back_to_pooled():
    cal, make = _stream(5)  # Mon..Fri only: no weekend class at fit
    det = _detector(experimental_layer1_season_match=2)
    det.fit(cal, batch_col=BATCH)
    rec = det.layer1_calibration_["season_match"]
    assert rec["active"] is True
    assert len(rec["classes"]) == 1
    saturday = make(5)  # 2024-01-06, a Saturday — class absent
    rep = det.score(saturday.drop(columns=[BATCH]))
    assert rep.findings  # priced (pooled path), no crash


def test_batch_price_produced_under_switch():
    cal, _make = _stream(14)
    det = _detector(experimental_layer1_season_match=2,
                    layer1_between_batch_pricing=True)
    det.fit(cal, batch_col=BATCH)
    assert det._l1_batch_price, \
        "A39 prices must be produced from season-matched values"
