"""v1.4 failing-first tests (SPEC §9-A23).

A22 prices within-batch noise; v1.3's calendar residuals are
between-batch movement against a frozen reference, plus one
rule that sat outside the budget family entirely. Four tests:

(a) Constant-column batch wander: a column constant within a
    slice in most reference batches but far off in one batch
    has pooled robust scale 0. v1.3's exact-change rule fires
    on a scored 1-unit change; v1.4 prices the wander inside
    the median family (the reference batches' own maximum
    change is 18) and holds it, while a change beyond the
    priced range still fires.
(b) Duplicate whole-batch price: ladder windows drawn within
    a batch at the governing rung break duplicate pairs and
    price a deflated rate, while the scored unit is the whole
    batch. v1.3 fires on a clean batch; v1.4's whole-batch
    price holds it, and a materially higher rate fires.
(c) Window-mode true constant (guard, passes on v1.3 too):
    a column constant across the whole pooled reference keeps
    a priced threshold of exactly 0 — any change still fires.
(d) The admission screen keeps the exact-change rule for
    constant columns (A23 item 2's deliberate split): a batch
    score() does not flag for a small constant-column move is
    still rejected by admit(), with gates_fired recorded.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector


def _finding(report, statistic, slice_, column):
    for f in report.findings:
        if f.statistic == statistic and f.slice == slice_ \
                and f.column == column:
            return f
    raise AssertionError(f"no {statistic} finding for {slice_}/{column}")


# ---------------------------------------------------------------- (a)

def _wander_batch(rng: np.random.Generator, sm3_b: float,
                  day: str | None = None) -> pd.DataFrame:
    n_a = n_b = 120
    df = pd.DataFrame({
        "grp": ["a"] * n_a + ["b"] * n_b,
        "y": np.concatenate([rng.normal(100.0, 10.0, n_a),
                             rng.normal(50.0, 8.0, n_b)]),
        "x": rng.normal(0.0, 1.0, n_a + n_b),
        "sm3": np.concatenate([np.full(n_a, 5.0),
                               np.full(n_b, sm3_b)]),
    })
    if day is not None:
        df["day"] = day
    return df


def _wander_detector() -> LayeredDetector:
    rng = np.random.default_rng(11)
    parts = []
    for b in range(10):
        # Slice b's sm3 is 0 in nine batches and 18 in one: the
        # pooled slice scale is 0, the batches themselves wander.
        parts.append(_wander_batch(rng, 18.0 if b == 9 else 0.0,
                                   day=f"2024-01-{b + 1:02d}"))
    det = LayeredDetector(partition_col="grp", target_col="y",
                          window_size=300, n_windows=200,
                          n_budget_windows=200, seed=5,
                          temporal_sim_draws=4000)
    det.fit(pd.concat(parts, ignore_index=True), batch_col="day")
    return det


def test_constant_column_batch_wander_is_priced():
    det = _wander_detector()
    rng = np.random.default_rng(21)
    small = det.score(_wander_batch(rng, 1.0))
    f = _finding(small, "slice_median", "b", "sm3")
    assert not f.flagged, (
        f"1-unit change fired at threshold {f.threshold}: the "
        "reference batches' own wander (max 18) was never priced")
    big = det.score(_wander_batch(np.random.default_rng(22), 200.0))
    f2 = _finding(big, "slice_median", "b", "sm3")
    assert f2.flagged, "a change beyond the priced range must fire"
    assert det.layer1_calibration_["batch_price"]["batches"] == 10


# ---------------------------------------------------------------- (b)

def _dup_batch(rng: np.random.Generator, n_pairs: int,
               day: str | None = None) -> pd.DataFrame:
    n_unique = 180 - n_pairs
    base = pd.DataFrame({
        "grp": rng.choice(["a", "b"], size=n_unique),
        "y": rng.normal(10.0, 2.0, n_unique),
        "x": rng.normal(0.0, 1.0, n_unique),
    })
    copies = base.iloc[rng.choice(n_unique, size=n_pairs,
                                  replace=False)]
    df = pd.concat([base, copies], ignore_index=True)
    df = df.iloc[rng.permutation(len(df))].reset_index(drop=True)
    if day is not None:
        df["day"] = day
    return df


def test_duplicate_rate_priced_on_whole_batches():
    rng = np.random.default_rng(13)
    parts = [_dup_batch(rng, 45, day=f"2024-01-{b + 1:02d}")
             for b in range(10)]
    det = LayeredDetector(partition_col="grp", target_col="y",
                          window_size=200, n_windows=200,
                          n_budget_windows=200, seed=5,
                          temporal_sim_draws=4000)
    det.fit(pd.concat(parts, ignore_index=True), batch_col="day")
    clean = det.score(_dup_batch(np.random.default_rng(31), 45))
    f = _finding(clean, "duplicate_rate", None, None)
    assert not f.flagged, (
        f"clean batch duplicate rate {f.value:.3f} fired over "
        f"baseline {f.baseline:.3f} + excess {f.threshold:.3f}: "
        "the ladder priced within-batch subsamples, which break "
        "duplicate pairs, not the whole batches being scored")
    hot = det.score(_dup_batch(np.random.default_rng(32), 75))
    f2 = _finding(hot, "duplicate_rate", None, None)
    assert f2.flagged, "a materially higher duplicate rate must fire"


# ---------------------------------------------------------------- (c)

def test_window_mode_true_constant_still_exact():
    rng = np.random.default_rng(17)
    n = 4000
    ref = pd.DataFrame({
        "grp": rng.choice(["a", "b"], size=n),
        "y": rng.normal(10.0, 2.0, n),
        "x": rng.normal(0.0, 1.0, n),
        "const": np.full(n, 7.0),
    })
    det = LayeredDetector(partition_col="grp", target_col="y",
                          window_size=1000, n_windows=200,
                          n_budget_windows=200, seed=5)
    det.fit(ref)

    def scored(const_b: float) -> pd.DataFrame:
        m = 500
        return pd.DataFrame({
            "grp": ["a"] * 250 + ["b"] * 250,
            "y": rng.normal(10.0, 2.0, m),
            "x": rng.normal(0.0, 1.0, m),
            "const": np.concatenate([np.full(250, 7.0),
                                     np.full(250, const_b)]),
        })

    same = det.score(scored(7.0))
    assert not _finding(same, "slice_median", "b", "const").flagged
    moved = det.score(scored(8.0))
    f = _finding(moved, "slice_median", "b", "const")
    assert f.flagged and f.threshold == 0.0, (
        "a column constant across the whole reference must keep "
        "the exact-change price of 0 in the budgeted path")


# ---------------------------------------------------------------- (d)

def test_admission_screen_keeps_exact_change_for_constants():
    det = _wander_detector()
    batch = _wander_batch(np.random.default_rng(41), 1.0)
    rep = det.score(batch)
    f = _finding(rep, "slice_median", "b", "sm3")
    assert not f.flagged  # under the v1.4 reporting price (test a)
    admitted = det.admit(batch, rep)
    assert not admitted, (
        "the admission screen must stay stricter than the report "
        "for constant columns: any change rejects")
    assert det.admission_log_[-1]["gates_fired"] is True
