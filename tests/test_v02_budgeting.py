"""v0.2 failing-first tests (SPEC §9-A8/A9).

A8 — Layer-1 family flag budgeting: with ~100 rule checks per frame,
v0.1's fixed thresholds fire on essentially every clean frame (measured
on this fixture's shape: 40/40). Budgeted calibration must hold the
gates' clean any-fire rate near the allocated budget while keeping the
user floors as minima and leaving Layer 2's alpha untouched.

A9 — duplicate baseline: under budgeting the baseline is the window
median (not the 95th percentile) and the excess is calibrated to the
reference's own variability, so a high, variable natural duplicate
rate neither false-fires on clean frames nor swallows a real injection.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector


# ------------------------------------------------------------- fixtures

def make_manycheck(rng: np.random.Generator, n: int = 4_000) -> pd.DataFrame:
    """Four slices (one at 1%), eight numeric columns + target + a
    categorical: ~99 Layer-1 findings per frame — the C6 failure shape."""
    grp = rng.choice(["a", "b", "c", "d"], size=n, p=[0.70, 0.20, 0.09, 0.01])
    data = {"grp": grp}
    for j in range(8):
        data[f"x{j}"] = rng.normal(100 + j, 5.0, n)
    data["y"] = rng.normal(10.0, 1.0, n)
    data["cat"] = rng.choice(["u", "v", "w"], size=n)
    return pd.DataFrame(data)


def make_grid(rng: np.random.Generator, n: int = 4_000) -> pd.DataFrame:
    """TLC-like rows: amounts on coarse rounded grids (150 distinct
    tuples), so exact-row identity has a high natural duplicate rate
    whose window distribution has a genuine spread (median != p95)."""
    grp = rng.choice(["a", "b"], size=n, p=[0.8, 0.2])
    fare = rng.choice([5.0, 7.5, 10.0, 12.5, 15.0, 20.0], size=n)
    tip = rng.choice([0.0, 1.0, 2.0, 3.0, 5.0], size=n)
    dist = rng.choice([0.5, 1.0, 1.5, 2.0, 3.0], size=n)
    return pd.DataFrame({
        "grp": grp, "fare": fare, "tip": tip, "dist": dist,
        "total": fare + tip,
    })


def _gates(report):
    return [f for f in report.findings if f.layer == "gates"]


# ------------------------------------------------------------------ A8

def test_budgeted_gates_hold_clean_budget_on_many_check_stream():
    rng = np.random.default_rng(0)
    det = LayeredDetector(partition_col="grp", target_col="y", alpha=0.01,
                          window_size=2_000, n_windows=200, seed=1)
    det.fit(make_manycheck(rng, n=8_000))
    fires = 0
    n_frames = 40
    for i in range(n_frames):
        rep = det.score(make_manycheck(np.random.default_rng(1_000 + i)))
        fires += any(f.flagged for f in _gates(rep))
    rate = fires / n_frames
    assert rate <= 0.15, f"gates fired on {fires}/{n_frames} clean frames"


def test_calibrated_thresholds_never_below_user_floors():
    # AMENDED for v1.3 (SPEC §9-A22, recorded in EVAL-V13): A22
    # supersedes A8's floor property inside the budgeted path —
    # the held-out Bank D-E movements (PSI 0.168-0.185, median-z
    # 0.42-0.45) lie strictly below the shipped floors, so a
    # budgeted threshold floored at them could never fire on that
    # defect. The floors now bind exactly where they remain the
    # mechanism: the unbudgeted path (asserted here) and the
    # admission screen (A22 correction 1). The duplicate excess
    # keeps its floor in both paths (A22).
    rng = np.random.default_rng(0)
    det = LayeredDetector(partition_col="grp", target_col="y", alpha=0.01,
                          window_size=2_000, n_windows=200, seed=1,
                          psi_threshold=0.25, median_z_threshold=10.0,
                          duplicate_excess=0.005)
    det.fit(make_manycheck(rng, n=8_000))
    rep = det.score(make_manycheck(np.random.default_rng(7)))
    for f in _gates(rep):
        if f.statistic == "duplicate_rate":
            assert f.threshold >= 0.005
    unbudgeted = LayeredDetector(
        partition_col="grp", target_col="y", alpha=0.01,
        window_size=2_000, n_windows=200, seed=1, budget_layer1=False,
        psi_threshold=0.25, median_z_threshold=10.0,
        duplicate_excess=0.005)
    unbudgeted.fit(make_manycheck(np.random.default_rng(0), n=8_000))
    rep2 = unbudgeted.score(make_manycheck(np.random.default_rng(7)))
    for f in _gates(rep2):
        if f.statistic == "psi":
            assert f.threshold >= 0.25
        elif f.statistic == "slice_median":
            assert f.threshold >= 10.0
        elif f.statistic == "duplicate_rate":
            assert f.threshold >= 0.005


def test_calibration_report_records_budgets_and_alpha_split():
    rng = np.random.default_rng(0)
    det = LayeredDetector(partition_col="grp", target_col="y", alpha=0.01,
                          window_size=2_000, n_windows=200, seed=1)
    det.fit(make_manycheck(rng, n=8_000))
    cal = det.layer1_calibration_
    budgets = {fam: info["budget"] for fam, info in cal.items()}
    assert set(budgets) == {"duplicate_rate", "psi", "slice_median"}
    # Layer-1 budgets plus Layer 2's alpha must fit the 2% clean budget;
    # Layer 2's alpha is NOT diluted to subsidise Layer 1.
    assert sum(budgets.values()) <= 0.02 - det.alpha + 1e-12
    assert det.alpha == 0.01


def test_budgeting_disabled_restores_fixed_thresholds():
    rng = np.random.default_rng(0)
    det = LayeredDetector(partition_col="grp", target_col="y", alpha=0.01,
                          window_size=2_000, n_windows=200, seed=1,
                          budget_layer1=False, psi_threshold=0.25)
    det.fit(make_manycheck(rng, n=8_000))
    rep = det.score(make_manycheck(np.random.default_rng(7)))
    psi = [f for f in _gates(rep) if f.statistic == "psi"]
    assert psi and all(f.threshold == 0.25 for f in psi)


# ------------------------------------------------------------------ A9

def test_duplicate_baseline_is_window_median_under_budgeting():
    rng = np.random.default_rng(3)
    det = LayeredDetector(partition_col="grp", target_col="fare",
                          window_size=1_000, n_windows=200, seed=2)
    ref = make_grid(rng, n=8_000)
    det.fit(ref)
    rep = det.score(make_grid(np.random.default_rng(4), n=1_000))
    hits = [f for f in _gates(rep)
            if f.statistic == "duplicate_rate" and f.slice is None]
    assert hits
    # Independent recomputation of the window-median baseline.
    from radstack.stats import frame_from_df
    frame = frame_from_df(ref, "grp")
    rngw = np.random.default_rng(2 + 11)  # detector's baseline rng stream
    rates = []
    for _ in range(200):
        idx = rngw.choice(len(frame), size=1_000, replace=False)
        _, inverse, cnts = np.unique(frame.row_hash[idx],
                                     return_inverse=True, return_counts=True)
        rates.append(float((cnts[inverse] >= 2).mean()))
    assert hits[0].baseline == np.median(rates)


def test_key_based_duplicates_with_variable_natural_rate():
    # Keys collide naturally at a variable rate (time buckets x
    # location, ~66% natural key-duplication within the target slice):
    # the calibrated baseline must neither false-fire on clean frames
    # nor miss a real duplication injection. The injection here is 25%
    # of slice rows copied in-frame: at this saturation a 10% copy
    # moves the within-slice rate by only ~3 sigma of its frame noise
    # (measured during v0.2 development), which no threshold holding a
    # 0.3% family budget can catch at 80% power — the SNR, not the
    # calibration, is the binding constraint there. 25% is ~8 sigma:
    # an unambiguous defect that a correct baseline must catch.
    def make(rng, n=4_000):
        grp = rng.choice(["a", "b"], size=n, p=[0.8, 0.2])
        bucket = rng.integers(0, 60, size=n)          # time buckets
        loc = rng.integers(0, 25, size=n)             # locations
        return pd.DataFrame({
            "grp": grp,
            "fare": rng.choice([5.0, 10.0, 15.0], size=n),
            "bucket": bucket, "loc": loc,
        })

    rng = np.random.default_rng(11)
    det = LayeredDetector(partition_col="grp", target_col="fare",
                          window_size=2_000, n_windows=2_000, seed=5,
                          duplicate_keys=("bucket", "loc"))
    det.fit(make(rng, n=12_000))
    clean_fires = 0
    for i in range(30):
        rep = det.score(make(np.random.default_rng(500 + i), n=2_000))
        hits = [f for f in _gates(rep)
                if f.statistic == "duplicate_rate" and f.slice == "a"]
        clean_fires += bool(hits and hits[0].flagged)
    assert clean_fires <= 1, f"dup rule false-fired on {clean_fires}/30 clean"

    defect_fires = 0
    for i in range(10):
        frame = make(np.random.default_rng(900 + i), n=2_000)
        a_rows = frame[frame["grp"] == "a"]
        dup = a_rows.sample(frac=0.25, random_state=i)
        rep = det.score(pd.concat([frame, dup], ignore_index=True))
        hits = [f for f in _gates(rep)
                if f.statistic == "duplicate_rate" and f.slice == "a"]
        defect_fires += bool(hits and hits[0].flagged)
    assert defect_fires >= 8, f"dup rule caught only {defect_fires}/10 injections"
