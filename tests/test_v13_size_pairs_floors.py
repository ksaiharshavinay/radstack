"""v1.3 failing-first tests (SPEC §9-A22).

Three held-out failure mechanisms, one test each:

(a) Frame size: Layer-1 budgeted thresholds calibrated at
    window_size rows fire on nearly every clean batch of a
    small-frame stream (Bike: 24 rows/day vs a 200-row window).
    v1.3's size ladder must hold the gates on small frames.
(b) Swap localisation: a marginal-preserving swap displaces two
    slices in opposite directions and per-slice naming picks
    the more-displaced (pool partner) slice. v1.3 must emit a
    flagged swap_pair finding naming BOTH slices; the pair is a
    localisation annotation on an existing detection, so it
    must never create a flag of its own (any_flag is unchanged
    by pair findings, and every pair contains a flagged slice).
(c) Heavy-tail floors: a x1.6 shift of a heavy-tailed column in
    the target slice moves its PSI / median-z far above the
    column's own reference noise but below the shipped fixed
    floors (0.25 / 10) that v1.2 floored its thresholds at.
    v1.3's per-column calibrated floors must name the slice.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector


# ---------------------------------------------------------------- (a)

def _bike_like(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Hourly-bike-shaped rows: three slices with different target
    levels, a couple of weather numerics, ~24 rows per day-batch."""
    grp = rng.choice(["1", "2", "3"], size=n, p=[0.60, 0.25, 0.15])
    base = np.select([grp == "1", grp == "2"], [180.0, 90.0], default=40.0)
    cnt = np.maximum(rng.normal(base, 25.0), 0.0)
    return pd.DataFrame({
        "weathersit": grp,
        "cnt": cnt,
        "temp": rng.normal(0.5, 0.15, n),
        "hum": rng.normal(0.6, 0.2, n),
        "windspeed": rng.normal(0.2, 0.08, n),
    })


def test_small_frame_stream_gates_hold():
    rng = np.random.default_rng(7)
    det = LayeredDetector(partition_col="weathersit", target_col="cnt",
                          alpha=0.01, window_size=200, n_windows=200,
                          n_budget_windows=200, seed=3)
    det.fit(_bike_like(rng, 4_800))
    sizes = det.layer1_calibration_["psi"]["frame_sizes"]
    assert min(sizes) <= 25, f"ladder must reach small frames, got {sizes}"
    fires = 0
    for b in range(30):
        batch = _bike_like(np.random.default_rng(1_000 + b), 24)
        rep = det.score(batch)
        fires += any(f.flagged for f in rep.findings if f.layer == "gates")
    assert fires <= 1, f"gates fired on {fires}/30 clean 24-row batches"


# --------------------------------------------------------------- (a2)

def _day_frame(rng: np.random.Generator, level: float,
               label: str) -> pd.DataFrame:
    """One day-batch of 24 hourly rows whose temp is concentrated
    in a narrow band around the day's level — the Bike calendar
    record's structure (a day occupies 1-3 of the pooled
    reference's 10 PSI bins, so its pooled-reference PSI is
    large whatever the frame size)."""
    n = 24
    grp = rng.choice(["1", "2", "3"], size=n, p=[0.60, 0.25, 0.15])
    base = np.select([grp == "1", grp == "2"], [180.0, 90.0], default=40.0)
    return pd.DataFrame({
        "day": label,
        "weathersit": grp,
        "cnt": np.maximum(rng.normal(base, 25.0), 0.0),
        "temp": rng.normal(level, 0.02, n),
        "hum": rng.normal(0.6, 0.2, n),
    })


def test_temporal_day_batches_gates_hold():
    rng = np.random.default_rng(19)
    cal = pd.concat([_day_frame(rng, lv, f"d{i}")
                     for i, lv in enumerate(np.linspace(0.15, 0.85, 10))],
                    ignore_index=True)
    det = LayeredDetector(partition_col="weathersit", target_col="cnt",
                          alpha=0.01, window_size=200, n_windows=200,
                          n_budget_windows=200, seed=4)
    det.fit(cal, batch_col="day")
    fires = 0
    for b in range(20):
        day = _day_frame(np.random.default_rng(2_000 + b),
                         float(rng.uniform(0.15, 0.85)), f"s{b}")
        rep = det.score(day.drop(columns=["day"]))
        fires += any(f.flagged for f in rep.findings if f.layer == "gates")
    assert fires <= 2, f"gates fired on {fires}/20 clean day-batches"


# ---------------------------------------------------------------- (b)

def _two_slice(rng: np.random.Generator, n: int) -> pd.DataFrame:
    grp = rng.choice(["big", "small"], size=n, p=[0.70, 0.30])
    y = np.where(grp == "big", rng.normal(10.0, 2.0, n),
                 rng.normal(30.0, 2.0, n))
    return pd.DataFrame({"grp": grp, "y": y,
                         "x": rng.normal(0.0, 1.0, n)})


def test_swap_pair_recovery_names_both_slices():
    rng = np.random.default_rng(11)
    det = LayeredDetector(partition_col="grp", target_col="y",
                          alpha=0.01, window_size=2_000, n_windows=200,
                          n_budget_windows=200, seed=5)
    det.fit(_two_slice(rng, 8_000))
    frame = _two_slice(np.random.default_rng(21), 2_000)
    # D-B: permute the target within the {big, small} pool — the
    # marginal is preserved, the two slice means move oppositely,
    # and the smaller slice ("small", the pool partner) moves more.
    perm = np.random.default_rng(31).permutation(len(frame))
    frame["y"] = frame["y"].to_numpy()[perm]
    rep = det.score(frame)
    pairs = [f for f in rep.findings
             if getattr(f, "pair", None) is not None]
    flagged_pairs = [f for f in pairs if f.flagged]
    assert flagged_pairs, "expected a flagged swap_pair finding"
    assert any(set(f.pair) == {"big", "small"} for f in flagged_pairs)
    # Per-slice naming picks the partner (the more-displaced slice):
    assert "small" in rep.flagged_by("statistical")
    # Invariance: pair findings never create a flag — any_flag is
    # exactly what the non-pair findings say, and every pair's
    # anchor is an individually flagged slice.
    assert rep.any_flag == any(
        f.flagged for f in rep.findings if f.statistic != "swap_pair")
    for f in flagged_pairs:
        assert set(f.pair) & rep.flagged_slices


def test_swap_pair_from_gates_when_means_barely_move():
    # Shape-only swap: the two slices share a target mean but not
    # a variance, so a within-pool permutation changes both
    # slices' target distributions (PSI sees it) while their
    # means — and Layer 2's slice_mean tests — barely move. The
    # pair must still be named, from the gates tier (A22 tier 2).
    rng = np.random.default_rng(29)

    def shape_frame(r: np.random.Generator, n: int) -> pd.DataFrame:
        grp = r.choice(["a", "b"], size=n, p=[0.5, 0.5])
        y = np.where(grp == "a", r.normal(10.0, 1.0, n),
                     r.normal(10.0, 4.0, n))
        return pd.DataFrame({"grp": grp, "y": y,
                             "x": r.normal(0.0, 1.0, n)})

    det = LayeredDetector(partition_col="grp", target_col="y",
                          alpha=0.01, window_size=2_000, n_windows=200,
                          n_budget_windows=200, seed=6)
    det.fit(shape_frame(rng, 8_000))
    frame = shape_frame(np.random.default_rng(37), 2_000)
    perm = np.random.default_rng(41).permutation(len(frame))
    frame["y"] = frame["y"].to_numpy()[perm]
    rep = det.score(frame)
    assert any(set(p) == {"a", "b"} for p in rep.flagged_pairs), \
        [(f.statistic, f.slice, f.pair) for f in rep.flagged_findings()]


def test_no_pair_findings_on_clean_frame():
    rng = np.random.default_rng(13)
    det = LayeredDetector(partition_col="grp", target_col="y",
                          alpha=0.01, window_size=2_000, n_windows=200,
                          n_budget_windows=200, seed=5)
    det.fit(_two_slice(rng, 8_000))
    rep = det.score(_two_slice(np.random.default_rng(23), 2_000))
    assert not [f for f in rep.findings
                if getattr(f, "pair", None) is not None and f.flagged]
    assert not rep.flagged_pairs


# ---------------------------------------------------------------- (c)

def _bank_like(rng: np.random.Generator, n: int) -> pd.DataFrame:
    grp = rng.choice(["tc", "o1", "o2"], size=n, p=[0.25, 0.40, 0.35])
    bal = rng.lognormal(mean=6.0, sigma=1.2, size=n)  # heavy right tail
    return pd.DataFrame({
        "job": grp,
        "duration": rng.normal(250.0, 100.0, n),
        "balance": bal,
        "age": rng.normal(40.0, 10.0, n),
    })


def test_heavy_tail_column_floor_is_per_column():
    rng = np.random.default_rng(17)
    det = LayeredDetector(partition_col="job", target_col="duration",
                          alpha=0.01, window_size=2_000, n_windows=200,
                          n_budget_windows=200, seed=9)
    det.fit(_bank_like(rng, 20_000))
    # Clean frames must not fire the balance gates for slice "tc".
    for r in range(5):
        rep = det.score(_bank_like(np.random.default_rng(500 + r), 2_000))
        bad = [f for f in rep.findings if f.layer == "gates" and f.flagged
               and f.slice == "tc" and f.column == "balance"]
        assert not bad, f"clean replicate {r} fired: {bad}"
    # D-E analog: balance x1.6 inside the target slice only. The
    # movement is large for this column (PSI and median-z rise by
    # an order of magnitude over their reference noise) but sits
    # below v1.2's fixed floors (PSI 0.25, median-z 10).
    frame = _bank_like(np.random.default_rng(600), 2_000)
    frame.loc[frame["job"] == "tc", "balance"] *= 1.6
    rep = det.score(frame)
    hits = [f for f in rep.findings if f.layer == "gates" and f.flagged
            and f.slice == "tc" and f.column == "balance"
            and f.statistic in ("psi", "slice_median")]
    assert hits, ("gates must name slice 'tc' / column 'balance' on a "
                  "heavy-tailed shift below the old fixed floors")
