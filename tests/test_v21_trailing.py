"""v2.1 (SPEC §9-A32): trailing Layer-1 reference and
the drift ledger.

Committed in A32 / C-V21-5. On v2.0 code there is no
layer1_trailing_batches parameter and no ledger.
Pinned here: the window initialises to the
calibration batches (the first scored batch's PSI
findings are identical to trailing-off); the window
slides and caps at W; an admitted shifted batch
lowers a repeat batch's trailing PSI while its
frozen PSI (the ledger) stays high, and the ledger
never flags; window mode shows no tracking and no
ledger.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(t: int, shift: float = 0.0, seed: int = 20261207):
    rng = np.random.default_rng(seed + 104729 * t)
    half = N_ROWS // 2
    df = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(10.0 + shift, 1.0, half),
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


def _psi_values(rep):
    return {(f.slice, f.column): f.value for f in rep.findings
            if f.statistic == "psi"}


def test_first_batch_psi_identical_to_trailing_off():
    on = _fit(_detector(layer1_trailing_batches=28))
    off = _fit(_detector(layer1_trailing_batches=0))
    frame = _make(15).drop(columns=[BATCH])
    a, b = _psi_values(on.score(frame)), _psi_values(off.score(frame))
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) < 1e-9, (
            f"first-batch PSI differs under tracking at {k}: "
            f"{a[k]} vs {b[k]} — the window must initialise "
            f"to the calibration batches")
    assert off.score(frame).drift_ledger == []
    assert on.score(frame).drift_ledger, (
        "tracking is on but the report carries no ledger")


def test_window_slides_and_caps():
    det = _fit(_detector(layer1_trailing_batches=4))
    assert len(det._trailing_counts) == 4  # last 4 of 15 cal
    for t in range(15, 22):
        frame = _make(t).drop(columns=[BATCH])
        det.admit(frame, det.score(frame))
    assert len(det._trailing_counts) == 4
    assert len(det._trailing_medians) == 4


def _make_tail(t: int, frac: float = 0.05, delta: float = 40.0):
    """A tail shift on the non-target column: 5% of
    rows moved far out. PSI registers it (frozen PSI
    above the budgeted threshold) while the medians
    barely move, so batches pass the admission
    screens often enough to feed the window — the
    Bike `casual` geometry (a composition column
    whose gate fires while batches are admitted)."""
    df = _make(t)
    rng = np.random.default_rng(999 + t)
    mask = rng.random(len(df)) < frac
    df.loc[mask, "x2"] = df.loc[mask, "x2"] + delta
    return df


def test_admitted_shift_lowers_trailing_not_frozen():
    det = _fit(_detector(layer1_trailing_batches=28))
    shifted = _make_tail(15).drop(columns=[BATCH])
    rep1 = det.score(shifted)
    led1 = {e["column"]: e for e in rep1.drift_ledger}
    assert led1["x2"]["level"] >= 1, (
        f"the shifted batch does not register on the "
        f"ledger: {led1}")
    admitted = 0
    for t in range(15, 25):
        f = _make_tail(t).drop(columns=[BATCH])
        admitted += bool(det.admit(f, det.score(f)))
    assert admitted >= 4, (
        f"only {admitted}/10 shifted batches admitted — "
        f"the construction does not exercise the window")
    rep2 = det.score(_make_tail(25).drop(columns=[BATCH]))
    psi_trail = _psi_values(rep2)[(None, "x2")]
    led2 = {e["column"]: e for e in rep2.drift_ledger}
    assert psi_trail < led2["x2"]["psi"], (
        f"trailing PSI ({psi_trail}) did not fall below "
        f"the frozen PSI ({led2['x2']['psi']}) after "
        f"the window absorbed the shifted batches")
    assert led2["x2"]["level"] >= 1


def test_ledger_never_flags():
    det = _fit(_detector(layer1_trailing_batches=28))
    for t in range(15, 25):
        f = _make_tail(t).drop(columns=[BATCH])
        det.admit(f, det.score(f))
    rep = det.score(_make_tail(25).drop(columns=[BATCH]))
    psi_findings = [f for f in rep.findings
                    if f.statistic == "psi"
                    and f.column == "x2" and f.slice is None]
    assert psi_findings and not psi_findings[0].flagged, (
        "the trailing gate flagged a batch its own "
        "window absorbed — or the ledger leaked into "
        "the findings")
    assert {e["column"] for e in rep.drift_ledger}  # present


def test_shipped_default_is_trailing_off():
    # The A32 ship rule's disposition: the trailing
    # reference is opt-in (EVAL-V21).
    det = LayeredDetector(partition_col=PARTITION,
                          target_col=TARGET)
    assert det.layer1_trailing_batches == 0


def test_ledger_events_record_onset_and_transitions():
    det = _fit(_detector(layer1_trailing_batches=28))
    rep = det.score(_make_tail(15).drop(columns=[BATCH]))
    onset = [e for e in det.ledger_events_
             if e["column"] == "x2"]
    assert onset and onset[0]["from_level"] is None \
        and onset[0]["to_level"] >= 1, (
        f"a first scored batch already displaced must "
        f"record an onset event: {det.ledger_events_}")
    assert rep.drift_ledger  # levels are on the report


def test_window_mode_has_no_tracking_or_ledger():
    det = _detector(layer1_trailing_batches=28)
    cal = pd.concat([_make(t) for t in range(15)],
                    ignore_index=True).drop(columns=[BATCH])
    det.fit(cal)
    rep = det.score(_make(15).drop(columns=[BATCH]))
    assert rep.drift_ledger == []
    assert det._trailing_counts is None


def test_trailing_median_scale_is_row_level():
    # Regression pin for the first build's bug: the
    # trailing median scale must be a row-level scale.
    # With a scale computed over per-batch medians,
    # ordinary clean batches flag slice_median gates
    # constantly (the v2.1 battery's first run: TLC
    # demo clean gates 1.000).
    det = _fit(_detector(layer1_trailing_batches=28))
    for t in range(15, 18):
        frame = _make(t).drop(columns=[BATCH])
        det.admit(frame, det.score(frame))
    rep = det.score(_make(18).drop(columns=[BATCH]))
    flagged = [f for f in rep.findings
               if f.statistic == "slice_median" and f.flagged]
    assert not flagged, (
        f"clean batches flag median gates under the "
        f"trailing baseline: {flagged[:2]}")
