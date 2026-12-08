"""v0.3 failing-first tests (SPEC §9-A11).

The v0.2 failure, as corrected by the 2026-12-02 diagnostics
(eval/diag_l2_anyslice.py, eval/diag_l2_rolling.py,
eval/diag_l2_admission.py): Layer 2's any-slice clean rate is fine
under a frozen detector (0.000 on TLC/KDD) and fine for the first
block of a rolling stream, then inflates to 0.20-0.44 after rolling
recalibration. The statistics that fire are slice means carried by a
handful of rare rows (TLC payment types 2/3/4 have 1-5 nonzero-tip
rows per half). Uniform buffer eviction random-walks that rare-row
stock down; the recalibrated window null collapses toward a point
mass (TLC slice '3' window sd 0.0049 -> 0.00003); ordinary frames
carrying a rare row then sit at the conformal p-floor, and because
flagged frames are not admitted, the collapse sustains itself.

These tests reproduce the mechanism through the public API:
  1. eviction drain: admit a long stream of frames that happen to
     carry no rare rows (the buffer's rare-row stock drains by
     uniform eviction), then probe with ordinary frames that do
     carry one. v0.2 flags the probes' rare slice; v0.3 must not.
  2. support floor: a slice whose target is constant in the
     reference has a degenerate (atom = 1) window distribution —
     it must be excluded from the Layer-2 family, not silently
     tested at the p-floor.
  3. the family model (kappa, anchored scales, centre sigmas,
     eligibility) is recorded in layer2_calibration_.
  4. guard: on an exchangeable many-slice stream the family-wise
     rate stays small (this one may pass on v0.2 too — BH controls
     the any-rate when p-values are valid; it guards the redesign).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET = "grp", "y"


def _rare_population(rng: np.random.Generator, n_rare: int,
                     rare_value: float, n: int = 6_000,
                     share_r: float = 0.05) -> pd.DataFrame:
    """Slices 'a' (well-behaved target) and 'r', whose target is 0
    except for exactly ``n_rare`` rows carrying ``rare_value`` — the
    TLC payment-type-3 regime, where a slice mean is carried by a
    handful of rows."""
    n_r = int(round(n * share_r))
    grp = np.array(["r"] * n_r + ["a"] * (n - n_r))
    y = np.concatenate([np.zeros(n_r), rng.normal(4.0, 1.0, n - n_r)])
    if n_rare:
        idx = rng.choice(n_r, size=n_rare, replace=False)
        y[idx] = rare_value
    return pd.DataFrame({PARTITION: grp, TARGET: y,
                         "x2": rng.normal(100.0, 5.0, n)})


def _stat_flags(report, slice_: str | None = None) -> list:
    return [f for f in report.findings
            if f.layer == "statistical" and f.flagged
            and (slice_ is None or f.slice == slice_)]


# ------------------------------------------------------- 1. the drain

def test_rolling_drain_does_not_collapse_rare_slice_null():
    rng = np.random.default_rng(20261202)
    reference = _rare_population(rng, n_rare=4, rare_value=6.0)
    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=1_000, n_windows=400,
                          seed=3, recalibrate_every=5)
    det.fit(reference)

    # Sanity: before any drain, an ordinary frame carrying one rare
    # row is not a Layer-2 event in either version.
    probe = _rare_population(np.random.default_rng(50), n_rare=1,
                             rare_value=6.0, n=1_000)
    assert not _stat_flags(det.score(probe), "r")

    # Drain: 40 admitted frames carrying no rare rows. Each update
    # evicts uniformly (retention 6/7), so the buffer's original
    # rare rows survive with probability (6/7)^40 ~ 0.002 each.
    for i in range(40):
        frame = _rare_population(np.random.default_rng(1_000 + i),
                                 n_rare=0, rare_value=6.0, n=1_000)
        rep = det.score(frame)
        if not rep.any_flag:
            det.update(frame)

    # Probes: ordinary frames carrying exactly one rare row — the
    # frames that fired at the p-floor in the traced TLC stream.
    fires = 0
    probes = 12
    for i in range(probes):
        frame = _rare_population(np.random.default_rng(5_000 + i),
                                 n_rare=1, rare_value=6.0, n=1_000)
        fires += bool(_stat_flags(det.score(frame), "r"))
    assert fires <= 1, (
        f"rare-slice mean flagged on {fires}/{probes} ordinary probes "
        "after the eviction drain — the recalibrated null collapsed")


# ------------------------------------------------- 2. support floors

def test_constant_slice_is_excluded_from_layer2_family():
    rng = np.random.default_rng(8)
    n = 3_000
    grp = np.array(["a"] * 1_000 + ["b"] * 1_000 + ["c"] * 1_000)
    y = np.concatenate([rng.normal(10.0, 1.0, 1_000),
                        rng.normal(20.0, 1.0, 1_000),
                        np.full(1_000, 7.0)])  # slice c: constant target
    ref = pd.DataFrame({PARTITION: grp, TARGET: y,
                        "x2": rng.normal(0.0, 1.0, n)})
    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=500, n_windows=2_000,
                          seed=9)
    det.fit(ref)
    frame = ref.copy()
    frame.loc[frame[PARTITION] == "c", TARGET] = 7.3  # small real shift
    rep = det.score(frame)
    stat_c = [f for f in rep.findings
              if f.layer == "statistical" and f.slice == "c"
              and f.statistic == "slice_mean"]
    assert not stat_c, (
        "a statistic with a degenerate (atom = 1) calibration "
        "distribution must be reported as not monitored, not tested")
    assert "c" not in rep.flagged_by("statistical")
    # The healthy slices are still monitored.
    assert any(f.layer == "statistical" and f.slice == "a"
               for f in rep.findings)


# --------------------------------------------- 3. family model record

def test_layer2_calibration_record_exposes_family_model():
    rng = np.random.default_rng(8)
    ref = _rare_population(rng, n_rare=4, rare_value=6.0)
    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=1_000, n_windows=400,
                          seed=3)
    det.fit(ref)
    det.score(_rare_population(np.random.default_rng(1), n_rare=0,
                               rare_value=6.0, n=1_000))
    cal = det.layer2_calibration_
    assert cal["centre_kappa"] == 2.0
    assert cal["family_size"] >= 2
    for key, info in cal["statistics"].items():
        assert {"eligible", "scale", "sigma_centre", "slice_rows"} \
            <= set(info), key
        if info["eligible"]:
            assert info["scale"] > 0 and info["sigma_centre"] >= 0


# ------------------------------------------ 4. many-slice clean guard

def test_familywise_rate_small_on_exchangeable_many_slice_stream():
    rng = np.random.default_rng(17)
    slices = ["s1", "s2", "s3", "s4", "s5", "s6"]
    shares = [0.40, 0.25, 0.15, 0.10, 0.06, 0.04]

    def make(r: np.random.Generator, n: int = 2_000) -> pd.DataFrame:
        grp = r.choice(slices, size=n, p=shares)
        return pd.DataFrame({PARTITION: grp,
                             TARGET: r.normal(10.0, 2.0, n),
                             "x2": r.normal(0.0, 1.0, n)})

    det = LayeredDetector(partition_col=PARTITION, target_col=TARGET,
                          alpha=0.01, window_size=1_000, n_windows=1_000,
                          seed=5)
    det.fit(make(rng, n=12_000))
    fires = 0
    n_frames = 60
    for i in range(n_frames):
        rep = det.score(make(np.random.default_rng(700 + i)))
        fires += bool(_stat_flags(rep))
    assert fires <= 6, f"any-slice fired on {fires}/{n_frames} clean frames"
