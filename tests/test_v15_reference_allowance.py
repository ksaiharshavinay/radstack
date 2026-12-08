"""v1.5 (SPEC §9-A25): the PSI reference-uncertainty allowance.

Failing-first geometry, committed in A25 / C-V15-1: 24 discrete
channels, two slices, a calibration sample of 761 rows, scored
frames of 456 rows drawn independently from the SAME
population. The v1.4 ladder prices only within-sample
fluctuation, so clean frames fire PSI far above the family's
budget (the SECOM held-out failure, F-H2-1, at 0.240); with
the allowance the clean PSI family rate must sit at its
budget. A genuinely shifted channel must still fire.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

SEED = 20261202
N_CHANNELS = 24
N_BINS = 10


def _population(rng):
    """Per-channel bin probabilities for two slices. Slice "b"
    is a mildly perturbed copy of slice "a" per channel, so
    per-slice PSI keys exist with their own references."""
    probs = {}
    for j in range(N_CHANNELS):
        base = rng.dirichlet(np.full(N_BINS, 0.7))
        pert = base * np.exp(rng.normal(0, 0.3, N_BINS))
        probs[j] = {"a": base, "b": pert / pert.sum()}
    return probs


def _draw(rng, probs, n, slice_b_share=0.07):
    slices = np.where(rng.random(n) < slice_b_share, "b", "a")
    data = {"grp": slices}
    for j in range(N_CHANNELS):
        vals = np.empty(n)
        for s in ("a", "b"):
            mask = slices == s
            vals[mask] = rng.choice(N_BINS, size=int(mask.sum()),
                                    p=probs[j][s])
        data[f"c{j}"] = vals
    return pd.DataFrame(data)


def _detector(cal):
    return LayeredDetector(partition_col="grp", target_col="c0",
                           alpha=0.01, window_size=456, n_windows=2000,
                           seed=SEED, recalibrate_every=25,
                           n_budget_windows=500).fit(cal)


def test_psi_clean_family_rate_within_budget():
    # Strengthened during the round-1 review pass (EGM M1):
    # the amendment's subject is reference variance, so the
    # calibration is redrawn per replicate (3 calibrations x
    # 20 frames) instead of scoring 60 frames against one
    # reference. The bound is unchanged: pooled rate <= 0.05,
    # and no single calibration above 0.10.
    rng = np.random.default_rng(SEED)
    probs = _population(rng)
    total_fires = 0
    total_frames = 0
    for rep in range(3):
        cal = _draw(rng, probs, 761)
        det = LayeredDetector(partition_col="grp", target_col="c0",
                              alpha=0.01, window_size=456,
                              n_windows=2000, seed=SEED + rep,
                              recalibrate_every=25,
                              n_budget_windows=500).fit(cal)
        fires = 0
        frames = 20
        for _ in range(frames):
            report = det.score(_draw(rng, probs, 456))
            if any(f.flagged and f.statistic == "psi"
                   for f in report.findings):
                fires += 1
        assert fires / frames <= 0.10, (
            f"calibration replicate {rep}: clean PSI family "
            f"rate {fires}/{frames} exceeds 0.10")
        total_fires += fires
        total_frames += frames
    assert total_fires / total_frames <= 0.05, (
        f"clean PSI family rate {total_fires}/{total_frames} "
        "exceeds the family budget share the thresholds "
        "claim to price")


def test_psi_shift_still_fires():
    rng = np.random.default_rng(SEED + 1)
    probs = _population(rng)
    cal = _draw(rng, probs, 761)
    det = _detector(cal)
    frame = _draw(rng, probs, 456)
    # Collapse half of channel 3's mass onto the top bin: a
    # real, unambiguous shift (PSI >> any clean value at this
    # geometry). An earlier draft moved 30% of mass two bins
    # up, which on this flat population is a PSI of ~0.02 —
    # inside the clean range, i.e. not a shift this battery
    # could ever see; corrected before any version passed it.
    move = rng.random(len(frame)) < 0.50
    frame["c3"] = np.where(move, N_BINS - 1, frame["c3"].to_numpy())
    rep = det.score(frame)
    assert any(f.flagged and f.statistic == "psi" and f.column == "c3"
               for f in rep.findings), "shifted channel did not fire PSI"
