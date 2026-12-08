"""v2.10 (SPEC §9-A41) mechanism tests: adaptive
conformal control of the temporal Layer-2 level.
Written against the A41 design; the switch-off arm
is the control."""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

GAMMA = 0.005


def _frame(rng, mu_a, n=60):
    rows = []
    for s, mu in (("a", mu_a), ("b", 20.0), ("c", 30.0)):
        for v in rng.normal(mu, 0.5, size=n):
            rows.append({"part": s, "y": float(v), "c": 7.0})
    return pd.DataFrame(rows)


def _detector(**kw):
    base = dict(partition_col="part", target_col="y", alpha=0.01,
                window_size=4000, seed=3, clean_budget=0.02,
                temporal_min_batches=6)
    base.update(kw)
    return LayeredDetector(**base)


def _fit(det, seed=0):
    rng = np.random.default_rng(seed)
    frames = [_frame(rng, 10.0) for _ in range(10)]
    cal = pd.concat(frames, ignore_index=True)
    cal["batch"] = np.repeat([f"b{i}" for i in range(10)],
                             [len(f) for f in frames])
    det.fit(cal, batch_col="batch")
    return det


def test_aci_level_starts_at_alpha_and_falls_on_flags():
    det = _fit(_detector(experimental_temporal_aci=True))
    assert det._aci_alpha == det.alpha
    rng = np.random.default_rng(1)
    # Strongly shifted batches flag statistically;
    # each flagged batch costs gamma * (1 - alpha).
    before = det._aci_alpha
    flagged = 0
    for _ in range(6):
        f = _frame(rng, 16.0)
        rep = det.score(f)
        flagged += any(x.flagged for x in rep.findings
                       if x.layer == "statistical")
    assert flagged >= 3
    # Repeated flags drive the level to its floor.
    assert det._aci_alpha <= 0.0005 + 1e-12
    assert det._aci_alpha < before - GAMMA * (1 - det.alpha)


def test_aci_level_recovers_slowly_on_clean_batches():
    det = _fit(_detector(experimental_temporal_aci=True))
    det._aci_alpha = 0.002
    rng = np.random.default_rng(1)
    for _ in range(10):
        det.score(_frame(rng, 10.0))
    # Each clean batch repays gamma * alpha.
    assert det._aci_alpha > 0.002
    assert det._aci_alpha <= 0.002 + 10 * GAMMA * det.alpha + 1e-12


def test_aci_level_clipped():
    det = _fit(_detector(experimental_temporal_aci=True))
    rng = np.random.default_rng(1)
    for _ in range(30):
        det.score(_frame(rng, 16.0))
    assert det._aci_alpha >= 0.0005
    det._aci_alpha = 0.0499
    for _ in range(30):
        det.score(_frame(rng, 10.0))
    assert det._aci_alpha <= 0.05


def test_aci_off_never_moves():
    det = _fit(_detector())
    rng = np.random.default_rng(1)
    for _ in range(6):
        det.score(_frame(rng, 16.0))
    assert det._aci_alpha == det.alpha


def test_aci_batch_never_sets_its_own_level():
    det = _fit(_detector(experimental_temporal_aci=True))
    # The update's arithmetic is exact: a batch that
    # flags (its p judged at the pre-update level,
    # alpha) moves the level by -gamma * (1 - alpha)
    # and no other amount; a batch judged at the
    # post-update level could not produce this pair
    # (flag raised, level then lowered by the full
    # step) in one step.
    rng = np.random.default_rng(1)
    rep = det.score(_frame(rng, 16.0))
    assert any(x.flagged for x in rep.findings
               if x.layer == "statistical")
    assert det._aci_alpha == det.alpha - GAMMA * (1 - det.alpha)
