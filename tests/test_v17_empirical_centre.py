"""v1.7 (SPEC §9-A27): empirical centre offsets in the
Layer-2 window null.

Failing-first geometry, committed in A27 / C-V17-1 (the
Cyprus construction from EVAL-V16 §3): a small slice
(160 buffer rows) of a two-component population —
typical rows LogNormal(0, 0.45) plus a large-row
component at 8.0. The buffer draw contains exactly 2
large rows; the frame pool draws them at 6%, so clean
frames sit at a centre offset the Gaussian centre delta
(sqrt(kappa * var / n)) underprices — its distribution
is set by how many large rows a sample happens to draw,
which is lumpy, not Gaussian. On v1.6 the clean
slice_mean rate exceeds budget; pricing the delta from
the buffer's own bootstrap resample means (the
empirical centre-offset distribution) must return it
to budget. A genuine shift of the slice's typical
values must still fire on both versions.

OUTCOME (EVAL-V17): the empirical form was built and
did not move the rate — 4/40 here and Cyprus 2/40 on
the Retail replay, both identical to v1.6. The tested
forms (Gaussian, percentile bootstrap) price the
plug-in variance, which is itself depressed when the
tail is under-drawn; forms that price the variance's
own error (bootstrap-t, tail-count upper bound) are
the named untested candidates, so the item stays
open. The form was reverted; the clean-rate test
below is a strict xfail marking the openly failed
criterion, in the project's idiom. Two warnings: the
geometry pins a stress-case reference (P(<= 2 large
rows in 160 at the pool's 6%) is about 0.4%), not a
typical draw; and the seed is fixed, so unrelated
changes in RNG consumption can flip the xfail to
XPASS — that failure is the intended re-check
trigger. Any change to the Layer-2 null or centre
pricing re-runs this test.
"""
import numpy as np
import pandas as pd
import pytest

from radstack import LayeredDetector

SEED = 20261204
LARGE = 8.0


def _typical(rng, n):
    return rng.lognormal(0.0, 0.45, n)


def _buffer(rng):
    a = _typical(rng, 29_840)
    b = np.concatenate([_typical(rng, 158), np.full(2, LARGE)])
    y = np.concatenate([a, b])
    grp = np.array(["a"] * len(a) + ["b"] * len(b))
    df = pd.DataFrame({"grp": grp, "y": y,
                       "x": rng.normal(0.0, 1.0, len(y))})
    return df.iloc[rng.permutation(len(df))].reset_index(drop=True)


def _frame(rng, shift_b=1.0):
    a = _typical(rng, 4_973)
    nb = 27
    large = rng.random(nb) < 0.06
    b = np.where(large, LARGE, _typical(rng, nb)) * shift_b
    y = np.concatenate([a, b])
    grp = np.array(["a"] * len(a) + ["b"] * len(b))
    return pd.DataFrame({"grp": grp, "y": y,
                         "x": rng.normal(0.0, 1.0, len(y))})


def _detector(cal):
    return LayeredDetector(partition_col="grp", target_col="y",
                           alpha=0.01, window_size=5000,
                           n_windows=2000, seed=SEED,
                           recalibrate_every=25,
                           n_budget_windows=200).fit(cal)


@pytest.mark.xfail(strict=True, reason=(
    "A27 negative result (EVAL-V17): plug-in-variance "
    "centre pricing (Gaussian or percentile bootstrap) "
    "cannot price the centre offset at a stress-case "
    "reference draw; bootstrap-t / tail-count forms are "
    "the untested candidates. Openly failed criterion, "
    "register item 12. Re-check trigger: any change to "
    "the Layer-2 null or centre pricing."))
def test_centre_offset_does_not_fire_slice_mean():
    rng = np.random.default_rng(SEED)
    det = _detector(_buffer(rng))
    fires = 0
    frames = 40
    for _ in range(frames):
        rep = det.score(_frame(rng))
        if any(f.flagged and f.statistic == "slice_mean"
               for f in rep.findings):
            fires += 1
    assert fires / frames <= 0.05, (
        f"clean slice_mean family rate {fires}/{frames} at a "
        "lumpy centre offset exceeds the family budget share")


def test_typical_value_shift_still_fires():
    rng = np.random.default_rng(SEED + 1)
    det = _detector(_buffer(rng))
    rep = det.score(_frame(rng, shift_b=2.0))
    assert any(f.flagged and f.statistic == "slice_mean"
               and f.slice == "b" for f in rep.findings), \
        "shifted small slice did not fire slice_mean"
