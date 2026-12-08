"""v1.8 (SPEC §9-A28): calendar replay reports each
injection's displacement in stream-noise units.

Failing-first, committed in A28 / C-V18-1: on v1.7 code
the Catch record has no displacement fields at all.
Two injections on one synthetic stream: D-E against a
target slice whose secondary median is 0 (doubling
moves the median not at all) must record
displacement_sd ~ 0 and sub_floor True; D-C (target
x100 in the slice) must record a large displacement
and sub_floor False.
"""
import numpy as np
import pandas as pd

from radstack.backtest import BacktestConfig, replay

SEED = 20261205


def _history(n_batches=7, rows=200):
    rng = np.random.default_rng(SEED)
    # Slice b's secondary centre varies per batch (its
    # median equals the centre: 60% of values sit exactly
    # on it), so the clean-period sd of the median is a
    # real number; the D-E batch (b5) is centred at 0, so
    # doubling moves its median ~not at all.
    centres_b = [3.0, -2.0, 5.0, -4.0, 1.0, 0.0, 2.0]
    frames = []
    for b in range(n_batches):
        grp = np.array(["a"] * (rows // 2) + ["b"] * (rows - rows // 2))
        y = np.concatenate([rng.normal(10.0, 1.0, rows // 2),
                            rng.normal(20.0, 1.0, rows - rows // 2)])
        z = np.concatenate([
            rng.normal(100.0, 5.0, rows // 2),
            centres_b[b] + np.where(
                rng.random(rows - rows // 2) < 0.6, 0.0,
                rng.normal(0.0, 5.0, rows - rows // 2))])
        frames.append((f"b{b}", pd.DataFrame(
            {"grp": grp, "y": y, "z": z})))
    return frames


def test_displacement_recorded_and_sub_floor_flagged():
    cfg = BacktestConfig(partition_col="grp", target_col="y",
                         secondary_col="z", calibration_batches=2,
                         window_size=10_000, seed=3)
    result = replay(_history(), cfg,
                    injections={4: "D-D", 5: "D-E", 6: "D-C"},
                    target_slice="b")
    # D-D on an all-unique stream: the clean duplicate rate
    # is a constant 0 (sd 0), so the displacement is not
    # expressible in sd units — None, and not sub-floor,
    # because the displacement itself is nonzero.
    dd = result.catches["D-D"]  # batch b4 in the serialised record
    assert dd.displacement_sd is None
    assert dd.sub_floor is False
    # 100 slice rows + the 5 duplicated rows D-D adds.
    assert dd.target_slice_rows == 105
    de = result.catches["D-E"]
    assert de.displacement_sd is not None
    assert de.displacement_sd < 0.5, (
        f"D-E displacement {de.displacement_sd} — the zero-median "
        "construction should move the statistic ~not at all")
    assert de.sub_floor is True
    dc = result.catches["D-C"]
    assert dc.displacement_sd is not None
    assert dc.displacement_sd > 10.0, (
        f"D-C displacement {dc.displacement_sd} — a x100 unit "
        "change should be many clean-period sd")
    assert dc.sub_floor is False
    # and the fields serialise
    d = result.to_dict()
    assert d["catches"]["D-E"]["sub_floor"] is True
    assert d["catches"]["D-C"]["displacement_sd"] > 10.0
    # A28 revision (round-4 Opus review): the record also
    # carries how many rows the injection changed and,
    # when the displacement is not a plain measurement,
    # why not. D-D here changed 5 rows; its clean
    # duplicate rate is a constant 0, so the displacement
    # is not expressible in sd units.
    assert dd.n_changed == 5
    assert dd.displacement_note == "constant_statistic"
    assert de.n_changed == 100
    assert de.displacement_note is None
    assert dc.displacement_note is None


def test_no_op_injection_is_its_own_class():
    # A slice of 8 rows: D-D adds round(0.05 * 8) = 0
    # copies — the injection changes nothing, so the cell
    # is not a miss of any kind (round-4 Opus F1).
    cfg = BacktestConfig(partition_col="grp", target_col="y",
                         secondary_col="z", calibration_batches=2,
                         window_size=10_000, seed=3)
    result = replay(_history(rows=16), cfg,
                    injections={4: "D-D"}, target_slice="b")
    dd = result.catches["D-D"]
    assert dd.n_changed == 0
    assert dd.displacement_note == "no_op_injection"
    assert dd.displacement_sd is None
    assert dd.sub_floor is None


def test_starved_support_records_measured_value_separately():
    # window_size=8 subsamples the 200-row batches, so
    # the scored frame holds at most 8 target-slice rows
    # — below the matched statistic's 10-row floor. The
    # paired measurement exists but is not reportable as
    # an sd figure the detector could have acted on (F5).
    cfg = BacktestConfig(partition_col="grp", target_col="y",
                         secondary_col="z", calibration_batches=2,
                         window_size=8, seed=3)
    result = replay(_history(), cfg,
                    injections={6: "D-C"}, target_slice="b")
    dc = result.catches["D-C"]
    assert dc.n_changed == 100
    assert dc.target_slice_rows < 10
    assert dc.displacement_note == "unsupported_support"
    assert dc.displacement_sd is None
    assert dc.displacement_measured_sd is not None
    assert dc.displacement_measured_sd > 10.0
    assert dc.sub_floor is None


def test_median_floor_makes_de_starved_below_50_rows():
    # D-E's matched statistic is the per-slice secondary
    # median, whose gate floor is 50 slice rows (the
    # detector's median_min_slice_rows) — a 30-row slice
    # is starved for it even though the mean statistics
    # (floor 10) would run.
    cfg = BacktestConfig(partition_col="grp", target_col="y",
                         secondary_col="z", calibration_batches=2,
                         window_size=10_000, seed=3)
    result = replay(_history(rows=60), cfg,
                    injections={4: "D-E"}, target_slice="b")
    de = result.catches["D-E"]
    assert de.n_changed == 30
    assert de.target_slice_rows == 30
    assert de.displacement_note == "unsupported_support"
    assert de.displacement_sd is None
    assert de.displacement_measured_sd is not None
    assert de.sub_floor is None


def test_starved_support_beats_constant_statistic():
    # Class order (EGM round-4 correction): a D-D cell
    # whose slice is below the duplicate gate's 50-row
    # floor records its starvation even though its clean
    # duplicate rate is also a constant 0. A 30-row
    # slice: D-D adds round(0.05 * 30) = 2 copies.
    cfg = BacktestConfig(partition_col="grp", target_col="y",
                         secondary_col="z", calibration_batches=2,
                         window_size=10_000, seed=3)
    result = replay(_history(rows=60), cfg,
                    injections={4: "D-D"}, target_slice="b")
    dd = result.catches["D-D"]
    assert dd.n_changed == 2
    # 30 slice rows + the 2 appended copies, in the
    # injected scored frame.
    assert dd.target_slice_rows == 32
    assert dd.displacement_note == "unsupported_support"
    assert dd.displacement_sd is None
    assert dd.sub_floor is None


def test_insufficient_clean_history_makes_no_claim():
    # The first injection lands on the first scored
    # batch, so the clean period is empty and no sd
    # exists to scale by (F8).
    cfg = BacktestConfig(partition_col="grp", target_col="y",
                         secondary_col="z", calibration_batches=2,
                         window_size=10_000, seed=3)
    result = replay(_history(n_batches=4), cfg,
                    injections={2: "D-C"}, target_slice="b")
    dc = result.catches["D-C"]
    assert dc.displacement_note == "insufficient_clean_history"
    assert dc.displacement_sd is None
    assert dc.sub_floor is None
