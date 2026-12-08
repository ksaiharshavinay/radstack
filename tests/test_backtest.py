"""Failing-first tests for the backtest replay (radstack.backtest / cli).

The pins that matter:

* radstack's replay NEVER calibrates on the batch being scored: fit sees
  only the calibration batches, and update() for a batch happens only
  after that batch was scored, only if it was clean, and never for an
  injected batch.
* The Elementary-style baseline DOES include the scored batch in its
  trailing window — by design, mirroring Elementary — and a test pins
  that difference numerically.
* The global-marginal baseline has no slices: a marginal-preserving
  swap (D-B) cannot fire it, while the slice baseline fires.
* The DataFrame-level defect injectors keep the battery's invariants
  (D-B preserves the marginal exactly, D-E never touches the target,
  D-D appends exact copies).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest

from radstack.backtest import (BacktestConfig, GlobalMarginalBaseline,
                               SliceMeanZBaseline, inject_defect, replay,
                               split_batches)
from radstack.cli import main as cli_main
from radstack.types import Finding, ScoreReport

PARTITION = "grp"
TARGET = "y"
SECONDARY = "x2"


# ------------------------------------------------------------ fake detector

class FakeDetector:
    """Records every frame it is shown (by row-id column) and flags the
    batches whose label is in flag_labels."""

    def __init__(self, flag_labels=()):
        self.flag_labels = set(flag_labels)
        self.fit_id_sets: list[set] = []
        self.score_calls: list[tuple[str, set]] = []   # (batch label, ids)
        self.update_id_sets: list[set] = []
        self.events: list[str] = []

    def fit(self, reference_df):
        self.fit_id_sets.append(set(reference_df["rid"]))
        self.events.append("fit")
        return self

    def score(self, df):
        label = str(df["batch"].iloc[0])
        ids = set(df["rid"])
        self.score_calls.append((label, ids))
        self.events.append(f"score:{label}")
        findings = []
        if label in self.flag_labels:
            findings.append(Finding(layer="statistical",
                                    statistic="slice_mean", slice="a",
                                    column=TARGET, value=0.0, p_value=0.001,
                                    flagged=True))
        return ScoreReport(findings=findings, n_rows_input=len(df),
                           n_rows_scored=len(df))

    def update(self, df):
        self.update_id_sets.append(set(df["rid"]))
        self.events.append(f"update:{df['batch'].iloc[0]}")


def make_history(n_batches=6, rows_per_batch=40, seed=0):
    """Batches labelled b0..b{n-1}; every row carries a unique rid and
    its batch label, so tests can trace exactly which rows each
    detector call saw."""
    rng = np.random.default_rng(seed)
    frames = []
    rid = 0
    for b in range(n_batches):
        n = rows_per_batch
        grp = np.array(["a"] * (n // 2) + ["b"] * (n - n // 2))
        y = np.concatenate([rng.normal(10.0, 1.0, n // 2),
                            rng.normal(20.0, 1.0, n - n // 2)])
        frames.append(pd.DataFrame({
            "batch": f"b{b}", PARTITION: grp, TARGET: y,
            SECONDARY: rng.normal(100.0, 5.0, n),
            "rid": np.arange(rid, rid + n)}))
        rid += n
    return frames


def labelled(frames):
    return [(f"b{i}", f) for i, f in enumerate(frames)]


def base_config(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  secondary_col=SECONDARY, calibration_batches=2,
                  window_size=10_000, seed=3)
    params.update(kw)
    return BacktestConfig(**params)


# ------------------------------------------------------------ replay protocol

def test_replay_never_calibrates_on_the_scored_batch():
    frames = make_history()
    fake = FakeDetector()
    replay(labelled(frames), base_config(), detector=fake)

    cal_ids = set(frames[0]["rid"]) | set(frames[1]["rid"])
    assert fake.fit_id_sets == [cal_ids]

    scored_labels = [label for label, _ in fake.score_calls]
    assert scored_labels == ["b2", "b3", "b4", "b5"]

    # Every update happens after its own batch's score and before the
    # next score; no batch's rows are ever fitted/updated before that
    # batch was scored.
    seen_scored: set = set()
    update_events = [e for e in fake.events if e.startswith("update:")]
    assert update_events == ["update:b2", "update:b3",
                             "update:b4", "update:b5"]  # all clean here
    for label, ids in fake.score_calls:
        assert not ids & cal_ids
        seen_scored |= ids
    for ids in fake.update_id_sets:
        assert ids <= seen_scored


def test_replay_updates_only_clean_batches_and_never_injected_ones():
    frames = make_history()
    fake = FakeDetector(flag_labels={"b3"})
    result = replay(labelled(frames), base_config(), detector=fake,
                    injections={4: "D-C"}, target_slice="a")
    updated = [f"b{i}" for i in range(6)
               if set(frames[i]["rid"]) in fake.update_id_sets]
    # b3 flagged -> not accepted; b4 injected -> never accepted even
    # though the fake did not flag it.
    assert updated == ["b2", "b5"]
    assert result.n_scored == 4


def test_clean_rates_cover_only_the_pre_injection_period():
    frames = make_history()
    fake = FakeDetector(flag_labels={"b2", "b5"})
    result = replay(labelled(frames), base_config(), detector=fake,
                    injections={4: "D-A"}, target_slice="a")
    # Clean period = scored batches before index 4: b2, b3.
    assert result.clean_batches == 2
    assert result.radstack.clean_any_rate == pytest.approx(0.5)   # b2 of b2,b3
    assert result.radstack.clean_statistical_rate == pytest.approx(0.5)
    assert result.radstack.clean_gates_rate == 0.0
    # Totals count every scored batch.
    assert result.radstack.total_alerts == 2                        # b2, b5
    # b4 was injected (D-A) and the fake did not flag it: a recorded miss.
    assert result.catches["D-A"].batch_label == "b4"
    assert result.catches["D-A"].radstack_any is False


def test_headline_format():
    frames = make_history()
    result = replay(labelled(frames), base_config(),
                    detector=FakeDetector())
    assert re.match(
        r"^On this history: Elementary-style z-score fired \d+ times, "
        r"global marginal check fired \d+ times, radstack fired \d+ "
        r"times at a configured budget of 0\.02\.$", result.headline)


# ------------------------------------------------------------ baselines

def _frame_with_means(means_by_slice, rows_per_slice=20, seed=0):
    rng = np.random.default_rng(seed)
    parts = []
    for s, m in means_by_slice.items():
        parts.append(pd.DataFrame({PARTITION: s,
                                   TARGET: rng.normal(m, 0.5, rows_per_slice)}))
    return pd.concat(parts, ignore_index=True)


def test_slice_z_baseline_includes_the_scored_batch_in_its_window():
    base = SliceMeanZBaseline(trailing_window=14, z_threshold=3.0)
    # 13 prior batches, slice "a" means alternating 9.9 / 10.1. Track the
    # realised means from the baseline's own diagnostics — the frames
    # are samples, so realised means differ slightly from nominal.
    realised = []
    for i, m in enumerate([9.9, 10.1] * 6 + [9.9]):
        r = base.score(_frame_with_means({"a": m, "b": 20.0}, seed=i),
                       PARTITION, TARGET)
        realised.append(r.per_slice["a"].slice_mean)
    res = base.score(_frame_with_means({"a": 10.6, "b": 20.0}, seed=99),
                     PARTITION, TARGET)
    diag = res.per_slice["a"]
    # The window used for THIS score ends with the current batch's mean.
    assert diag.window_size == 14
    assert diag.window[-1] == pytest.approx(diag.slice_mean)
    assert diag.window_includes_current is True
    # And the z is the include-current number, not the exclude-current one.
    w = np.array(realised + [diag.slice_mean])
    z_incl = (diag.slice_mean - w.mean()) / w.std(ddof=1)
    w_ex = np.array(realised)
    z_excl = (diag.slice_mean - w_ex.mean()) / w_ex.std(ddof=1)
    assert diag.z == pytest.approx(z_incl)
    assert abs(diag.z - z_excl) > 0.5  # the two protocols genuinely differ


def test_global_baseline_is_blind_to_a_marginal_preserving_swap():
    rng = np.random.default_rng(5)
    n = 200
    clean = pd.DataFrame({
        PARTITION: ["a"] * n + ["b"] * n,
        TARGET: np.concatenate([rng.normal(10.0, 0.5, n),
                                rng.normal(20.0, 0.5, n)])})
    swapped, changed = inject_defect(clean, "D-B", target_slice="a",
                                     target_col=TARGET,
                                     partition_col=PARTITION,
                                     secondary_col=SECONDARY, seed=1)
    assert changed.any()
    glob = GlobalMarginalBaseline(trailing_window=14, z_threshold=3.0)
    slice_base = SliceMeanZBaseline(trailing_window=14, z_threshold=3.0)
    for i in range(13):  # identical clean history for both baselines
        glob.score(clean, PARTITION, TARGET)
        slice_base.score(clean, PARTITION, TARGET)
    assert glob.score(swapped, PARTITION, TARGET).fired is False
    res_a = slice_base.score(swapped, PARTITION, TARGET)
    assert res_a.fired and "a" in res_a.fired_slices


# ------------------------------------------------------------ injectors

def _injectable(seed=0):
    rng = np.random.default_rng(seed)
    n = 100
    return pd.DataFrame({
        PARTITION: ["a"] * n + ["b"] * n,
        TARGET: np.concatenate([rng.normal(10.0, 1.0, n),
                                rng.normal(20.0, 1.0, n)]),
        SECONDARY: np.concatenate([rng.normal(100.0, 5.0, n),
                                   rng.normal(100.0, 5.0, n)])})


def _inject(df, defect, seed=1):
    return inject_defect(df, defect, target_slice="a", target_col=TARGET,
                         partition_col=PARTITION,
                         secondary_col=SECONDARY, seed=seed)


def test_inject_d_b_preserves_the_marginal_exactly():
    df = _injectable()
    out, _ = _inject(df, "D-B")
    assert np.array_equal(np.sort(out[TARGET]), np.sort(df[TARGET]))
    assert not np.allclose(out.loc[out[PARTITION] == "a", TARGET].mean(),
                           df.loc[df[PARTITION] == "a", TARGET].mean())


def test_inject_d_e_never_touches_the_target():
    df = _injectable()
    out, _ = _inject(df, "D-E")
    assert np.array_equal(out[TARGET], df[TARGET])
    a = out[PARTITION] == "a"
    assert np.allclose(out.loc[a, SECONDARY], df.loc[a, SECONDARY] * 2.0)


def test_inject_d_d_appends_exact_copies_of_slice_rows():
    df = _injectable()
    out, _ = _inject(df, "D-D")
    assert len(out) == len(df) + 5  # 5% of the 100-row slice
    appended = out.iloc[len(df):]
    src = df[df[PARTITION] == "a"]
    for _, row in appended.iterrows():
        assert ((src == row).all(axis=1)).any()


def test_inject_d_c_scales_only_the_target_slice():
    df = _injectable()
    out, _ = _inject(df, "D-C")
    a = df[PARTITION] == "a"
    assert np.allclose(out.loc[a, TARGET], df.loc[a, TARGET] * 100.0)
    assert np.array_equal(out.loc[~a, TARGET], df.loc[~a, TARGET])


def test_inject_d_a_corrupts_a_tenth_of_the_slice():
    df = _injectable()
    out, changed = _inject(df, "D-A")
    assert changed.sum() == 10
    assert np.allclose(out.loc[changed, TARGET], df.loc[changed, TARGET] * 5.0)


# ------------------------------------------------------------ batching + CLI

def test_split_batches_by_size_and_by_column():
    df = pd.DataFrame({"d": ["2024-01-02"] * 3 + ["2024-01-01"] * 3,
                       TARGET: range(6)})
    by_col = split_batches(df, batch_col="d", batch_size=None)
    assert [label for label, _ in by_col] == ["2024-01-01", "2024-01-02"]
    by_size = split_batches(df, batch_col=None, batch_size=4)
    assert [len(f) for _, f in by_size] == [4, 2]


def test_cli_smoke_on_a_small_csv(tmp_path, capsys):
    rng = np.random.default_rng(0)
    frames = []
    for b in range(5):
        f = make_history(n_batches=1, rows_per_batch=60, seed=b)[0]
        f["batch"] = f"d{b}"
        frames.append(f.drop(columns=["rid"]))
    path = tmp_path / "hist.csv"
    pd.concat(frames).to_csv(path, index=False)
    rc = cli_main(["backtest", str(path), "--batch-col", "batch",
                   "--partition-col", PARTITION, "--target-col", TARGET,
                   "--secondary-col", SECONDARY,
                   "--calibration-batches", "2", "--window-size", "60",
                   "--n-windows", "200"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "On this history:" in out
    assert "radstack fired" in out
