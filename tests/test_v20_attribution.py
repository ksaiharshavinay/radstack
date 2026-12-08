"""v2.0 (SPEC §9-A31): admission attribution and
report surfacing.

Committed in A31 / C-V20-1, C-V20-2 (unit level) and
C-V20-4. On v1.9 code: admission log entries carry no
rejection_screens, Catch/BatchRecord have no
admission fields, and score() reports carry no
probation warning. Pinned here: every rejection
records the screens that failed; a probation
rejection on clean screens records exactly
["probation"]; admitted entries carry no
rejection_screens key; the replay surfaces the
injected batch's admission outcome on its Catch;
in-window score reports carry the probation warning
and post-window / probation-off reports do not.
"""
import numpy as np
import pandas as pd

from radstack import LayeredDetector
from radstack.backtest import BacktestConfig, replay
from radstack.types import Finding, ScoreReport

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(t: int, drift_start: int | None = None,
          seed: int = 20261206):
    rng = np.random.default_rng(seed + 104729 * t)
    mean_a = 10.0
    if drift_start is not None and t >= drift_start:
        mean_a += 0.0112 * (t - drift_start + 1)
    half = N_ROWS // 2
    df = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(mean_a, 1.0, half),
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


def _score_admit(det, t, drift_start=None):
    frame = _make(t, drift_start).drop(columns=[BATCH])
    rep = det.score(frame)
    return det.admit(frame, rep)


def test_probation_rejection_records_probation_only():
    det = _fit(_detector(admission_probation_batches=3,
                         probation_flag_gated=False))
    assert _score_admit(det, 15) is False
    entry = det.admission_log_[-1]
    assert entry.get("probation")
    assert entry.get("rejection_screens") == ["probation"], (
        f"a probation rejection on clean screens must "
        f"record exactly ['probation']: {entry}")


def test_admitted_entry_has_no_rejection_screens():
    det = _fit(_detector())
    assert _score_admit(det, 15) is True
    assert "rejection_screens" not in det.admission_log_[-1]


def test_guard_rejection_is_attributed_to_the_guard():
    det = _fit(_detector())
    screens_seen = []
    for t in range(15, 40):
        if _score_admit(det, t, drift_start=15) is False:
            screens_seen.append(
                det.admission_log_[-1].get("rejection_screens"))
    assert screens_seen, "the drift stream never rejected"
    assert any(s == ["drift_guard"] for s in screens_seen), (
        f"no rejection was attributed to the guard alone: "
        f"{screens_seen}")


def test_deviation_rejection_names_deviation():
    det = _fit(_detector())
    frame = _make(15).drop(columns=[BATCH])
    mask = frame[PARTITION] == "a"
    frame.loc[mask, TARGET] = frame.loc[mask, TARGET] * 4.0
    rep = det.score(frame)
    assert det.admit(frame, rep) is False
    screens = det.admission_log_[-1].get("rejection_screens")
    assert screens and "deviation" in screens, (
        f"the spiked batch's rejection does not name the "
        f"deviation screen: {screens}")


def test_gates_rejection_records_gates_alone():
    det = _fit(_detector())
    frame = _make(15).drop(columns=[BATCH])
    doubled = pd.concat([frame, frame], ignore_index=True)
    rep = det.score(doubled)
    assert det.admit(doubled, rep) is False
    screens = det.admission_log_[-1].get("rejection_screens")
    assert screens == ["gates"], (
        f"a duplicated batch (identical distribution, "
        f"duplicate gate only) must record exactly "
        f"['gates']: {screens}")


def test_gates_and_guard_both_recorded():
    det = _fit(_detector())
    screens_seen = []
    for t in range(15, 40):
        frame = _make(t, drift_start=15).drop(columns=[BATCH])
        doubled = pd.concat([frame, frame], ignore_index=True)
        rep = det.score(doubled)
        if det.admit(doubled, rep) is False:
            screens_seen.append(
                det.admission_log_[-1].get("rejection_screens"))
    assert any(s and "gates" in s and "drift_guard" in s
               for s in screens_seen), (
        f"no rejection recorded both gates and the guard: "
        f"{screens_seen}")


def test_real_forced_admission_records_overridden_screens():
    # The real admit() (not a double): after the
    # anti-freeze counter fills on guard rejections, a
    # further failing batch is force-admitted and the
    # log names the overridden screen; a clean batch
    # force-admitted at the gap records no key.
    det = _fit(_detector(admission_max_gap=3))
    entry = None
    for t in range(15, 40):
        _score_admit(det, t, drift_start=15)
        if det.admission_log_[-1].get("forced"):
            entry = det.admission_log_[-1]
            break
    assert entry is not None, (
        "the drift stream never reached a forced admission")
    assert "drift_guard" in entry.get("overridden_screens", []), (
        f"the forced admission does not name the guard it "
        f"overrode: {entry}")
    det2 = _fit(_detector(admission_max_gap=3))
    for t in range(15, 40):
        _score_admit(det2, t, drift_start=15)
        if det2._consec_rejects >= 3:
            break
    assert _score_admit(det2, 40) is True
    entry2 = det2.admission_log_[-1]
    assert entry2.get("forced")
    assert "overridden_screens" not in entry2, (
        f"a forced admission over no failing screen must "
        f"not carry the key: {entry2}")


def test_probation_warning_in_window_only():
    det = _fit(_detector(admission_probation_batches=5,
                         probation_flag_gated=False))
    frame = _make(15).drop(columns=[BATCH])
    rep = det.score(frame)
    assert any("probation" in w for w in rep.warnings), (
        f"no probation warning on an in-window report: "
        f"{rep.warnings}")
    assert any("5 remaining" in w for w in rep.warnings), (
        f"the warning does not carry the remaining count "
        f"(C-V20-4): {rep.warnings}")
    for t in range(15, 20):
        _score_admit(det, t)
    rep_after = det.score(_make(20).drop(columns=[BATCH]))
    assert not any("probation" in w for w in rep_after.warnings), (
        "the probation warning outlived the window")
    det_off = _fit(_detector())
    rep_off = det_off.score(_make(15).drop(columns=[BATCH]))
    assert not any("probation" in w for w in rep_off.warnings)


# ------------------------------------------------ replay surfacing

class _AdmitDouble:
    """Minimal screened-admission double: on its third
    admit() call it either rejects with a gates
    attribution (mode="reject") or force-admits over
    failing gates (mode="forced")."""

    def __init__(self, mode="reject"):
        self.calls = 0
        self.mode = mode
        self.admission_log_ = []

    def fit(self, df, batch_col=None):
        return self

    def score(self, df):
        return ScoreReport(findings=[], n_rows_input=len(df),
                           n_rows_scored=len(df))

    def update(self, df):
        pass

    def admit(self, df, report):
        self.calls += 1
        if self.calls == 3 and self.mode == "forced-clean":
            # the counter was at the gap but no screen
            # failed: the report must read "admitted"
            self.admission_log_.append(
                {"admitted": True, "forced": True,
                 "overridden_screens": []})
            return True
        if self.calls == 3 and self.mode == "reject":
            self.admission_log_.append(
                {"admitted": False,
                 "rejection_screens": ["gates"]})
            return False
        if self.calls == 3 and self.mode == "forced":
            self.admission_log_.append(
                {"admitted": True, "forced": True,
                 "overridden_screens": ["gates"]})
            return True
        self.admission_log_.append({"admitted": True})
        return True


def _frames(n=6, rows=40, seed=1):
    rng = np.random.default_rng(seed)
    out = []
    for b in range(n):
        grp = np.array(["a"] * (rows // 2)
                       + ["b"] * (rows - rows // 2))
        y = np.concatenate([rng.normal(10.0, 1.0, rows // 2),
                            rng.normal(20.0, 1.0,
                                         rows - rows // 2)])
        out.append(pd.DataFrame({
            PARTITION: grp, TARGET: y,
            "x2": rng.normal(100.0, 5.0, rows)}))
    return [(f"b{i}", f) for i, f in enumerate(out)]


def test_catch_surfaces_admission_outcome():
    det = _AdmitDouble()
    cfg = BacktestConfig(partition_col=PARTITION,
                         target_col=TARGET, secondary_col="x2",
                         calibration_batches=2, window_size=10_000,
                         seed=3, admission="screened",
                         temporal=False)
    result = replay(_frames(), cfg, detector=det,
                    injections={4: "D-C"}, target_slice="a")
    catch = result.catches["D-C"]
    assert catch.admission == "rejected", (
        f"the screen-rejected injection's Catch does not "
        f"say so: {catch.admission}")
    assert catch.admission_screens == ["gates"]
    rec = {r.index: r for r in result.records}[4]
    assert rec.admitted is False
    assert rec.admission_screens == ["gates"]
    assert {r.index: r for r in result.records}[2] \
        .admission_screens is None
    d = result.to_dict()
    dc = d["catches"]["D-C"]
    assert dc["admission"] == "rejected"
    assert dc["admission_screens"] == ["gates"]


def test_cli_incident_table_prints_admission(capsys):
    from radstack.cli import _print_report
    det = _AdmitDouble(mode="reject")
    cfg = BacktestConfig(partition_col=PARTITION,
                         target_col=TARGET, secondary_col="x2",
                         calibration_batches=2, window_size=10_000,
                         seed=3, admission="screened",
                         temporal=False)
    result = replay(_frames(), cfg, detector=det,
                    injections={4: "D-C"}, target_slice="a")
    _print_report(result, quiet=True)
    out = capsys.readouterr().out
    assert "[admission: rejected (gates)]" in out, (
        f"the incident table does not surface the "
        f"admission outcome:\n{out}")


def test_catch_distinguishes_forced_admission():
    # Round-6 Opus review, fix 1: a batch that entered
    # only through the anti-freeze rule must not read
    # as a clean pass.
    det = _AdmitDouble(mode="forced")
    cfg = BacktestConfig(partition_col=PARTITION,
                         target_col=TARGET, secondary_col="x2",
                         calibration_batches=2, window_size=10_000,
                         seed=3, admission="screened",
                         temporal=False)
    result = replay(_frames(), cfg, detector=det,
                    injections={4: "D-C"}, target_slice="a")
    catch = result.catches["D-C"]
    assert catch.admission == "forced", (
        f"a forced admission reads as {catch.admission}")
    assert catch.admission_screens == ["gates"]


def test_forced_flag_without_failing_screen_reads_admitted():
    # Round-6 EGM drift: the log's forced flag alone
    # only says the counter was at the gap; "forced"
    # in the report means an override actually
    # happened.
    det = _AdmitDouble(mode="forced-clean")
    cfg = BacktestConfig(partition_col=PARTITION,
                         target_col=TARGET, secondary_col="x2",
                         calibration_batches=2, window_size=10_000,
                         seed=3, admission="screened",
                         temporal=False)
    result = replay(_frames(), cfg, detector=det,
                    injections={4: "D-C"}, target_slice="a")
    catch = result.catches["D-C"]
    assert catch.admission == "admitted", (
        f"a no-screen-failed forced flag reads as "
        f"{catch.admission}")
    assert catch.admission_screens is None


def test_catch_clean_only_exclusion_is_not_a_rejection():
    # Round-6 Opus review, fix 2: under clean_only an
    # injected batch is kept out by policy — no screen
    # ran — and must not be labelled "rejected".
    det = _AdmitDouble()
    cfg = BacktestConfig(partition_col=PARTITION,
                         target_col=TARGET, secondary_col="x2",
                         calibration_batches=2, window_size=10_000,
                         seed=3, admission="clean_only",
                         temporal=False)
    result = replay(_frames(), cfg, detector=det,
                    injections={4: "D-C"}, target_slice="a")
    catch = result.catches["D-C"]
    assert catch.admission == "excluded", (
        f"a clean_only exclusion reads as {catch.admission}")
    assert catch.admission_screens is None
