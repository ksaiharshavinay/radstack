"""Opt-in p-CUSUM accumulation (v2.26)."""
from __future__ import annotations
import gzip, json, math
from pathlib import Path
import pytest
from radstack import AccumulationMonitor, calibrate_cusum_threshold
from radstack.types import Finding, ScoreReport

ROOT = Path(__file__).parents[1]

def _report(p_by_seg, column="y"):
    return ScoreReport(findings=[
        Finding(layer="statistical", statistic="slice_mean", slice=s,
                column=column, value=0.0, p_value=p, flagged=False)
        for s, p in p_by_seg.items() if p is not None],
        n_rows_input=100, n_rows_scored=100)

def _cusum(h=2.0, **kw):
    return AccumulationMonitor(detector=None, rule="p_cusum",
        cusum_threshold=h, cusum_provenance="unit test", **kw)

def test_default_fisher_unchanged_snapshot():
    mon = AccumulationMonitor(detector=None)
    r1 = mon.observe_report(_report({"E": 0.01, "A": 0.9}))
    r2 = mon.observe_report(_report({"E": 0.005, "A": 0.9}))
    assert mon.rule == "fisher" and r2.rule == "fisher"
    assert r1.combined_p["E"] == pytest.approx(0.01)
    assert r2.alarmed and r2.alarm_batch == 2
    assert r2.crossing_segments == ["E"] and r2.cusum_scores == {}
    # pinned snapshot of the Fisher default report shape/values
    assert r2.batches_seen == 2 and r2.key_kind == "slice"
    assert r2.combined_p["E"] == pytest.approx(0.0005451743776268068)
    assert r2.combined_p["A"] == pytest.approx(0.9806840353656787)
    assert r2.first_alarmed_segments == ["E"]
    assert r2.missing_segments == []
    assert r2.cusum_threshold is None and r2.cusum_provenance is None
    assert r2.cusum_exchangeable_bound is None

def test_pcusum_requires_calibration_and_no_mixing():
    with pytest.raises(ValueError, match="cusum"):
        AccumulationMonitor(detector=None, rule="p_cusum")
    with pytest.raises(ValueError):
        AccumulationMonitor(detector=None, rule="p_cusum",
                            cusum_threshold=2.0)  # provenance required
    with pytest.raises(ValueError):
        AccumulationMonitor(detector=None, rule="fisher",
                            cusum_threshold=2.0, cusum_provenance="x")
    with pytest.raises(ValueError):
        _cusum(threshold=0.01)
    with pytest.raises(ValueError):
        _cusum(h=0)
    with pytest.raises(ValueError):
        _cusum(h=True)
    with pytest.raises(ValueError):
        AccumulationMonitor(detector=None, rule="bogus")

def test_pcusum_arithmetic_decay_floor_min_batches():
    mon = _cusum(h=2.0)
    r1 = mon.observe_report(_report({"E": math.exp(-3), "A": 1.0}))
    assert not r1.alarmed  # min_batches=2, S_E=2
    assert r1.cusum_scores["E"] == pytest.approx(2.0)
    assert r1.combined_p == {}
    r2 = mon.observe_report(_report({"E": 1.0, "A": 1.0}))
    assert r2.cusum_scores["E"] == pytest.approx(1.0)  # decay k=1
    assert not r2.alarmed
    r3 = mon.observe_report(_report({"E": math.exp(-3), "A": 1.0}))
    assert r3.alarmed and r3.alarm_batch == 3
    assert r3.crossing_segments == ["E"]
    st = mon.segment_state()["E"]
    assert st["cusum_score"] == pytest.approx(3.0)
    assert st["n_observed"] == 3 and st["alarmed"]

def test_pcusum_missing_reset_horizon_latch():
    mon = _cusum(h=2.0, horizon=3)
    mon.observe_report(_report({"E": math.exp(-3), "F": 0.9}))
    r = mon.observe_report(_report({"E": None, "F": 0.9}))
    assert "E" in r.missing_segments
    assert r.cusum_scores["E"] == pytest.approx(2.0)  # frozen
    assert not r.alarmed  # E only 1 observed
    r = mon.observe_report(_report({"E": 1.0, "F": 0.9}))
    assert r.cusum_scores["E"] == pytest.approx(1.0)
    with pytest.raises(RuntimeError, match="horizon"):
        mon.observe_report(_report({"E": 0.9}))
    mon.reset()
    assert mon.batches_seen == 0 and mon.segment_state() == {}

def test_pcusum_auto_keys_and_invalid_state_unchanged():
    mon = AccumulationMonitor(detector=None, rule="p_cusum",
        cusum_threshold=1.0, cusum_provenance="unit test",
        key_kind="slice_column")
    rep = ScoreReport(findings=[
        Finding(layer="statistical", statistic="slice_mean", slice="E",
                column="ClaimNb", value=0, p_value=math.exp(-2), flagged=False),
        Finding(layer="statistical", statistic="slice_mean", slice="E",
                column="Exposure", value=0, p_value=0.9, flagged=False)],
        n_rows_input=1, n_rows_scored=1)
    mon.observe_report(rep)
    r = mon.observe_report(rep)
    assert r.alarmed and r.first_alarmed_segments == [("E", "ClaimNb")]
    with pytest.raises(ValueError):
        mon.observe_report(_report({"E": 1.5}, column="ClaimNb"))
    assert mon.batches_seen == 2

def test_calibration_helper_known_and_granularity():
    # 100 clean seqs: extremes S = 0 for 99, one seq S reaches 2
    seqs = [[{"E": 1.0}, {"E": 1.0}] for _ in range(99)]
    seqs.append([{"E": math.exp(-2)}, {"E": math.exp(-2)}])  # S:1,2
    cal = calibrate_cusum_threshold(seqs, clean_budget=0.01, horizon=2)
    assert cal.n_sequences == 100 and cal.calibration_alarms == 1
    assert cal.threshold == 1.0  # midpoint of extremes 2 and 0
    mon = AccumulationMonitor(detector=None, rule="p_cusum",
                              cusum_calibration=cal, horizon=2)
    with pytest.raises(ValueError, match="exactly horizon"):
        calibrate_cusum_threshold(seqs, clean_budget=0.01, horizon=10)
    from radstack import CusumCalibration
    forged = CusumCalibration(threshold=5.469, clean_budget=0.01, horizon=2)
    with pytest.raises(ValueError, match="must come from"):
        AccumulationMonitor(detector=None, rule="p_cusum",
                            cusum_calibration=forged, horizon=2)
    assert mon.cusum_threshold == cal.threshold
    with pytest.raises(ValueError, match="too few|granularity|sequences"):
        calibrate_cusum_threshold(seqs[:50], clean_budget=0.01, horizon=2)

def _load_eval(mode):
    seqs = []
    for f in sorted((ROOT / "eval_harness/pcusum_calibration").glob("eval_fit*.json.gz")):
        d = json.load(gzip.open(f, "rt"))
        seqs += [s for s in d["sequences"] if s["mode"] == mode]
    return seqs

def _run_recorded(mode, h):
    counts = {}
    for s in _load_eval(mode):
        mon = AccumulationMonitor(detector=None, rule="p_cusum",
            cusum_threshold=h, cusum_provenance="reproduction",
            key_kind="slice" if mode == "named" else "slice_column")
        alarm_batch, first = None, []
        for batch in s["batches"]:
            if mode == "named":
                rep = _report(batch, column="ClaimNb")
            else:
                rep = ScoreReport(findings=[
                    Finding(layer="statistical", statistic="slice_mean",
                            slice=k.split("|")[0], column=k.split("|")[1],
                            value=0, p_value=p, flagged=False)
                    for k, p in batch.items()],
                    n_rows_input=1, n_rows_scored=1)
            r = mon.observe_report(rep)
            if r.alarmed and alarm_batch is None:
                alarm_batch, first = r.alarm_batch, r.first_alarmed_segments
        target = "E" if mode == "named" else ("E", "ClaimNb")
        key = (s["condition"],)
        c = counts.setdefault(key, {"n":0,"any10":0,"correct10":0,
                                    "correct2":0,"correct5":0})
        c["n"] += 1
        if alarm_batch is not None:
            c["any10"] += 1
            if target in first:
                c["correct10"] += 1
                if alarm_batch <= 2: c["correct2"] += 1
                if alarm_batch <= 5: c["correct5"] += 1
    return counts

@pytest.mark.skipif(
    not (ROOT / "eval_harness/pcusum_calibration").exists(),
    reason="recorded insurance eval data not in this tree")
def test_exact_reproduction_recorded_insurance():
    thr = json.loads((ROOT / "eval_harness/pcusum_calibration/thresholds-2026-12-16.json").read_text())
    named = _run_recorded("named", thr["named"]["p_cusum"]["tau"])
    auto = _run_recorded("auto", thr["auto"]["p_cusum"]["tau"])
    assert named[("clean",)]["any10"] == 2 and named[("clean",)]["n"] == 288
    assert auto[("clean",)]["any10"] == 1 and auto[("clean",)]["n"] == 288
    onset_n = named[("onset4_40",)]["correct10"] + named[("onset7_40",)]["correct10"]
    onset_a = auto[("onset4_40",)]["correct10"] + auto[("onset7_40",)]["correct10"]
    assert onset_n == 570 and onset_a == 553
    assert named[("sustained40",)]["correct2"] == 213
    assert auto[("sustained40",)]["correct2"] == 171
    assert named[("sustained40",)]["correct5"] == 287
    assert auto[("sustained40",)]["correct5"] == 280


def test_nan_inf_bool_p_raises_state_unchanged():
    for bad in (float("inf"), True):
        mon = _cusum()
        with pytest.raises(ValueError):
            mon.observe_report(_report({"E": bad}))
        assert mon.batches_seen == 0

    mon = _cusum()
    r = mon.observe_report(_report({"E": float("nan")}))
    assert r.cusum_scores == {}  # NaN p = missing, as detector emits


def _known_cal(horizon=2):
    seqs = [[{"E": 1.0}] * horizon for _ in range(99)]
    seqs.append([{"E": math.exp(-2)}] * horizon)
    return calibrate_cusum_threshold(seqs, clean_budget=0.01,
                                     horizon=horizon)


def test_calibration_digest_replace_float_copy_pickle():
    import copy, dataclasses, pickle
    cal = _known_cal()
    assert cal.threshold == 1.0 and cal.calibration_alarms == 1
    assert cal.exchangeable_bound == pytest.approx(2 / 101)
    for changed in (dataclasses.replace(cal, horizon=20),
                    dataclasses.replace(cal, threshold=0.5),
                    dataclasses.replace(cal, clean_budget=0.5),
                    dataclasses.replace(cal, key_kind="slice_column"),
                    dataclasses.replace(cal, provenance="other")):
        with pytest.raises(ValueError, match="must come from"):
            AccumulationMonitor(detector=None, rule="p_cusum",
                                cusum_calibration=changed,
                                horizon=changed.horizon)
    with pytest.raises(ValueError, match="cusum_calibration"):
        AccumulationMonitor(detector=None, rule="p_cusum",
                            cusum_threshold=cal, cusum_provenance="x",
                            horizon=20)
    with pytest.raises(TypeError):
        float(cal)
    for legit in (copy.deepcopy(cal),
                  pickle.loads(pickle.dumps(cal))):
        mon = AccumulationMonitor(detector=None, rule="p_cusum",
                                  cusum_calibration=legit, horizon=2)
        assert mon.cusum_threshold == 1.0
        r = mon.observe_report(_report({"E": 1.0}))
        assert r.cusum_threshold == 1.0
        assert r.cusum_provenance == cal.provenance
        assert r.cusum_exchangeable_bound == pytest.approx(2 / 101)


def test_calibration_bound_and_minimum_floor():
    seqs99 = [[{"E": 1.0}, {"E": 1.0}] for _ in range(98)]
    seqs99.append([{"E": math.exp(-2)}, {"E": math.exp(-2)}])
    with pytest.raises(ValueError, match="at least 100"):
        calibrate_cusum_threshold(seqs99, clean_budget=0.01, horizon=2)
    cal = _known_cal()  # n=100 is the floor at budget 0.01
    assert cal.n_sequences == 100
    # Bound is honestly above budget at the floor: (a+1)/(n+1), a=1.
    assert cal.exchangeable_bound > cal.clean_budget
    doc = calibrate_cusum_threshold.__doc__.lower()
    assert "conformal allowance" not in doc
    assert "not a conformal rule" in doc
    seqs600 = [[{"E": 1.0}, {"E": 1.0}] for _ in range(590)]
    seqs600 += [[{"E": math.exp(-2)}, {"E": math.exp(-2)}]
                for _ in range(10)]
    cal600 = calibrate_cusum_threshold(seqs600, clean_budget=0.01,
                                       horizon=2)
    assert cal600.exchangeable_bound == pytest.approx(7 / 601)


def test_nan_missing_calibration_matches_monitor_gap():
    nan = float("nan")
    clean_rep = [_report({"E": 1.0}), _report({"E": nan}),
                 _report({"E": 1.0})]
    bad_rep = [_report({"E": math.exp(-2)}), _report({"E": nan}),
               _report({"E": math.exp(-2)})]
    cal = calibrate_cusum_threshold([clean_rep] * 99 + [bad_rep],
                                    clean_budget=0.01, horizon=3)
    assert cal.threshold == pytest.approx(1.0)
    clean_d = [{"E": 1.0}, {"E": nan}, {"E": 1.0}]
    bad_d = [{"E": math.exp(-2)}, {"E": nan}, {"E": math.exp(-2)}]
    cal_d = calibrate_cusum_threshold([clean_d] * 99 + [bad_d],
                                      clean_budget=0.01, horizon=3)
    assert cal_d.threshold == cal.threshold
    mon = AccumulationMonitor(detector=None, rule="p_cusum",
                              cusum_calibration=cal, horizon=3)
    r1 = mon.observe_report(bad_rep[0])
    r2 = mon.observe_report(bad_rep[1])
    r3 = mon.observe_report(bad_rep[2])
    assert r1.cusum_scores["E"] == pytest.approx(1.0) and not r1.alarmed
    assert "E" in r2.missing_segments
    assert r2.cusum_scores["E"] == pytest.approx(1.0) and not r2.alarmed
    assert r3.cusum_scores["E"] == pytest.approx(2.0)
    assert r3.alarmed and r3.alarm_batch == 3
    assert mon.segment_state()["E"]["n_observed"] == 2


@pytest.mark.skipif(
    not (ROOT / "eval_harness/pcusum_calibration").exists(),
    reason="recorded insurance calibration data not in this tree")
def test_helper_reproduces_thresholds_from_cal_files():
    for mode, key_kind, want_h, want_alarms in (
            ("named", "slice", 5.468940515380863, 6),
            ("auto", "slice_column", 4.991964427142598, 5)):
        seqs = []
        for f in sorted((ROOT / "eval_harness/pcusum_calibration")
                        .glob("cal_fit*.json.gz")):
            d = json.load(gzip.open(f, "rt"))
            for s in d["sequences"]:
                if s["mode"] != mode:
                    continue
                if mode == "named":
                    seqs.append(s["batches"])
                else:
                    seqs.append([{tuple(k.split("|")): p
                                  for k, p in batch.items()}
                                 for batch in s["batches"]])
        cal = calibrate_cusum_threshold(seqs, clean_budget=0.01,
                                        horizon=10, key_kind=key_kind)
        assert cal.n_sequences == 600
        assert cal.threshold == pytest.approx(want_h, abs=1e-12)
        assert cal.calibration_alarms == want_alarms
        assert cal.exchangeable_bound == pytest.approx(7 / 601)


def test_degenerate_calibration_refused_and_k_refusal():
    seqs = [[{"E": 1.0}, {"E": 1.0}] for _ in range(100)]
    with pytest.raises(ValueError, match="degenerate"):
        calibrate_cusum_threshold(seqs, clean_budget=0.01, horizon=2)
    good = [[{"E": 1.0}, {"E": 1.0}] for _ in range(99)]
    good.append([{"E": math.exp(-2)}, {"E": math.exp(-2)}])
    for bad_k in (0.0, 0.5, 2.0):
        with pytest.raises(ValueError, match="k is fixed"):
            calibrate_cusum_threshold(good, clean_budget=0.01,
                                      horizon=2, k=bad_k)


def test_calibration_mismatch_rejection():
    cal = _known_cal(horizon=3)
    with pytest.raises(ValueError, match="horizon/min_batches"):
        AccumulationMonitor(detector=None, rule="p_cusum",
                            cusum_calibration=cal, horizon=10)
    with pytest.raises(ValueError, match="horizon/min_batches"):
        AccumulationMonitor(detector=None, rule="p_cusum",
                            cusum_calibration=cal, horizon=3,
                            min_batches=3)
    with pytest.raises(ValueError, match="key_kind"):
        AccumulationMonitor(detector=None, rule="p_cusum",
                            cusum_calibration=cal, horizon=3,
                            key_kind="slice_column")


def test_pcusum_latch_after_crossing_ends():
    mon = _cusum(h=2.0)
    mon.observe_report(_report({"E": math.exp(-3)}))
    r = mon.observe_report(_report({"E": math.exp(-3)}))
    assert r.alarmed and r.alarm_batch == 2
    assert r.crossing_segments == ["E"]
    for _ in range(3):
        r = mon.observe_report(_report({"E": 1.0}))
    assert r.cusum_scores["E"] == pytest.approx(1.0)
    assert r.crossing_segments == []
    assert r.alarmed and r.alarm_batch == 2
    assert r.first_alarmed_segments == ["E"]


def test_pcusum_tie_order_deterministic():
    mon = _cusum(h=2.0)
    batch = {"B": math.exp(-3), "A": math.exp(-3), "C": math.exp(-4)}
    mon.observe_report(_report(batch))
    r = mon.observe_report(_report(batch))
    assert r.crossing_segments == ["C", "A", "B"]
    assert r.first_alarmed_segments == ["C", "A", "B"]


def test_pcusum_p_zero_floor_pinned():
    mon = _cusum(h=100.0)
    r = mon.observe_report(_report({"E": 0.0}))
    assert r.cusum_scores["E"] == pytest.approx(26.631021115928547)
    r = mon.observe_report(_report({"E": 0.0}))
    assert r.cusum_scores["E"] == pytest.approx(2 * 26.631021115928547)


def test_duplicate_p_state_unchanged():
    mon = _cusum(h=2.0)
    mon.observe_report(_report({"E": math.exp(-3)}))
    before = mon.segment_state()
    dup = _report({"E": 0.01})
    dup.findings.append(dup.findings[0])
    with pytest.raises(ValueError, match="duplicate"):
        mon.observe_report(dup)
    assert mon.batches_seen == 1
    assert mon.segment_state() == before


def test_pcusum_horizon_refusal_before_score():
    class ExplodingDetector:
        _slice_labels = ["E"]
        target_col = "y"
        def score(self, df):
            raise AssertionError("score must not be called")
    mon = AccumulationMonitor(ExplodingDetector(), rule="p_cusum",
                              cusum_threshold=2.0,
                              cusum_provenance="unit test", horizon=2)
    mon.observe_report(_report({"E": 0.5}))
    mon.observe_report(_report({"E": 0.5}))
    with pytest.raises(RuntimeError, match="horizon"):
        mon.observe(object())


def test_auto_key_known_h():
    seqs = [[{("E", "ClaimNb"): 1.0}] * 2 for _ in range(99)]
    seqs.append([{("E", "ClaimNb"): math.exp(-2)}] * 2)
    cal = calibrate_cusum_threshold(seqs, clean_budget=0.01, horizon=2)
    assert cal.key_kind == "slice_column"
    assert cal.threshold == 1.0 and cal.calibration_alarms == 1
    mon = AccumulationMonitor(detector=None, rule="p_cusum",
                              cusum_calibration=cal, horizon=2)
    assert mon.key_kind == "slice_column"


def test_multicolumn_guard_pcusum_state_unchanged():
    mon = _cusum(h=2.0)
    rep = ScoreReport(findings=[
        Finding(layer="statistical", statistic="slice_mean", slice="E",
                column="ClaimNb", value=0, p_value=0.01, flagged=False),
        Finding(layer="statistical", statistic="slice_mean", slice="E",
                column="Exposure", value=0, p_value=0.9, flagged=False)],
        n_rows_input=1, n_rows_scored=1)
    with pytest.raises(ValueError, match="several columns"):
        mon.observe_report(rep)
    assert mon.batches_seen == 0 and mon.segment_state() == {}


def test_calibration_none_and_numpy_nan_are_missing():
    # Monitor treats p=None / NaN as missing; calibration must agree,
    # including numpy scalar NaN from real detector-adjacent code.
    import numpy as np
    seqs = [[{"E": 1.0}] * 2 for _ in range(99)]
    seqs.append([{"E": math.exp(-2)}] * 2)
    for missing in (None, np.float32("nan"), np.float64("nan")):
        s = [[dict(b) for b in seq] for seq in seqs]
        s[0][0]["E"] = missing
        cal = calibrate_cusum_threshold(s, clean_budget=0.01, horizon=2)
        assert cal.threshold == 1.0
    mon = _cusum(h=2.0)
    r = mon.observe_report(_report({"E": np.float32("nan")}))
    assert r.cusum_scores == {}


def test_string_p_rejected_calibration_and_monitor():
    seqs = [[{"E": "0.001"}] * 2 for _ in range(100)]
    with pytest.raises(ValueError, match="invalid p-value"):
        calibrate_cusum_threshold(seqs, clean_budget=0.01, horizon=2)
    mon = _cusum(h=2.0)
    with pytest.raises(ValueError, match="invalid p-value"):
        mon.observe_report(_report({"E": "0.001"}))
    assert mon.batches_seen == 0


def test_mild_shift_decay_and_direction_flip_pins():
    # SPEC section 18: typical p above ~0.37 loses evidence each
    # batch and may never alarm; two-sided p can alarm on flips.
    mon = _cusum(h=2.0)
    for _ in range(10):
        r = mon.observe_report(_report({"E": 0.4}))
    assert not r.alarmed and r.cusum_scores["E"] == 0.0
    mon = _cusum(h=2.0)
    mon.observe_report(_report({"E": 0.01}))
    r = mon.observe_report(_report({"E": 0.01}))
    assert r.alarmed  # same small two-sided p either direction


def test_taxi_published_counts_pinned():
    path = ROOT / "eval_harness/pcusum_tlc/results-2026-12-16.json"
    if not path.exists():
        pytest.skip("private TLC eval results not in this tree")
    d = json.loads(path.read_text())
    assert d["verdict"] == {"per_mode": {"named": "no_help",
                                          "auto": "help"},
                             "overall": "helps_auto_only"}
    assert d["bars"]["named"]["B2_sustained_ni"] is False
    assert all(d["bars"]["auto"].values())
    for mode, onset_pc, onset_cum, clean_pc in (
            ("named", 283, 222, 0), ("auto", 242, 122, 2)):
        c = d["conditions"][mode]
        got_pc = sum(c[k]["p_cusum"]["detected_by10"]["k"]
                     for k in ("onset4_6", "onset7_6"))
        got_cum = sum(c[k]["cumulative_cal"]["detected_by10"]["k"]
                      for k in ("onset4_6", "onset7_6"))
        assert (got_pc, got_cum) == (onset_pc, onset_cum)
        assert c["clean"]["p_cusum"]["any_alarm"]["k"] == clean_pc
    sust = d["conditions"]["named"]["sustained6"]
    assert sust["p_cusum"]["detected_by5"]["k"] == 137
    assert sust["cumulative_cal"]["detected_by5"]["k"] == 153
    assert sust["p_cusum"]["detected_by2"]["k"] == 55
    assert sust["cumulative_cal"]["detected_by2"]["k"] == 120
