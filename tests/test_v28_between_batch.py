"""v2.8 (SPEC §9-A39) mechanism tests: between-batch
pricing of the Layer-1 report gates and of the
admission screen's constant-key veto. Written
against the A39 design; the switch-off arms are
the controls."""
import numpy as np
import pandas as pd

from radstack import LayeredDetector


def _detector(**kw):
    base = dict(partition_col="part", target_col="y", alpha=0.01,
                window_size=4000, seed=3, clean_budget=0.02,
                temporal_min_batches=6)
    base.update(kw)
    return LayeredDetector(**base)


def _frame(rng, c_a=7.0, p_x=0.5, n=60):
    rows = []
    for s in ("a", "b", "c"):
        for v in rng.normal(20.0, 0.5, size=n):
            rows.append({"part": s, "y": float(v),
                         "c": c_a if s == "a" else 7.0,
                         "cat": "x" if rng.random() < p_x else "y"})
    return pd.DataFrame(rows)


def _fit(det, frames):
    cal = pd.concat(frames, ignore_index=True)
    cal["batch"] = np.repeat([f"b{i}" for i in range(len(frames))],
                             [len(f) for f in frames])
    det.fit(cal, batch_col="batch")
    return det


def _flicker_frames(rng):
    # Slice a's column c: level 7 in 8 calibration
    # batches, 8 in 2 — pooled median 7, pooled MAD 0
    # (a constant key), per-batch excursion 1.
    return [_frame(rng, c_a=(8.0 if i in (3, 7) else 7.0))
            for i in range(10)]


def _gate_rules(entry):
    return [v["rule"] for v in entry.get("gate_violations", [])]


def test_veto_price_records_calibration_excursion():
    rng = np.random.default_rng(0)
    det = _fit(_detector(experimental_screen_priced_veto=True),
               _flicker_frames(rng))
    assert ("a", "c") in det._constant_median_keys
    assert det._veto_price[("a", "c")] == 1.0
    # Slices b and c never move: price 0.
    assert det._veto_price[("b", "c")] == 0.0


def test_priced_veto_admits_routine_excursion_vetoes_beyond():
    rng = np.random.default_rng(0)
    det = _fit(_detector(experimental_screen_priced_veto=True,
                         experimental_shadow_level_k=10),
               _flicker_frames(rng))
    routine = _frame(rng, c_a=8.0)
    det.admit(routine, det.score(routine))
    rules = _gate_rules(det.admission_log_[-1])
    assert not any(r.startswith("exact_change") for r in rules), rules
    beyond = _frame(rng, c_a=12.0)
    det.admit(beyond, det.score(beyond))
    rules = _gate_rules(det.admission_log_[-1])
    assert any(r == "exact_change_priced" for r in rules), rules


def test_unpriced_veto_still_exact_on_routine_excursion():
    rng = np.random.default_rng(0)
    det = _fit(_detector(experimental_shadow_level_k=10),
               _flicker_frames(rng))
    routine = _frame(rng, c_a=8.0)
    det.admit(routine, det.score(routine))
    rules = _gate_rules(det.admission_log_[-1])
    assert any(r.startswith("exact_change") for r in rules), rules


def test_priced_veto_truly_constant_key_stays_exact():
    rng = np.random.default_rng(0)
    frames = [_frame(rng) for _ in range(10)]
    det = _fit(_detector(experimental_screen_priced_veto=True,
                         experimental_shadow_level_k=10), frames)
    assert det._veto_price[("a", "c")] == 0.0
    moved = _frame(rng, c_a=7.5)
    det.admit(moved, det.score(moved))
    rules = _gate_rules(det.admission_log_[-1])
    assert any(r.startswith("exact_change") for r in rules), rules


def _median_flag(det, frame):
    rep = det.score(frame)
    f = [x for x in rep.findings if x.statistic == "slice_median"
         and x.slice == "a" and x.column == "c"]
    assert f, "no (a, c) median finding"
    return f[0].flagged


def test_between_batch_pricing_suppresses_routine_flags():
    # Fit-time: the batch price of the flickering key
    # is the q95 of the calibration batches' own
    # changes (here exactly the excursion, 1.0).
    # Score-time: a finding flags only above
    # max(threshold, price) — exercised with an
    # injected price, since on this construction the
    # ladder's own price already covers the flicker.
    rng = np.random.default_rng(0)
    frames = _flicker_frames(rng)
    off = _fit(_detector(), frames)
    on = _fit(_detector(layer1_between_batch_pricing=True), frames)
    assert on._l1_batch_price[("slice_median", "a", "c")] == 1.0
    # Control: a change of 4 flags without pricing
    # (the ladder's own price for this key is 3.26).
    assert _median_flag(off, _frame(rng, c_a=11.0)) is True
    # With a fit-frozen price of 5, the same change
    # does not flag; a change of 7 still does.
    on._l1_batch_price[("slice_median", "a", "c")] = 5.0
    assert _median_flag(on, _frame(rng, c_a=11.0)) is False
    assert _median_flag(on, _frame(rng, c_a=14.0)) is True


def test_between_batch_price_frozen_at_fit():
    rng = np.random.default_rng(0)
    frames = _flicker_frames(rng)
    det = _fit(_detector(layer1_between_batch_pricing=True), frames)
    before = dict(det._l1_batch_price)
    for f in frames:
        det.admit(f, det.score(f))
    assert det._l1_batch_price == before


def test_between_batch_pricing_never_lowers_a_threshold():
    # A39's clause: the price only ever raises the
    # effective threshold. A change of 2 sits above
    # the fit price (1.0) but below the ladder's own
    # threshold (3.26): it must not flag with pricing
    # on, exactly as it does not without.
    rng = np.random.default_rng(0)
    frames = _flicker_frames(rng)
    off = _fit(_detector(), frames)
    on = _fit(_detector(layer1_between_batch_pricing=True), frames)
    batch = _frame(rng, c_a=9.0)
    assert _median_flag(off, batch) is False
    assert _median_flag(on, batch) is False


def test_between_batch_pricing_still_flags_extreme():
    rng = np.random.default_rng(0)
    frames = _flicker_frames(rng)
    det = _fit(_detector(layer1_between_batch_pricing=True), frames)
    # A level far outside the calibration excursion
    # range still flags.
    assert _median_flag(det, _frame(rng, c_a=12.0)) is True
