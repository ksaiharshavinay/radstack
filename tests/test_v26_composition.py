"""v2.6 failing-first tests (SPEC §9-A37, C-V26-1).

The composition's three parts:

1. Constant-key shadow level — a persistent new
   level (K = 10 consecutive scored batches) is
   adopted for ADMISSION only: the exact-change
   veto lifts for that key, the report keeps
   pricing against the fit baseline, the guard
   re-baselines at adoption, and the adoption is
   recorded (log + ledger).
2. Trailing reference by calendar span — the
   window is the admitted batches inside a span
   of batch time, not a count of admissions; it
   expires, and an empty window falls back to the
   frozen reference.
3. Guard re-centring — at a re-baseline the guard
   records the accepted level's deviations as
   offsets and stops re-tripping at that level;
   with the switch off the v2.5 behaviour stands.

On v2.5 code the new parameters do not exist, so
every construction here fails at the constructor.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(u: int, mean_a: float = 10.0, c_a: float = 7.0,
          seed: int = 20261207):
    """Two slices; column c is constant within
    slice a (a constant median key) and noisy in b."""
    rng = np.random.default_rng(seed + 104729 * u)
    half = N_ROWS // 2
    df = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(mean_a, 1.0, half),
            rng.normal(20.0, 1.0, N_ROWS - half)]),
        "x2": rng.normal(100.0, 5.0, N_ROWS),
        "c": np.concatenate([
            np.full(half, c_a),
            rng.normal(50.0, 5.0, N_ROWS - half)])})
    df[BATCH] = str((DAY0 + pd.Timedelta(days=u)).date())
    return df


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5)
    params.update(kw)
    return LayeredDetector(**params)


def _fit(det, n_cal: int = 15):
    cal = pd.concat([_make(u) for u in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def _run(det, specs):
    """specs: list of kwargs for _make (u is positional)."""
    out = []
    for i, kw in enumerate(specs):
        frame = _make(100 + i, **kw).drop(columns=[BATCH])
        rep = det.score(frame)
        det.admit(frame, rep)
        out.append(det.admission_log_[-1])
    return out


def _median_violations(entry):
    return [v for v in entry.get("gate_violations", [])
            if v["statistic"] == "slice_median"
            and v["column"] == "c" and v["slice"] == "a"]


# ------------------------------------------------ shadow level

def test_shadow_adopts_after_k_persistent_batches():
    det = _fit(_detector(experimental_shadow_level_k=10))
    assert ("a", "c") in det._constant_median_keys  # premise
    entries = _run(det, [dict(c_a=9.0)] * 12)
    # Batches 1..9: the exact-change veto still binds.
    for e in entries[:9]:
        v = _median_violations(e)
        assert v and v[0]["rule"] == "exact_change", (
            f"batch judged under the wrong rule: {v}")
        assert "shadow_level_adopted" not in e
    # Batch 10: adoption — the veto lifts for this key,
    # the adoption is recorded, the guard re-baselines.
    e10 = entries[9]
    assert _median_violations(e10) == [], (
        "the adopting batch is still vetoed on the key")
    adopted = e10.get("shadow_level_adopted")
    assert adopted and adopted[0]["column"] == "c" \
        and adopted[0]["to_level"] == 9.0 \
        and adopted[0]["from_level"] == 7.0, adopted
    assert e10.get("drift_guard_rebased") is True
    events = [ev for ev in det.ledger_events_
              if ev.get("event") == "shadow_level_adopted"]
    assert events and events[0]["to_level"] == 9.0
    # Batches 11..12 at the adopted level: no veto, no
    # second adoption.
    for e in entries[10:]:
        assert _median_violations(e) == []
        assert "shadow_level_adopted" not in e
    assert det._shadow_levels[("a", "c")] == 9.0


def test_shadow_report_flag_unchanged_by_adoption():
    det = _fit(_detector(experimental_shadow_level_k=10))
    _run(det, [dict(c_a=9.0)] * 10)
    frame = _make(200, c_a=9.0).drop(columns=[BATCH])
    rep = det.score(frame)
    f = [x for x in rep.findings if x.statistic == "slice_median"
         and x.column == "c" and x.slice == "a"]
    assert f and f[0].baseline == 7.0 and f[0].value == 2.0, (
        "the report must keep pricing the change against "
        f"the fit baseline after adoption: {f}")


def test_shadow_run_restarts_and_clears():
    det = _fit(_detector(experimental_shadow_level_k=10))
    specs = ([dict(c_a=9.0)] * 5      # run of 5 at 9
             + [dict(c_a=7.0)]       # back at fit level: clears
             + [dict(c_a=9.0)] * 4   # run of 4 at 9
             + [dict(c_a=11.0)] * 9  # third level restarts: 9
             + [dict(c_a=11.0)])     # 10th at 11: adoption
    entries = _run(det, specs)
    assert not any("shadow_level_adopted" in e
                   for e in entries[:-1]), (
        "adoption fired before K consecutive batches at "
        "one level")
    adopted = entries[-1].get("shadow_level_adopted")
    assert adopted and adopted[0]["to_level"] == 11.0, adopted


def test_shadow_screen_matches_exact_change_before_adoption():
    # Before any adoption, the shadow screen must judge
    # a constant key exactly as the shipped exact-change
    # rule does — the tracker reads the fit baseline
    # from the robust baselines while the gate check
    # reads the finding's baseline; this pins the two
    # to the same verdicts (round-2 Opus review, f5).
    specs = [dict(c_a=9.0)] * 6 + [dict(c_a=7.0)] * 2 \
        + [dict(c_a=11.0)] * 3
    on = _fit(_detector(experimental_shadow_level_k=10))
    off = _fit(_detector())
    e_on = _run(on, specs)
    e_off = _run(off, specs)
    assert [bool(_median_violations(e)) for e in e_on] == \
        [bool(_median_violations(e)) for e in e_off]
    assert [(e["admitted"], e["forced"]) for e in e_on] == \
        [(e["admitted"], e["forced"]) for e in e_off]


def test_shadow_off_is_the_shipped_behaviour():
    det = _fit(_detector())  # k defaults to 0 (off)
    entries = _run(det, [dict(c_a=9.0)] * 12)
    for e in entries:
        v = _median_violations(e)
        assert v and v[0]["rule"] == "exact_change"
        assert "shadow_level_adopted" not in e
    assert det._shadow_levels == {}


def test_shadow_adoption_rebaselines_the_guard():
    det = _fit(_detector(experimental_shadow_level_k=10))
    entries = _run(det, [dict(c_a=9.0)] * 9)
    # Plant residual sums; the adopting batch must
    # clear them (re-baseline before its own update).
    for key in list(det._cusum):
        det._cusum[key] = [3.0, -2.0]
    frame = _make(109, c_a=9.0).drop(columns=[BATCH])
    det.admit(frame, det.score(frame))
    e = det.admission_log_[-1]
    assert e.get("shadow_level_adopted")
    assert e.get("drift_guard_rebased") is True
    # The planted [3.0, -2.0] must be gone; what remains
    # is the adopting batch's own update from zero
    # (one batch of noise, well under the planted sums).
    assert all(max(abs(s[0]), abs(s[1])) < 2.0
               for s in det._cusum.values()), (
        f"residual sums survived the adoption: "
        f"{det.drift_guard_state_}")


# ------------------------------------------------ trailing span

def _psi_values(rep):
    return {(f.slice, f.column): f.value for f in rep.findings
            if f.statistic == "psi"}


def test_span_first_batch_matches_frozen_when_span_covers_fit():
    on = _fit(_detector(layer1_trailing_span_batches=308))
    off = _fit(_detector())
    frame = _make(15).drop(columns=[BATCH])
    a, b = _psi_values(on.score(frame)), _psi_values(off.score(frame))
    assert a.keys() == b.keys()
    for k in a:
        assert abs(a[k] - b[k]) < 1e-9, (
            f"span window over the whole fit must price like "
            f"the fit reference at {k}: {a[k]} vs {b[k]}")
    assert on.score(frame).drift_ledger, "span mode carries no ledger"


def test_span_window_is_time_based_not_count_based():
    # drift_guard=False isolates the window mechanism:
    # the guard is a separate screen, exercised by the
    # re-centring tests and the calendar battery.
    det = _fit(_detector(layer1_trailing_span_batches=10,
                         drift_guard=False))
    for t in range(15, 25):
        frame = _make(t).drop(columns=[BATCH])
        det.admit(frame, det.score(frame))
    counts, _med = det._trailing_window()
    # next_t is 25; the window holds admitted batches
    # with t > 25 - 10, i.e. t = 16..24 — the fit
    # batches (t <= 14) have expired out of the span
    # even though only 25 batches were ever admitted.
    assert len(counts) == 9, (
        f"span window holds {len(counts)} entries, expected 9")
    assert len(det._trailing_counts) == 10  # t = 15..24 stored


def test_span_expiry_falls_back_to_frozen():
    det = _fit(_detector(layer1_trailing_span_batches=5,
                         drift_guard=False))
    off = _fit(_detector(drift_guard=False))
    for t in range(15, 20):
        frame = _make(t).drop(columns=[BATCH])
        det.admit(frame, det.score(frame))
    # Six rejected batches advance time past the span
    # without adding entries (a huge target shift is
    # rejected by every screen; the gap is 10, so no
    # forced admission intervenes).
    for t in range(20, 26):
        frame = _make(t, mean_a=60.0).drop(columns=[BATCH])
        det.admit(frame, det.score(frame))
    assert det._trailing_window() is None, (
        "the span window should be empty (inactive)")
    frame = _make(26).drop(columns=[BATCH])
    a, b = _psi_values(det.score(frame)), _psi_values(off.score(frame))
    for k in a:
        assert abs(a[k] - b[k]) < 1e-9, (
            f"empty span window must fall back to the frozen "
            f"reference at {k}: {a[k]} vs {b[k]}")


def test_span_and_count_windows_diverge_under_dense_admission():
    by_count = _fit(_detector(layer1_trailing_batches=28,
                              drift_guard=False))
    by_span = _fit(_detector(layer1_trailing_span_batches=10,
                             drift_guard=False))
    for det in (by_count, by_span):
        for t in range(15, 25):
            frame = _make(t).drop(columns=[BATCH])
            det.admit(frame, det.score(frame))
    frame = _make(25).drop(columns=[BATCH])
    a = _psi_values(by_count.score(frame))
    b = _psi_values(by_span.score(frame))
    assert max(abs(a[k] - b[k]) for k in a) > 1e-9, (
        "count and span windows priced identically under "
        "dense admission — the span is not doing anything")


# ------------------------------------------------ guard re-centring

def _run_levels(det, levels):
    out = []
    for i, lv in enumerate(levels):
        frame = _make(100 + i, mean_a=lv).drop(columns=[BATCH])
        rep = det.score(frame)
        det.admit(frame, rep)
        out.append(det.admission_log_[-1])
    return out


def test_recentering_stops_retrip_at_the_accepted_level():
    # A sustained moderate shift (deviation ~4: past
    # the guard's accumulation, under the deviation
    # screen). The guard trips, batches reject, the
    # anti-freeze rule force-admits and re-baselines.
    det = _fit(_detector(experimental_guard_recentering=True))
    entries = _run_levels(det, [10.12] * 30)
    forced_at = next(i for i, e in enumerate(entries)
                     if e["forced"] and e["admitted"])
    assert det._guard_offsets, (
        "no offsets recorded at the forced re-baseline")
    # The horizon covers every remaining batch — in
    # particular it extends past batch +15, where the
    # z-form of re-centring (fixed offsets) re-tripped
    # on the opposite side during the build (A37's
    # design correction).
    after = entries[forced_at + 1:]
    assert len(after) >= 15
    assert not any(e.get("drift_guard_tripped") for e in after), (
        "the guard re-tripped at the level its own "
        "re-baseline accepted")
    assert all(e["admitted"] for e in after), (
        "batches at the accepted level are still rejected")


def test_without_recentering_the_guard_retrips():
    det = _fit(_detector())  # shipped behaviour
    entries = _run_levels(det, [10.12] * 30)
    forced_at = next(i for i, e in enumerate(entries)
                     if e["forced"] and e["admitted"])
    assert det._guard_offsets == {}
    after = entries[forced_at + 1:]
    assert any(e.get("drift_guard_tripped") for e in after), (
        "construction premise broken: the shipped guard "
        "did not re-trip after its re-baseline")
