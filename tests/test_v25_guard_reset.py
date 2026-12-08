"""v2.5 failing-first tests (SPEC §9-A36, C-V25-1).

A36's guard arms. Arm F (shipped, A17): the drift
guard re-baselines only on a forced admission. Arm A:
with ``experimental_guard_reset_on_admission`` on, a
screen-admission while a guard trip is outstanding
(no re-baseline since the trip) also re-baselines —
the residual CUSUM that survives a trip until the
sums decay back under h is cleared at the first
admission the screens accept, instead of sitting a
hair under the threshold and re-tripping on the
next small deviation.

The construction: a guard with h=3.0 and a short
burst of moderately deviating batches (+0.09 on
slice a, deviation ~3 < admission_z 6, so the burst
passes the gates and the deviation screen and only
the guard binds once tripped). The burst trips the
guard on its last batch; the next clean batch's own
update brings the sums back under h, so it is
screen-admitted with residual sums in (0, h] and a
trip outstanding. The arms differ exactly there.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from radstack import LayeredDetector

PARTITION, TARGET, BATCH = "grp", "y", "batch"
DAY0 = pd.Timestamp("2024-01-01")
N_ROWS = 4_000


def _make(u: int, mean_a: float, seed: int = 20261207):
    rng = np.random.default_rng(seed + 104729 * u)
    half = N_ROWS // 2
    df = pd.DataFrame({
        PARTITION: ["a"] * half + ["b"] * (N_ROWS - half),
        TARGET: np.concatenate([
            rng.normal(mean_a, 1.0, half),
            rng.normal(20.0, 1.0, N_ROWS - half)]),
        "x2": rng.normal(100.0, 5.0, N_ROWS)})
    df[BATCH] = str((DAY0 + pd.Timedelta(days=u)).date())
    return df


def _detector(**kw):
    params = dict(partition_col=PARTITION, target_col=TARGET,
                  alpha=0.01, window_size=N_ROWS, n_windows=200,
                  seed=3, recalibrate_every=5,
                  drift_guard_h=3.0, drift_guard_k=0.5)
    params.update(kw)
    return LayeredDetector(**params)


def _fit(det, n_cal: int = 30):
    cal = pd.concat([_make(u, 10.0) for u in range(n_cal)],
                    ignore_index=True)
    det.fit(cal, batch_col=BATCH)
    return det


def _run(det, levels):
    """Score+admit one batch per level; return
    [(entry, guard-state snapshot after the call)]."""
    out = []
    for i, lv in enumerate(levels):
        frame = _make(100 + i, lv).drop(columns=[BATCH])
        rep = det.score(frame)
        det.admit(frame, rep)
        state = {k: list(v)
                 for k, v in det.drift_guard_state_.items()}
        out.append((det.admission_log_[-1], state))
    return out


# A burst of +0.09 on slice a (deviation ~3 in the
# guard's units, under the deviation screen), then
# back to the fit level.
LEVELS = [10.0] * 3 + [10.09] * 3 + [10.0] * 14


def _first_screen_admission_after_trip(steps):
    tripped_seen = False
    for entry, state in steps:
        if entry.get("drift_guard_tripped"):
            tripped_seen = True
        elif tripped_seen and entry["admitted"] \
                and not entry["forced"]:
            return entry, state
    return None, None


def test_reset_on_admission_clears_outstanding_trip():
    det = _fit(_detector(experimental_guard_reset_on_admission=True))
    steps = _run(det, LEVELS)
    entry, state = _first_screen_admission_after_trip(steps)
    assert entry is not None, "construction must reach a post-trip admission"
    assert entry.get("drift_guard_rebased") is True
    assert all(s == [0.0, 0.0] for s in state.values())


def test_default_keeps_residual_sums():
    det = _fit(_detector())  # switch off: the shipped rule
    steps = _run(det, LEVELS)
    entry, state = _first_screen_admission_after_trip(steps)
    assert entry is not None, "construction must reach a post-trip admission"
    assert "drift_guard_rebased" not in entry
    assert any(s != [0.0, 0.0] for s in state.values())


def test_forced_admission_resets_under_both_settings():
    for kw in ({}, {"experimental_guard_reset_on_admission": True}):
        det = _fit(_detector(**kw))
        # A sustained large shift: everything is rejected
        # (guard and deviation), so the anti-freeze rule
        # force-admits at the gap and re-baselines.
        steps = _run(det, [14.0] * 12)
        forced = [e for e, _s in steps if e["forced"] and e["admitted"]]
        assert forced and forced[0].get("drift_guard_rebased") is True


def test_switch_inert_when_guard_never_trips():
    # h=50 puts the trip out of clean noise's reach by
    # construction — the premise this test pins.
    logs = []
    for kw in ({}, {"experimental_guard_reset_on_admission": True}):
        det = _fit(_detector(drift_guard_h=50.0, **kw))
        logs.append(_run(det, [10.0] * 12))
    assert not any(e.get("drift_guard_tripped")
                   for log in logs for e, _s in log)
    strip = lambda log: [(e["admitted"], e["forced"]) for e, _s in log]
    assert strip(logs[0]) == strip(logs[1])
    assert all("drift_guard_rebased" not in e
               for log in logs for e, _s in log)
