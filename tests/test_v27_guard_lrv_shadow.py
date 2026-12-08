"""v2.7 (SPEC §9-A38) mechanism tests: long-run-
variance guard pricing and the predominant shadow
level. Written failing-first against v2.6 code."""
import numpy as np
import pandas as pd

from radstack import LayeredDetector

SLICES = ["a", "b", "c"]


def _frame(rng, mu_a, n_a=60, n_b=60, n_c=60, c_a=7.0):
    rows = []
    for s, mu, n, c in (("a", mu_a, n_a, c_a), ("b", 20.0, n_b, 7.0),
                        ("c", 30.0, n_c, 7.0)):
        for v in rng.normal(mu, 0.5, size=n):
            rows.append({"part": s, "y": float(v), "c": c})
    return pd.DataFrame(rows)


def _detector(**kw):
    base = dict(partition_col="part", target_col="y", alpha=0.01,
                window_size=4000, seed=3, clean_budget=0.02,
                temporal_min_batches=6)
    base.update(kw)
    return LayeredDetector(**base)


def _series(det, mus, seed):
    """Fit on the first 10 batch means, then admit the
    rest; mus is the per-batch slice-a target mean."""
    rng = np.random.default_rng(seed)
    frames = [_frame(rng, mu) for mu in mus]
    cal = pd.concat(frames[:10], ignore_index=True)
    cal["batch"] = np.repeat([f"b{i}" for i in range(10)],
                             [len(f) for f in frames[:10]])
    det.fit(cal, batch_col="batch")
    for f in frames[10:]:
        det.admit(f, det.score(f))
    return det.admission_log_


def _ar_mus(rho, n, seed, sd=1.6):
    rng = np.random.default_rng(seed)
    u, out = 0.0, []
    for _ in range(n):
        u = rho * u + rng.normal(0.0, sd * np.sqrt(1 - rho ** 2))
        out.append(10.0 + u)
    return out


def _trips(entries):
    return sum(1 for e in entries if e.get("drift_guard_tripped"))


def test_lrv_estimates_above_floor_on_autocorrelated_fit():
    # A dependence-dominant regime (this
    # construction's own consumed lag-1 ~ 0.9;
    # Power's consumed lag-1 is 0.07-0.44).
    det = _detector(experimental_guard_self_pricing=True)
    _series(det, _ar_mus(0.85, 40, 11, sd=3.0), 5)
    widen = det._guard_widen
    assert widen, "no widening estimates recorded"
    key = ("slice_mean", "a", "y")
    assert widen[key] > 1.5, (
        f"AR(1) rho=0.85 input should price widening > 1.5, "
        f"got {widen.get(key)}")


def test_lrv_guard_trips_less_on_autocorrelated_stream():
    mus = _ar_mus(0.85, 70, 21, sd=3.0)
    on = _detector(experimental_guard_self_pricing=True)
    off = _detector()
    e_on = _series(on, mus, 6)
    e_off = _series(off, mus, 6)
    assert _trips(e_off) > 0, "construction must trip the raw guard"
    assert _trips(e_on) < _trips(e_off), (
        f"self-pricing should cut guard trips on autocorrelated "
        f"input: on={_trips(e_on)} off={_trips(e_off)}")


def test_lrv_near_one_on_iid_history():
    # The pricing control (A38 correction 3): feed the
    # estimator 120 iid N(0,1) consumed deviations
    # through the real guard path; the widening it
    # prices for that key must stay in [1.0, 1.4].
    from collections import deque

    det = _detector(experimental_guard_self_pricing=True)
    _series(det, _ar_mus(0.0, 20, 13), 8)
    key = ("slice_mean", "a", "y")
    rng = np.random.default_rng(41)
    det._guard_z_history[key] = deque(
        rng.normal(0.0, 1.0, size=120), maxlen=120)
    f = _frame(np.random.default_rng(3), 10.0)
    det.admit(f, det.score(f))
    assert 1.0 <= det._guard_widen[key] <= 1.4, (
        f"iid history should price widening near 1, got "
        f"{det._guard_widen.get(key)}")


def test_lrv_off_records_nothing():
    det = _detector()
    _series(det, _ar_mus(0.7, 20, 13), 8)
    assert det._guard_widen == {}
    assert det._guard_z_history == {}


# ------------------------------------------------ predominant shadow

def _shadow_detector(**kw):
    base = dict(partition_col="part", target_col="y", alpha=0.01,
                window_size=4000, seed=3, clean_budget=0.02,
                experimental_shadow_level_k=3)
    base.update(kw)
    return LayeredDetector(**base)


def _fit_shadow(det):
    rng = np.random.default_rng(4)
    cal = pd.concat([_frame(rng, 10.0), _frame(rng, 20.0)],
                    ignore_index=True)
    det.fit(cal)
    return det


def _run_shadow(det, c_levels):
    rng = np.random.default_rng(9)
    for c in c_levels:
        f = _frame(rng, 10.0, c_a=c)
        det.admit(f, det.score(f))
    return det.admission_log_


def _median_violations(entry):
    return [v for v in entry.get("gate_violations", [])
            if v["statistic"] == "slice_median"]


def test_predominant_shadow_adopts_flickering_level():
    # 9.0 interrupted every third batch by 7.0: no run
    # of 3 at 9.0, but 9.0 predominates (4 of 6).
    levels = [9.0, 9.0, 7.0] * 3 + [9.0, 9.0]
    on = _fit_shadow(_shadow_detector(
        experimental_shadow_predominant=True))
    e_on = _run_shadow(on, levels)
    assert on._shadow_levels.get(("a", "c")) == 9.0, (
        f"predominant level not adopted: {on._shadow_levels}")
    assert not _median_violations(e_on[-1])
    off = _fit_shadow(_shadow_detector())
    _run_shadow(off, levels)
    assert ("a", "c") not in off._shadow_levels, (
        "K-consecutive must not adopt the flickering level")


def test_predominant_shadow_never_adopts_single_excursions():
    levels = [11.0] * 6 + [30.0] + [11.0] * 6 + [30.0] + [11.0] * 4
    det = _fit_shadow(_shadow_detector(
        experimental_shadow_predominant=True))
    entries = _run_shadow(det, levels)
    assert 30.0 not in det._shadow_levels.values()
    exc = [e for e, c in zip(entries, levels) if c == 30.0]
    assert exc and all(_median_violations(e) for e in exc), (
        "single-batch excursions must keep their veto")
