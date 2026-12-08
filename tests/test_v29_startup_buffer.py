"""v2.9 (SPEC §9-A40) mechanism tests: the start-up
buffer — buffer now, judge later. Written against
the A40 design; the switch-off arm is the control."""
import numpy as np
import pandas as pd

from radstack import LayeredDetector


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


def _series_len(det):
    st = det.layer2_calibration_["temporal"]["statistics"]
    return st["('slice_mean', 'a', 'y')"]["n_points"]


def test_buffer_defers_then_admits_clean_wholesale():
    det = _fit(_detector(experimental_startup_buffer_batches=5))
    rng = np.random.default_rng(1)
    n0 = _series_len(det)
    rets = []
    for _ in range(5):
        f = _frame(rng, 10.0)
        rets.append(det.admit(f, det.score(f)))
    # Every in-window call returns False (deferred),
    # and by the fifth the judgement has run: the
    # clean buffer was replayed and admitted.
    assert rets == [False] * 5
    assert det._startup_judged
    log = det.admission_log_
    assert len(log) == 5
    assert all(e["admitted"] for e in log), log
    assert _series_len(det) > n0
    # Post-window: the normal path decides.
    f = _frame(rng, 10.0)
    r = det.admit(f, det.score(f))
    assert r == det.admission_log_[-1]["admitted"]


def test_buffer_excises_a_ramp_from_the_trip_batch():
    det = _fit(_detector(experimental_startup_buffer_batches=6))
    rng = np.random.default_rng(1)
    # Slice a ramps +2.0 per batch (batch sd of the
    # mean ~0.065: an unmistakable drift) from the
    # first scored batch.
    for i in range(6):
        f = _frame(rng, 10.0 + 2.0 * (i + 1))
        det.admit(f, det.score(f))
    assert det._startup_judged
    log = det.admission_log_
    excised = [e for e in log if e.get("startup_excised")]
    admitted = [e for e in log if e["admitted"]]
    assert excised, log
    assert len(admitted) + len(excised) <= 6
    assert any(e.get("event") == "startup_buffer_excised"
               for e in det.ledger_events_)


def test_buffer_off_by_default():
    det = _fit(_detector())
    rng = np.random.default_rng(1)
    f = _frame(rng, 10.0)
    det.admit(f, det.score(f))
    assert not det._startup_buffer
    assert not any(e.get("startup_buffered")
                   for e in det.admission_log_)


def test_ramp_absorbed_more_without_buffer():
    # The item-4 contrast in miniature: the same
    # ramp, judged in real time, moves the trend
    # centre further than the buffered judgement
    # allows.
    # A slow ramp (+0.15/batch against a batch-mean
    # sd of ~0.065): slow enough to be admitted
    # batch-by-batch in real time, which is exactly
    # the absorption regime.
    mus = [10.0 + 0.15 * (i + 1) for i in range(6)]
    mus += [mus[-1]] * 4
    centres = {}
    for name, kw in (("off", {}),
                     ("on", {"experimental_startup_buffer_batches": 6})):
        det = _fit(_detector(**kw))
        rng = np.random.default_rng(1)
        for mu in mus:
            f = _frame(rng, mu)
            det.admit(f, det.score(f))
        st = det.layer2_calibration_["temporal"]["statistics"]
        rec = st["('slice_mean', 'a', 'y')"]
        centres[name] = rec["intercept"] + rec["slope"] * 15
    assert centres["on"] < centres["off"]
