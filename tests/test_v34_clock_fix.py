"""v2.14 failing-first tests (SPEC §9-A45).

Loop 4 round 4 (D3): the start-up buffer's clock
defect. Excised batches consumed no time index:
after a judgement with excision, next_t lagged
the true stream position by the excision count
for the rest of the stream. A45 fixes it as a
plain defect: excised batches consume their
index (next_t = t0 + W after any judgement).

These tests pin:
  1. after a judgement with excision, next_t
     equals the fit length plus the full window,
     and the next scored batch is logged at that
     t (and the one after at t + 1);
  2. with no excision, next_t is exactly the
     pre-fix value (the fix is a no-op there);
  3. the excised batches themselves stay
     unadmitted (the fix moves the clock only).
"""
from __future__ import annotations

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


def test_excised_batches_consume_their_time_index():
    det = _fit(_detector(experimental_startup_buffer_batches=6))
    rng = np.random.default_rng(1)
    # The v29 excision scenario: slice a ramps
    # +2.0 per batch from the first scored batch.
    for i in range(6):
        f = _frame(rng, 10.0 + 2.0 * (i + 1))
        det.admit(f, det.score(f))
    assert det._startup_judged
    excised = [e for e in det.admission_log_
               if e.get("startup_excised")]
    assert excised, "the scenario must excise"
    # The clock stands at the window's true end:
    # 10 fit batches + 6 window batches.
    assert det._temporal["next_t"] == 16, det._temporal["next_t"]
    # The next scored batch is logged at t = 16,
    # and the one after at 17.
    f = _frame(rng, 10.0)
    det.admit(f, det.score(f))
    assert det.admission_log_[-1]["t"] == 16
    f = _frame(rng, 10.0)
    det.admit(f, det.score(f))
    assert det.admission_log_[-1]["t"] == 17
    assert det._temporal["next_t"] == 18


def test_no_excision_clock_unchanged():
    det = _fit(_detector(experimental_startup_buffer_batches=5))
    rng = np.random.default_rng(1)
    for _ in range(5):
        f = _frame(rng, 10.0)
        det.admit(f, det.score(f))
    assert det._startup_judged
    assert not any(e.get("startup_excised")
                   for e in det.admission_log_)
    assert det._temporal["next_t"] == 15


def test_excised_stay_unadmitted():
    det = _fit(_detector(experimental_startup_buffer_batches=6))
    rng = np.random.default_rng(1)
    for i in range(6):
        f = _frame(rng, 10.0 + 2.0 * (i + 1))
        det.admit(f, det.score(f))
    excised = [e for e in det.admission_log_
               if e.get("startup_excised")]
    assert excised and all(not e["admitted"] for e in excised)
    # Their log t values are the true positions.
    ts = sorted(e["t"] for e in excised)
    assert ts == list(range(ts[0], ts[0] + len(ts)))
    assert ts[-1] < 16
