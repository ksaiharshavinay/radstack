"""Layer 2 (statistical) tests: conformal slice-mean monitoring with BH
localisation, the slice-volume statistic (SPEC §9-A2), the API contract,
and the rolling-calibration drift fix."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radstack import LayeredDetector, ScoreReport
from conftest import PARTITION, TARGET, make_detector, make_frame


def test_statistical_findings_carry_adjusted_p(detector, clean_frame):
    report = detector.score(clean_frame)
    stat = [f for f in report.findings if f.layer == "statistical"]
    assert stat, "expected statistical findings"
    for f in stat:
        assert f.p_value is not None
        assert f.threshold is None
    assert {f.statistic for f in stat} == {"slice_mean", "slice_volume"}


def test_mean_shift_flags_only_the_shifted_slice(detector):
    frame = make_frame(np.random.default_rng(21), n=500)
    frame.loc[frame[PARTITION] == "a", TARGET] += 1.5  # 1.5 SD mean shift
    report = detector.score(frame)
    flagged = report.flagged_by("statistical")
    assert "a" in flagged
    assert "b" not in flagged


def test_volume_statistic_flags_duplicated_slice(detector):
    # Duplicating half of slice a's rows moves its share 0.50 -> 0.60:
    # the volume statistic alone must catch this D-D analog (§9-A2).
    frame = make_frame(np.random.default_rng(22), n=500)
    a_rows = frame[frame[PARTITION] == "a"]
    defected = pd.concat([frame, a_rows.sample(frac=0.5, random_state=1)],
                         ignore_index=True)
    report = detector.score(defected)
    hits = [f for f in report.findings
            if f.layer == "statistical" and f.statistic == "slice_volume"
            and f.slice == "a"]
    assert hits and hits[0].flagged


def test_api_contract(reference, clean_frame):
    det = make_detector()
    with pytest.raises(RuntimeError):
        det.score(clean_frame)
    assert det.fit(reference) is det
    report = det.score(clean_frame)
    assert isinstance(report, ScoreReport)
    assert report.n_rows_input == len(clean_frame)
    assert report.clean or report.any_flag  # structure, not a verdict
    det.update(clean_frame)  # must not raise
    with pytest.raises(ValueError):
        det.update(clean_frame.assign(extra=1.0))


def _layer2_flagged(report) -> bool:
    return any(f.flagged for f in report.findings if f.layer == "statistical")


def test_rolling_calibration_tracks_drift():
    """Clean stream, slowly drifting mean. A frozen detector's Layer-2
    flag rate must inflate; a rolling detector (update on frames Layer 2
    accepts) must stay near nominal. This is the P2 drift fix, tested —
    on Layer 2, the layer that carries calibration; Layer 1 rule
    baselines are frozen by design (SPEC §9-A1) and are not measured
    here."""
    # Drift is slow per frame (0.01 SD) but cumulative (0.30 SD over the
    # stream): a rolling buffer a few frames deep lags by ~0.03 SD and
    # tracks, while frozen calibration ends up 4+ SDs stale. (An earlier
    # parametrisation with 3x the drift and a 10-frame-deep buffer put
    # the steady-state lag at the flag threshold itself — the test now
    # separates "tracks slow drift" from that knife-edge on purpose.)
    rng = np.random.default_rng(2026)
    reference = make_frame(rng, n=2_000)
    n_frames, drift_per_frame = 30, 0.01
    stream = [make_frame(rng, n=400,
                         mean_a=10.0 + drift_per_frame * (i + 1),
                         mean_b=20.0 + drift_per_frame * (i + 1))
              for i in range(n_frames)]

    frozen = make_detector(window_size=400, recalibrate_every=10 ** 9)
    frozen.fit(reference)
    frozen_flags = [_layer2_flagged(frozen.score(f)) for f in stream]

    rolling = make_detector(window_size=400, recalibrate_every=1)
    rolling.fit(reference)
    rolling_flags = []
    for f in stream:
        report = rolling.score(f)
        flagged = _layer2_flagged(report)
        rolling_flags.append(flagged)
        if not flagged:
            rolling.update(f)

    frozen_late = float(np.mean(frozen_flags[-10:]))
    rolling_rate = float(np.mean(rolling_flags))
    assert frozen_late >= 0.5, f"frozen detector should inflate, got {frozen_late}"
    assert rolling_rate <= 0.25, f"rolling detector should track, got {rolling_rate}"
