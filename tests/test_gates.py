"""Layer 1 (gates) failing-first tests: each rule fires on its defect
class and does not fire on clean data. Layer 1 findings are rules —
they must carry a threshold and no p-value (SPEC §9-A1)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from conftest import PARTITION, SECONDARY, TARGET, make_detector, make_frame


def _findings(report, statistic, slice_=None, column=None):
    return [f for f in report.findings
            if f.statistic == statistic and f.slice == slice_
            and (column is None or f.column == column)]


def test_gates_findings_are_rules_not_tests(detector, clean_frame):
    report = detector.score(clean_frame)
    gates = [f for f in report.findings if f.layer == "gates"]
    assert gates, "expected gates findings"
    for f in gates:
        assert f.p_value is None
        assert f.threshold is not None


def test_clean_frame_fires_no_gate(detector, clean_frame):
    report = detector.score(clean_frame)
    assert not [f for f in report.findings
                if f.layer == "gates" and f.flagged], \
        [f for f in report.findings if f.layer == "gates" and f.flagged]


def test_duplicate_gate_fires_on_duplicated_slice(detector):
    frame = make_frame(np.random.default_rng(5), n=500)
    a_rows = frame[frame[PARTITION] == "a"]
    dup = a_rows.sample(frac=0.16, random_state=3)  # ~8% of slice rows copied
    defected = pd.concat([frame, dup], ignore_index=True)
    report = detector.score(defected)
    hits = _findings(report, "duplicate_rate", slice_="a")
    assert hits and hits[0].flagged
    # the untouched slice must not be blamed
    hits_b = _findings(report, "duplicate_rate", slice_="b")
    assert hits_b and not hits_b[0].flagged


def test_key_based_duplicates(detector, reference):
    # rows share an id but differ elsewhere: exact-row identity sees
    # nothing, key-based identity must fire (SPEC §9-A3).
    frame = make_frame(np.random.default_rng(9), n=500)
    frame["id"] = np.arange(len(frame))
    a_idx = frame.index[frame[PARTITION] == "a"][:60]
    frame.loc[a_idx, "id"] = 10_000  # 60 rows share one key
    keyed = make_detector(duplicate_keys=("id",)).fit(
        reference.assign(id=np.arange(len(reference))))
    report = keyed.score(frame)
    hits = _findings(report, "duplicate_rate", slice_="a")
    assert hits and hits[0].flagged
    unkeyed = make_detector().fit(reference)
    report2 = unkeyed.score(frame.drop(columns=["id"]))
    hits2 = _findings(report2, "duplicate_rate", slice_="a")
    assert hits2 and not hits2[0].flagged


def test_column_shift_gate_names_slice_and_column(detector):
    frame = make_frame(np.random.default_rng(6), n=500)
    frame.loc[frame[PARTITION] == "a", SECONDARY] *= 2.0  # D-E analog
    report = detector.score(frame)
    hits = [f for f in report.findings
            if f.statistic == "psi" and f.slice == "a"
            and f.column == SECONDARY and f.flagged]
    assert hits, "PSI rule should name slice 'a' and the shifted column"


def test_unit_gate_fires_on_unit_change(detector):
    frame = make_frame(np.random.default_rng(8), n=500)
    frame.loc[frame[PARTITION] == "a", TARGET] *= 100.0  # D-C analog
    report = detector.score(frame)
    hits = _findings(report, "slice_median", slice_="a", column=TARGET)
    assert hits and hits[0].flagged
    hits_b = _findings(report, "slice_median", slice_="b", column=TARGET)
    assert hits_b and not hits_b[0].flagged


def test_unit_gate_zero_inflated_guard(detector):
    # "zeros" is 97% zeros: MAD = IQR = 0 within slices. A clean frame
    # must not fire (no divide-by-zero blowup); a frame whose constant
    # actually changes must fire.
    clean = make_frame(np.random.default_rng(11), n=500)
    report = detector.score(clean)
    hits = _findings(report, "slice_median", slice_="a", column="zeros")
    assert hits and not hits[0].flagged
    changed = make_frame(np.random.default_rng(11), n=500)
    a_mask = changed[PARTITION] == "a"
    changed.loc[a_mask, "zeros"] = 5.0  # the constant itself moved
    report2 = detector.score(changed)
    hits2 = _findings(report2, "slice_median", slice_="a", column="zeros")
    assert hits2 and hits2[0].flagged
