"""Integration test on one real dataset (UCI Adult), per SPEC §7.

Uses the generality pilot's data files and split seed so the setup is
the same one the evaluation uses. Skipped if the data is absent.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from radstack import LayeredDetector

DATA_DIR = ("/home/hatch/workspace/goals/eb-1a-profile-build/files/eb1a/"
            "rad-generality-pilot-2026-12-02/data")
FEATS = ["age", "fnlwgt", "education-num", "capital-gain", "capital-loss",
         "hours-per-week"]
COLS = ["age", "workclass", "fnlwgt", "education", "education-num",
        "marital-status", "occupation", "relationship", "race", "sex",
        "capital-gain", "capital-loss", "hours-per-week", "native-country",
        "label"]


def _load_adult() -> pd.DataFrame:
    frames = []
    for fn, skip in [("adult.data", 0), ("adult.test", 1)]:
        d = pd.read_csv(os.path.join(DATA_DIR, fn), header=None, names=COLS,
                        skiprows=skip, skipinitialspace=True, na_values="?")
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    df = df.dropna(subset=["race", "hours-per-week", "age"])
    out = df[FEATS].copy()
    out["race"] = df["race"].astype(str).str.strip()
    return out


pytestmark = pytest.mark.skipif(
    not os.path.exists(os.path.join(DATA_DIR, "adult.data")),
    reason="Adult data not present")


@pytest.fixture(scope="module")
def adult_split():
    df = _load_adult()
    rng = np.random.default_rng(20261202)  # the pilot's master seed
    perm = rng.permutation(len(df))
    half = len(df) // 2
    return df.iloc[perm[:half]], df.iloc[perm[half:]]


@pytest.fixture(scope="module")
def adult_detector(adult_split):
    cal, _ = adult_split
    det = LayeredDetector(partition_col="race", target_col="hours-per-week",
                          alpha=0.01, window_size=10_000, n_windows=100,
                          seed=3)
    return det.fit(cal)


def test_adult_clean_subsample_no_duplicate_flag(adult_detector, adult_split):
    _, test = adult_split
    frame = test.sample(n=10_000, random_state=5)
    report = adult_detector.score(frame)
    hits = [f for f in report.findings
            if f.statistic == "duplicate_rate" and f.slice == "Black"]
    assert hits and not hits[0].flagged


def test_adult_duplicated_slice_is_flagged(adult_detector, adult_split):
    _, test = adult_split
    frame = test.sample(n=10_000, random_state=5)
    black = frame[frame["race"] == "Black"]
    dup = black.sample(frac=0.10, random_state=6)  # D-D analog, in-frame
    defected = pd.concat([frame, dup], ignore_index=True)
    report = adult_detector.score(defected)
    assert "Black" in report.flagged_slices
