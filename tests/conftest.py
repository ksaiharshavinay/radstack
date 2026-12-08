"""Shared synthetic-data factory for the radstack tests.

Two slices ("a", "b"), a well-behaved target, a secondary column, a
zero-inflated column (MAD = IQR = 0 within slices — the A3 guard case),
and a categorical column.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from radstack import LayeredDetector

PARTITION = "grp"
TARGET = "y"
SECONDARY = "x2"


def make_frame(rng: np.random.Generator, n: int = 1_000,
               mean_a: float = 10.0, mean_b: float = 20.0) -> pd.DataFrame:
    half = n // 2
    grp = np.array(["a"] * half + ["b"] * (n - half))
    y = np.concatenate([rng.normal(mean_a, 1.0, half),
                        rng.normal(mean_b, 1.0, n - half)])
    x2 = np.concatenate([rng.normal(100.0, 5.0, half),
                         rng.normal(100.0, 5.0, n - half)])
    zeros = (rng.random(n) < 0.03).astype(float)  # 97% zeros -> MAD=IQR=0
    cat = rng.choice(["u", "v"], size=n)
    return pd.DataFrame({PARTITION: grp, TARGET: y, SECONDARY: x2,
                         "zeros": zeros, "cat": cat})


def make_detector(**kw) -> LayeredDetector:
    params = dict(partition_col=PARTITION, target_col=TARGET, alpha=0.01,
                  window_size=500, n_windows=500, seed=7)
    params.update(kw)
    return LayeredDetector(**params)


@pytest.fixture(scope="module")
def reference() -> pd.DataFrame:
    return make_frame(np.random.default_rng(42), n=4_000)


@pytest.fixture(scope="module")
def detector(reference) -> LayeredDetector:
    return make_detector().fit(reference)


@pytest.fixture()
def clean_frame() -> pd.DataFrame:
    return make_frame(np.random.default_rng(123), n=500)
