"""Generate the synthetic radstack sample dataset.

The data is invented in this file with a fixed seed: no real
policies, no employer data, and no external dataset. It is
released with radstack under Apache-2.0.

Shape: one row per synthetic policy.
  split      reference / clean_batch / shifted_batch_1..3
  policy_id  synthetic unique key (duplicate-detection key)
  Area       slice (partition) column, six segments A-F
  ClaimNb    target column, claim count per policy (Poisson)
  Exposure   numeric column, years of cover in (0.5, 1.0]
  VehAge     numeric column, vehicle age in years
  DrivAge    numeric column, driver age in years
  VehGas     categorical column, Petrol / Diesel

Base claim rates by Area: A 0.10, B 0.11, C 0.12, D 0.13,
E 0.14, F 0.09 claims per policy. These rates are higher than a
typical motor portfolio so that a small demo batch still contains
enough claims per segment. In the three shifted batches, Area E's
rate is doubled (0.14 -> 0.28) and nothing else changes.
"""
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 20261215
AREAS = np.array(list("ABCDEF"))
RATES = dict(zip(AREAS, [0.10, 0.11, 0.12, 0.13, 0.14, 0.09]))


def make_batch(rng, split, n, start_id, shift_area_e=False):
    area = rng.choice(AREAS, size=n)
    lam = np.array([RATES[a] for a in area], dtype=float)
    if shift_area_e:
        lam = np.where(area == "E", lam * 2.0, lam)
    return pd.DataFrame({
        "split": split,
        "policy_id": np.arange(start_id, start_id + n),
        "Area": area,
        "ClaimNb": rng.poisson(lam),
        "Exposure": rng.uniform(0.5, 1.0, n).round(3),
        "VehAge": rng.integers(0, 15, n),
        "DrivAge": rng.integers(20, 75, n),
        "VehGas": rng.choice(["Petrol", "Diesel"], size=n,
                              p=[0.7, 0.3]),
    })


def main():
    rng = np.random.default_rng(SEED)
    frames = [
        make_batch(rng, "reference", 12_000, 1),
        make_batch(rng, "clean_batch", 2_500, 100_001),
    ]
    for i in range(3):
        frames.append(make_batch(
            rng, f"shifted_batch_{i + 1}", 2_500,
            200_001 + i * 10_000, shift_area_e=True))
    out = Path(__file__).with_name("sample_policies.csv")
    pd.concat(frames, ignore_index=True).to_csv(out, index=False)
    print(f"wrote {out} ({sum(len(f) for f in frames)} rows)")


if __name__ == "__main__":
    main()
