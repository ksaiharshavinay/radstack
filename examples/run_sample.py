"""Run radstack end to end on the synthetic sample dataset.

    pip install -e .          # from the repository root
    python examples/run_sample.py

Smaller demo scale, clearly labelled: batches of 2,500 policies
and a 12,000-policy reference, not the measured insurance recipe
(10,000-policy batches, 60,000-policy reference). The sample
claim rates are also higher than a typical motor portfolio so a
small batch still has enough claims per segment. This example
shows the mechanics and the output shape; it is not evidence
about detection rates. See the README insurance section for the
measured numbers and their limits.

What happens: fit on the reference split, score one clean batch
(expect no flags), then feed three batches where Area E's claim
rate is doubled into AccumulationMonitor. One batch never alarms
by design; the alarm needs accumulated evidence from batch 2
onward.
"""
from pathlib import Path

import pandas as pd

from radstack import AccumulationMonitor, LayeredDetector

DATA = Path(__file__).with_name("sample_policies.csv")
COLUMNS = ["policy_id", "Area", "ClaimNb", "Exposure",
           "VehAge", "DrivAge", "VehGas"]


def main():
    data = pd.read_csv(DATA)
    reference = data[data["split"] == "reference"][COLUMNS]
    clean = data[data["split"] == "clean_batch"][COLUMNS]
    shifted = [data[data["split"] == f"shifted_batch_{i}"][COLUMNS]
               for i in (1, 2, 3)]

    det = LayeredDetector(
        partition_col="Area",      # slice / segment column
        target_col="ClaimNb",      # numeric target monitored
        window_size=2_500,         # demo batch size
        l2_min_cal_events=30, l2_min_frame_rows=50,
        l2_min_frame_events=25, l2_max_tail_ratio=5.0,
        slice_mean_winsorise=False,  # count targets
        duplicate_keys=("policy_id",),
        keys_monitored=False,      # IDs are keys, not data to watch
    ).fit(reference)
    print(f"reference: {len(reference)} policies, "
          f"segments {sorted(reference['Area'].unique())}")

    report = det.score(clean)
    print(f"clean batch: {len(clean)} policies, "
          f"any_flag={report.any_flag}, "
          f"flagged slices={sorted(report.flagged_slices)}")

    monitor = AccumulationMonitor(det)  # threshold 0.001, horizon 10
    for i, batch in enumerate(shifted, start=1):
        result = monitor.observe(batch)
        print(f"shifted batch {i}: alarmed={result.alarmed}, "
              f"first alarmed={result.first_alarmed_segments}, "
              f"combined p for Area E="
              f"{result.combined_p.get('E'):.3g}, "
              f"missing segments={result.missing_segments}")


if __name__ == "__main__":
    main()
