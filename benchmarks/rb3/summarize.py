"""Print mean and linear P95 latency from the original CPU frame timings."""
from pathlib import Path
import csv
from collections import defaultdict
import numpy as np

samples = defaultdict(list)
with Path(__file__).with_name("frame_timings.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["phase"] != "warmup":
            samples[row["dataset"], row["mode"]].append(int(row["latency_ns"])/1e6)
for (dataset, mode), values in sorted(samples.items()):
    assert len(values) == 100
    print(f"{dataset},{mode},{np.mean(values):.6f},{np.percentile(values,95):.6f}")
