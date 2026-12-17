"""Reproduce paired Cijevi recall and FPR intervals from the seven-group counts."""
import argparse
import csv
from itertools import combinations
from pathlib import Path
import numpy as np


def intervals(path, draws=10000):
    with path.open(encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    groups = sorted({r["group"] for r in rows})
    ids = np.random.default_rng(42).integers(0, len(groups), (draws,len(groups)))
    results = {}
    for method in sorted({r["model"] for r in rows}):
        cutoff = 0.05 if method == "LCC" else 0.50
        records = {r["group"]: r for r in rows if r["model"] == method and float(r["cutoff"]) == cutoff}
        counts = np.array([[int(records[g][k]) for k in ("tp","fn","fp","tn")] for g in groups])
        tp,fn,fp,tn = counts[ids].sum(axis=1).T
        results[method] = dict(recall=tp/(tp+fn), fpr=fp/(fp+tn))
    for left,right in combinations(results,2):
        for metric in ("recall","fpr"):
            low,high = np.quantile(results[left][metric]-results[right][metric], [.025,.975])
            print(f"{left} minus {right}, {metric}: [{low:.5f}, {high:.5f}]")


if __name__ == "__main__":
    intervals(Path(__file__).with_name("cijevi_groups.csv"))
