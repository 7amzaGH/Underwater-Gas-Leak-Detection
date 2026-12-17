"""Export LCC candidates for a single external release at a study percentile."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evaluation"))
from model_adapters import LargestComponent
import predict
sys.path.insert(0, str(ROOT))
from preprocessing.pipeline import preprocess


def create(args):
    adapter = LargestComponent(args.project, "binary")
    adapter.preprocess = lambda rgb: preprocess(rgb, PERCENTILE)
    adapter.metadata["percentile"] = PERCENTILE
    return adapter


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("percentile", type=int, choices=[80,85,90])
    args = parser.parse_args()
    PERCENTILE = args.percentile
    args.model = "lcc"
    args.plugin = "__main__:create"
    args.project = ROOT
    args.warmup, args.batch_size, args.limit = 0, 1, None
    predict.run(args)
