"""Generate lossless masks from a folder of RGB images."""
import argparse
from pathlib import Path

import cv2
from pipeline import preprocess


def generate(source, output):
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError("Choose a separate output directory")
    files = sorted(p for p in source.rglob("*") if p.suffix.lower() in {".png", ".jpeg", ".jpg"})
    if not files:
        raise ValueError("No input images")
    output.mkdir(parents=True, exist_ok=False)
    for path in files:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if bgr is None:
            raise ValueError(path)
        dest = output / path.relative_to(source).with_suffix(".png")
        dest.parent.mkdir(exist_ok=True, parents=True)
        mask = preprocess(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        if dest.exists() or not cv2.imwrite(str(dest), mask, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise IOError(dest)
    print(f"Saved {len(files)} masks to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    generate(args.source, args.output)
