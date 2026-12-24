"""Score one archived prediction export with the recovered portable evaluator."""
import argparse
import gzip
import json
from pathlib import Path

from metrics import classification, coco, invalid_summary, localization


def read_export(path):
    opener = gzip.open if path.suffix == ".gz" else open
    images = []
    header = footer = None
    with opener(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            record = json.loads(line)
            kind = record.get("type")
            if footer is not None:
                raise ValueError("Unexpected data after the completion record")
            if kind == "run" and header is None and not images:
                header = record
                if header.get("partial"):
                    raise ValueError("Partial exports are outside this comparison")
            elif kind == "complete" and header is not None:
                footer = record
            elif kind == "timing" and header is not None:
                continue
            elif kind == "image" or (kind is None and header is None):
                images.append(record)
            else:
                raise ValueError(f"Unexpected record type: {kind!r}")
    ids = [r["image_id"] for r in images]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError("Empty export or duplicate image IDs")
    if header and (footer is None or len(ids) != footer["images"]
                   or len(ids) != header["expected_images"]
                   or [r["order"] for r in images] != list(range(len(ids)))):
        raise ValueError("Incomplete export or unexpected frame order")
    if any(d.get("category_id") != 1 for r in images for d in r["predictions"]):
        raise ValueError("Unsupported prediction category")
    return header, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1")
    metadata, images = read_export(args.predictions)
    print(json.dumps({
        "source": args.predictions.name,
        "export_metadata": metadata,
        "classification": classification(images, threshold=args.threshold),
        "coco": coco(images),
        "localization": localization(images, threshold=args.threshold),
        "invalid_predictions": invalid_summary(images),
    }, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
