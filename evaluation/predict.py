"""Versioned JSONL export and batch runner."""
import gzip
import argparse
from concurrent.futures import ThreadPoolExecutor
import importlib
import json
import math
from pathlib import Path
import platform
from time import perf_counter

from datasets import Release, RELEASES, sha
from model_adapters import PROJECT, LargestComponent, M1, M2, decode


def json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    return value


def dump(value):
    return json.dumps(json_safe(value), allow_nan=False, separators=(",", ":"))


def write_record(stream, **record):
    stream.write(dump(record) + "\n")


def read_export(path):
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        data = [json.loads(line) for line in stream]
    if not data or data[0].get("type") != "run" or data[0].get("schema") != 1:
        raise ValueError("Unsupported or missing prediction schema")
    if data[-1].get("type") != "complete":
        raise ValueError("Incomplete prediction export")
    images, batches = [], []
    for record in data[1:-1]:
        if record.get("type") == "image":
            images.append(record)
        elif record.get("type") == "timing":
            batches.append(record)
        else:
            raise ValueError("Unknown export record type")
    ids = [r["image_id"] for r in images]
    timing_ids = [image_id for batch in batches for image_id in batch["image_ids"]]
    if (data[-1]["images"] != len(ids) or len(ids) != len(set(ids))
            or [r["order"] for r in images] != list(range(len(ids))) or timing_ids != ids
            or any(b["images"] != len(b["image_ids"]) for b in batches)
            or data[0]["expected_images"] != len(ids)):
        raise ValueError("Prediction membership or order mismatch")
    if data[0]["dataset"] in RELEASES and not data[0]["partial"]:
        count, positives, _, _ = RELEASES[data[0]["dataset"]]
        if len(ids) != count or sum(r["positive"] for r in images) != positives:
            raise ValueError("Prediction export disagrees with finalized release counts")
    if any(d["category_id"] != 1 for r in images for d in r["predictions"]):
        raise ValueError("Unsupported prediction category")
    return data[0], images, batches


def run(args):
    factories = {"yolov5n-rgb": M1, "faster-rcnn-rgb": M2}
    with Release(args.dataset) as release:
        rows, manifest_sha = release.index()
        if args.limit:
            rows = rows[:args.limit]
        if args.plugin:
            module, factory = args.plugin.split(":", 1)
            adapter = getattr(importlib.import_module(module), factory)(args)
        elif args.model in factories:
            adapter = factories[args.model](args.project.resolve(), args.device)
        else:
            adapter = LargestComponent(args.project.resolve(), args.model[-2:].upper())
        if release.representation not in adapter.representations:
            raise ValueError(f"{args.model} does not accept {release.representation}")
        if args.output.exists():
            raise FileExistsError(args.output)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        temp = args.output.with_suffix(args.output.suffix + ".partial")

        def load_batch(batch):
            # Read the ZIP sequentially in the calling thread.
            contents = [release.read(row["image_path"]) for row in batch]
            if any(row["image_sha256"] and sha(data) != row["image_sha256"]
                   for row, data in zip(batch, contents)):
                raise ValueError("Image hash mismatch")
            images = [decode(data, release.representation, args.model) for data in contents]
            if any(image.shape[:2] != (row["height"], row["width"]) for row, image in zip(batch, images)):
                raise ValueError("Native image size mismatch")
            return images

        import cv2
        import numpy
        with temp.open("x", encoding="utf-8", newline="\n") as stream:
            write_record(stream, type="run", schema=1, dataset=release.dataset, release=release.name,
                         representation=release.representation, manifest_sha256=manifest_sha,
                         expected_images=len(rows), partial=bool(args.limit), batch_size=args.batch_size,
                         warmup_batches=args.warmup, platform=platform.platform(), python=platform.python_version(),
                         opencv=cv2.__version__, numpy=numpy.__version__, cpu=platform.processor(),
                         storage="zip" if release.archive is not None else "directory", adapter=adapter.metadata)
            if args.warmup:
                warm = load_batch(rows[:args.batch_size])
                for _ in range(args.warmup):
                    adapter.predict(warm)
            for start in range(0, len(rows), args.batch_size):
                chunk = rows[start:start+args.batch_size]
                t0 = perf_counter()
                images = load_batch(chunk)
                t1 = perf_counter()
                predictions, times = adapter.predict(images)
                end = perf_counter()
                if len(predictions) != len(chunk):
                    raise ValueError("Adapter returned the wrong batch size")
                for row, detections in zip(chunk, predictions):
                    write_record(stream, type="image", **row, predictions=detections)
                decode_ms = 1000*(t1-t0)
                write_record(stream, type="timing", images=len(chunk),
                             image_ids=[row["image_id"] for row in chunk], read_verify_decode_ms=decode_ms,
                             preprocess_ms=times["preprocess_ms"]+decode_ms, inference_ms=times["inference_ms"],
                             postprocess_ms=times["postprocess_ms"], end_to_end_ms=1000*(end-t0))
            write_record(stream, type="complete", images=len(rows))
        # A partial file is retained on failure, and cannot be consumed as a complete run.
        if args.output.exists():
            raise FileExistsError(args.output)
        temp.rename(args.output)


def main(default_model=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--project", type=Path, default=PROJECT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--limit", type=int, help="Explicit partial-run label for later smoke testing")
    if default_model:
        parser.set_defaults(model=default_model, plugin=None)
    else:
        parser.add_argument("--model", required=True)
        parser.add_argument("--plugin", help="Custom adapter factory as module:callable")
    args = parser.parse_args()
    if args.batch_size < 1 or args.warmup < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid batch size, warm-up count or limit")
    if args.model not in {"yolov5n-rgb", "faster-rcnn-rgb", "lcc"} and not args.plugin:
        parser.error("Provide a built-in model or --plugin")
    run(args)


if __name__ == "__main__":
    main()
