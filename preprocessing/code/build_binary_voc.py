"""Export the frozen corrected VOC split through experiments 08–09's V0 and V1."""

import argparse
import csv
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

import pipelines_08
from pipelines_08 import pipeline_settings, preprocess
from voc_validation import digest


VARIANTS = ("V0", "V1")
SPLITS = {"train": ("train.txt", 6897), "val": ("test.txt", 1725)}
VOC = "VOC1LEAK"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def corrected_sample(archive, row, overrides, dimensions):
    image_id = row["image_id"]
    jpg = archive.read(f"{VOC}/JPEGImages/{image_id}.jpg")
    xml = overrides.get(image_id)
    if xml is None:
        xml = archive.read(f"{VOC}/Annotations/{image_id}.xml")
    require(digest(jpg) == row["image_sha256"] and digest(xml) == row["annotation_sha256"],
            f"Source hash mismatch for {image_id}")
    node = ElementTree.fromstring(xml)
    width, height = dimensions
    require(node.findtext("filename") == f"{image_id}.jpg"
            and node.findtext("folder") == row["source_folder"]
            and tuple(int(node.findtext(f"size/{axis}")) for axis in ("width", "height"))
            == dimensions, f"XML metadata mismatch for {image_id}")
    objects = node.findall("object")
    require(len(objects) == 1 and objects[0].findtext("name").strip() == "leak",
            f"Unexpected objects for {image_id}")
    box = tuple(int(objects[0].findtext(f"bndbox/{key}"))
                for key in ("xmin", "ymin", "xmax", "ymax"))
    left, top, right, bottom = box
    require(0 <= left < right <= width and 0 <= top < bottom <= height
            and box == tuple(row["xyxy"]), f"Corrected box mismatch for {image_id}")
    coordinates = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                   (right - left) / width, (bottom - top) / height)
    label = ("0 " + " ".join(f"{value:.12f}" for value in coordinates) + "\n").encode("ascii")
    require(digest(label) == row["yolo_sha256"], f"M1 label hash mismatch for {image_id}")
    bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8),
                       cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
    require(bgr is not None and bgr.shape == (height, width, 3),
            f"Native image dimensions mismatch for {image_id}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), box, label


def build(archive_path, phase):
    workspace = phase.parent
    m1 = load_json(workspace / "M1_YOLOV5N_RGB_AUG_S42/dataset_manifest.json")
    m2_dir = workspace / "M2_FRCNN_RGB_AUG_S42"
    m2 = load_json(m2_dir / "dataset_manifest.json")
    info = load_json(m2_dir / "dataset_info.json")
    fingerprint = digest(json.dumps(m2, sort_keys=True).encode())
    rows = m1["rows"]
    require(fingerprint == info["fingerprint"] == m1["source_m2_fingerprint"]
            and digest(json.dumps(rows, sort_keys=True).encode()) == m1["fingerprint"]
            and len(m2) == len(rows) == len({row["image_id"] for row in rows}) == 8622
            and all(all(row[key] == value for key, value in reference.items())
                    for row, reference in zip(rows, m2)), "M1/M2 manifests disagree")
    dimensions = tuple(info["resolution"])
    require(dimensions == tuple(m1["resolution"]) == (1280, 720), "Unexpected resolution")
    overrides = {path.stem: path.read_bytes() for path in (m2_dir / "xml_corrections").glob("*.xml")}
    with (phase / "results/09/preprocessing_metrics.csv").open(newline="", encoding="utf-8") as stream:
        reference_pixels = {
            (row["pipeline"], row["image_id"]):
                (int(row["inside_foreground_px"]), int(row["outside_foreground_px"]))
            for row in csv.DictReader(stream) if row["pipeline"] in VARIANTS
        }

    output = phase / "datasets" / "VOC1LEAK_binary"
    stage = output.with_name(".VOC1LEAK_binary-building")
    require(not output.exists() and not stage.exists(), "Dataset or staging directory already exists")
    cv2.setNumThreads(1)
    settings = {variant: pipeline_settings(variant, min(dimensions)) for variant in VARIANTS}
    summary = {}
    with ZipFile(archive_path) as archive:
        split_ids = {}
        for split, (filename, count) in SPLITS.items():
            raw = archive.read(f"{VOC}/Imagesets/Main/{filename}")
            ids = raw.decode("ascii").split()
            require(digest(raw) == info[f"{split}_split_sha256"]
                    and ids == [row["image_id"] for row in rows if row["split"] == split]
                    and len(ids) == len(set(ids)) == count, f"{split} split mismatch")
            split_ids[split] = ids
        require(not set(split_ids["train"]) & set(split_ids["val"]), "Split overlap")
        require(reference_pixels.keys() == {(variant, image_id) for variant in VARIANTS
                                            for image_id in split_ids["val"]},
                "Experiment 09 validation coverage mismatch")
        for variant in VARIANTS:
            root = stage / variant
            for split in SPLITS:
                for kind in ("images", "labels"):
                    (root / kind / split).mkdir(parents=True)
            config = {"path": (output / variant).as_posix(), "train": "images/train",
                      "val": "images/val", "nc": 1, "names": ["leak"]}
            yaml_path = root / "dataset.yaml"
            yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
            require(yaml.safe_load(yaml_path.read_text(encoding="utf-8")) == config,
                    f"YAML readback failed for {variant}")
            summary[variant] = {split: {"images": 0, "boxes": 0, "empty_masks": 0,
                                         "experiment_09_pixel_count_matches": 0}
                                for split in SPLITS}
        for index, row in enumerate(rows, 1):
            image_id, split = row["image_id"], row["split"]
            rgb, (left, top, right, bottom), label = corrected_sample(
                archive, row, overrides, dimensions)
            for variant in VARIANTS:
                root = stage / variant
                _, _, mask = preprocess(rgb, *settings[variant])
                ok, png = cv2.imencode(".png", mask, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                require(ok, f"PNG encoding failed for {variant}/{image_id}")
                image_path = root / "images" / split / f"{image_id}.png"
                label_path = root / "labels" / split / f"{image_id}.txt"
                image_path.write_bytes(png.tobytes())
                label_path.write_bytes(label)
                stored = image_path.read_bytes()
                decoded = cv2.imdecode(np.frombuffer(stored, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
                require(stored.startswith(b"\x89PNG\r\n\x1a\n") and decoded is not None
                        and decoded.shape == (dimensions[1], dimensions[0])
                        and decoded.dtype == np.uint8 and np.array_equal(decoded, mask)
                        and not np.any((decoded != 0) & (decoded != 255)),
                        f"PNG verification failed for {variant}/{image_id}")
                require(digest(label_path.read_bytes()) == row["yolo_sha256"],
                        f"Label readback failed for {variant}/{image_id}")
                stats = summary[variant][split]
                foreground = cv2.countNonZero(decoded)
                stats["images"] += 1
                stats["boxes"] += 1
                stats["empty_masks"] += int(foreground == 0)
                if split == "val":
                    inside = cv2.countNonZero(decoded[top:bottom, left:right])
                    require((inside, foreground - inside) == reference_pixels[variant, image_id],
                            f"Experiment 09 foreground mismatch for {variant}/{image_id}")
                    stats["experiment_09_pixel_count_matches"] += 1
            if index % 500 == 0 or index == len(rows):
                print(f"Verified {index:,}/{len(rows):,} source images for both variants", flush=True)

    for variant in VARIANTS:
        root = stage / variant
        for split, ids in split_ids.items():
            for kind, suffix in (("images", ".png"), ("labels", ".txt")):
                actual = {file.name for file in (root / kind / split).iterdir() if file.is_file()}
                require(actual == {image_id + suffix for image_id in ids},
                        f"Export membership mismatch for {variant}/{kind}/{split}")
        summary[variant]["total_bytes"] = sum(path.stat().st_size for path in root.rglob("*")
                                              if path.is_file())
    verification = {
        "archive": str(archive_path),
        "source_m2_fingerprint": fingerprint,
        "split_sha256": {split: info[f"{split}_split_sha256"] for split in SPLITS},
        "verified_xml_overrides": sorted(overrides.keys() & {row["image_id"] for row in rows}),
        "frozen_pipeline_sha256": digest(Path(pipelines_08.__file__).read_bytes()),
        "opencv": cv2.__version__, "numpy": np.__version__,
        "dimensions": dimensions, "allowed_pixel_values": [0, 255],
        "encoding": "8-bit single-channel lossless PNG",
        "labels": "All corrected VOC boxes verified against M1 geometry and YOLO label hashes",
        "split_membership": "Exact match to M1/M2, with zero image ID overlap",
        "datasets": summary,
    }
    report = json.dumps(verification, indent=2) + "\n"
    (stage / "verification.json").write_text(report, encoding="utf-8")
    stage.rename(output)
    print(report, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Path to the corrected VOC1LEAK archive")
    build(parser.parse_args().archive.resolve(), Path(__file__).resolve().parents[1])
