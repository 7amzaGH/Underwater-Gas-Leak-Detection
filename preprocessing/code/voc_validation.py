"""Read and verify the frozen M1/M2 VOC validation split without extraction."""

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile
import json

import cv2
import numpy as np


def digest(data):
    return sha256(data).hexdigest()


@dataclass(frozen=True)
class ValidationImage:
    image_id: str
    rgb: np.ndarray
    boxes: tuple
    source_folder: str
    recording: str


class ValidationSet:
    def __init__(self, workspace, archive_path):
        self.archive_path = Path(archive_path)
        m2_dir = workspace / "M2_FRCNN_RGB_AUG_S42"
        m1_dir = workspace / "M1_YOLOV5N_RGB_AUG_S42"
        self.m2 = json.loads((m2_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        m1 = json.loads((m1_dir / "dataset_manifest.json").read_text(encoding="utf-8"))
        info = json.loads((m2_dir / "dataset_info.json").read_text(encoding="utf-8"))
        self.dimensions = tuple(info["resolution"])
        self.split_hash = info["val_split_sha256"]
        fingerprint = digest(json.dumps(self.m2, sort_keys=True).encode())
        if fingerprint != info["fingerprint"] or fingerprint != m1["source_m2_fingerprint"]:
            raise ValueError("Archived M1 and M2 dataset fingerprints disagree.")
        self.rows = [row for row in self.m2 if row["split"] == "val"]
        self.by_id = {row["image_id"]: row for row in self.rows}
        m1_val = [row for row in m1["rows"] if row["split"] == "val"]
        self.m1_by_id = {row["image_id"]: row for row in m1_val}
        self.ids = [row["image_id"] for row in self.rows]
        self.overrides = {file.stem: file for file in (m2_dir / "xml_corrections").glob("*.xml")}
        train = {row["image_id"] for row in self.m2 if row["split"] == "train"}
        if (len(self.ids) != 1725 or len(self.by_id) != 1725 or set(self.ids) & train
                or self.ids != [row["image_id"] for row in m1_val]):
            raise ValueError("Archived validation lists do not match the expected unique IDs.")
        for row in self.rows:
            if any(self.m1_by_id[row["image_id"]][key] != value for key, value in row.items()):
                raise ValueError(f"Manifest disagreement for {row['image_id']}.")

    def _check_split(self, archive):
        split = archive.read("VOC1LEAK/Imagesets/Main/test.txt")
        if digest(split) != self.split_hash or split.decode().split() != self.ids:
            raise ValueError("The corrected ZIP test.txt differs from the frozen validation split.")

    def _read(self, archive, image_id):
        row = self.by_id[image_id]
        jpg = archive.read(f"VOC1LEAK/JPEGImages/{image_id}.jpg")
        xml = (self.overrides[image_id].read_bytes() if image_id in self.overrides
               else archive.read(f"VOC1LEAK/Annotations/{image_id}.xml"))
        if digest(jpg) != row["image_sha256"] or digest(xml) != row["annotation_sha256"]:
            raise ValueError(f"Source SHA-256 mismatch for {image_id}.")
        node = ElementTree.fromstring(xml)
        dims = tuple(int(node.findtext("size/" + key)) for key in ("width", "height"))
        bgr = cv2.imdecode(np.frombuffer(jpg, dtype=np.uint8),
                           cv2.IMREAD_COLOR | cv2.IMREAD_IGNORE_ORIENTATION)
        if (bgr is None or tuple(bgr.shape[1::-1][:2]) != dims
                or dims != self.dimensions or node.findtext("filename") != image_id + ".jpg"):
            raise ValueError(f"Image or XML dimensions/ID disagree for {image_id}.")
        if node.findtext("folder") != row["source_folder"]:
            raise ValueError(f"XML source folder differs for {image_id}.")
        width, height = dims
        boxes = []
        for obj in node.findall("object"):
            box = tuple(int(obj.findtext("bndbox/" + key))
                        for key in ("xmin", "ymin", "xmax", "ymax"))
            left, top, right, bottom = box
            if (obj.findtext("name").strip() != "leak"
                    or not (0 <= left < right <= width and 0 <= top < bottom <= height)):
                raise ValueError(f"Invalid corrected object for {image_id}.")
            boxes.append(box)
        archived = np.asarray(self.m1_by_id[image_id]["xyxy"]).reshape(-1, 4)
        if not np.array_equal(np.asarray(boxes).reshape(-1, 4), archived):
            raise ValueError(f"Corrected boxes do not match the archived M1 geometry for {image_id}.")
        folder = row["source_folder"]
        recording = folder if folder.lower().endswith(".mp4") else "unknown"
        return ValidationImage(image_id, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                               tuple(boxes), folder, recording)

    def iter_images(self):
        with ZipFile(self.archive_path) as archive:
            self._check_split(archive)
            for image_id in self.ids:
                yield self._read(archive, image_id)

    def read_image(self, image_id):
        with ZipFile(self.archive_path) as archive:
            return self._read(archive, image_id)
