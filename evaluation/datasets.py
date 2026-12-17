"""Read a finalized external release from a directory or ZIP."""
import csv
import hashlib
import io
import math
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET
from zipfile import ZipFile

RELEASES = {
    "Cijevi_EXT_v2": (1029, 155, 640, 480),
    "CoLMar_EXT_v1": (4500, 2029, 320, 240),
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def valid_box(box, width, height):
    if len(box) != 4 or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in box):
        return False
    x0, y0, x1, y1 = box
    return 0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height


class Release:
    def __init__(self, path):
        self.path = Path(path)
        self.name = self.path.stem if self.path.is_file() else self.path.name
        self.dataset, sep, variant = self.name.partition("_binary_")
        if self.dataset not in RELEASES or (sep and variant not in {"V0", "V1"}):
            raise ValueError(f"Unsupported release name: {self.name}")
        self.representation = variant if sep else "RGB"
        self.archive = None

    def __enter__(self):
        if self.path.is_dir():
            return self
        self.archive = ZipFile(self.path)
        entries = self.archive.namelist()
        if len(entries) != len(set(entries)):
            self.archive.close()
            raise ValueError("Duplicate ZIP member names")
        return self

    def __exit__(self, *_):
        if self.archive:
            self.archive.close()

    def read(self, relative):
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or "\\" in relative or ":" in relative:
            raise ValueError(f"Invalid release path: {relative}")
        if self.archive is not None:
            return self.archive.read(f"{self.name}/{path}")
        return (self.path / path).read_bytes()

    def index(self):
        data = self.read("manifest.csv")
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))
        count, positives, width, height = RELEASES[self.dataset]
        if len(rows) != count or len({row["image_id"] for row in rows}) != count:
            raise ValueError("Unexpected release count or duplicate image IDs")
        records = []
        for order, row in enumerate(rows):
            image_id, filename = row["image_id"], row["filename"]
            img = row.get("image_path", f"images/{filename}")
            xml = row.get("voc_path", f"Annotations/{image_id}.xml")
            node = ET.fromstring(self.read(xml))
            boxes = [[float(obj.findtext(f"bndbox/{k}")) for k in ("xmin", "ymin", "xmax", "ymax")]
                     for obj in node.findall("object")]
            leak = int(row["leak_present"])
            if (row["split"] != "test" or node.findtext("filename") != filename
                    or PurePosixPath(img).name != filename or PurePosixPath(filename).stem != image_id
                    or (int(row["width"]), int(row["height"])) != (width, height)
                    or tuple(int(node.findtext(f"size/{k}")) for k in ("width", "height")) != (width, height)
                    or leak not in (0, 1) or leak != bool(boxes) or int(row["object_count"]) != len(boxes)
                    or any(obj.findtext("name") != "leak" for obj in node.findall("object"))
                    or any(not valid_box(b, width, height) for b in boxes)):
                raise ValueError(f"Invalid annotation or manifest entry: {image_id}")
            frame = int(row["frame_index"]) if "frame_index" in row else None
            timestamp = float(row["timestamp_seconds"]) if frame is not None else None
            if frame is not None and (frame != order or not math.isclose(timestamp, frame / 25, abs_tol=1e-9)):
                raise ValueError(f"Unexpected frame sequence: {image_id}")
            records.append(dict(image_id=image_id, image_path=img, image_sha256=row.get("sha256"),
                                order=order, width=width, height=height, positive=bool(leak),
                                ground_truth=boxes, source_group=row.get("source_group"),
                                source_frame_id=row.get("source_frame_id"), recording_id=row.get("recording_id"),
                                frame_index=frame, timestamp_seconds=timestamp))
        tests = self.read("test.txt").decode("utf-8-sig").splitlines()
        test_paths = [p.removeprefix("./") for p in tests]
        if (len(test_paths) != count or set(test_paths) != {r["image_path"] for r in records}
                or sum(r["positive"] for r in records) != positives):
            raise ValueError("Test membership or label count mismatch")
        return records, sha(data)
