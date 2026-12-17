from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from PIL import Image
import hashlib
import json
import math
import os
import xml.etree.ElementTree as ET

import argparse
import sys
from io import BytesIO

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocessing.pipeline import preprocess

parser = argparse.ArgumentParser(description="Prepare one laboratory input representation")
parser.add_argument("source", type=Path, help="Extracted VOC1LEAK root")
parser.add_argument("output", type=Path)
parser.add_argument("--binary", action="store_true")
args = parser.parse_args()
source, output = args.source.resolve(), args.output.resolve()
stage = output.with_name(output.name + ".partial")
if source == output or source in output.parents:
    parser.error("Output must be outside the source tree")

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")

def record(ident, split):
    assert len(ident) == 6 and ident.isdigit()
    image = source / "JPEGImages" / (ident + ".jpg")
    xml = source / "Annotations" / (ident + ".xml")
    tree = ET.parse(xml)
    root = tree.getroot()
    if ident in {"000017", "000018"}:
        root.find("size/width").text = "1280"
        root.find("size/height").text = "720"
        buf = BytesIO()
        tree.write(buf, encoding="utf-8", xml_declaration=True)
        digest = hashlib.sha256(buf.getvalue()).hexdigest()
    else:
        digest = sha(xml)
    return dict(image_id=ident, split=split, image_sha256=sha(image),
                annotation_sha256=digest, source_folder=root.findtext("folder"))


samples = []
for split, file, count in (("train","train.txt",6897),("val","test.txt",1725)):
    ids = (source / "Imagesets/Main" / file).read_text().split()
    assert len(ids) == len(set(ids)) == count
    samples.extend(record(i, split) for i in ids)
fingerprint = hashlib.sha256(json.dumps(samples, sort_keys=True).encode()).hexdigest()
if fingerprint != "1110052f4ec91101ae7d3b76d7a700398e3720cf8d7b7e18a3d9bb485764c52a":
    raise ValueError("Laboratory source or split differs from the study")
assert len({r["image_id"] for r in samples}) == 8622
assert not output.exists() and not stage.exists()
for split in ("train","val"):
    for kind in ("images","labels"):
        (stage / kind / split).mkdir(parents=True)

def convert(row):
    ident, split = row["image_id"], row["split"]
    image = source / f"JPEGImages/{ident}.jpg"
    node = ET.parse(source / "Annotations" / (ident + ".xml")).getroot()
    w, h = 1280, 720
    objects = node.findall("object")
    assert len(objects)==1 and objects[0].findtext("name").strip()=="leak", ident
    box = [float(objects[0].findtext("bndbox/"+key)) for key in ("xmin","ymin","xmax","ymax")]
    a,b,c,d = box
    assert all(map(math.isfinite,box)) and 0<=a<c<=w and 0<=b<d<=h, ident
    values = [(a+c)/(2*w),(b+d)/(2*h),(c-a)/w,(d-b)/h]
    line = "0 " + " ".join(format(v,".12f") for v in values) + "\n"
    label_path = stage / f"labels/{split}/{ident}.txt"
    label_path.write_bytes(line.encode())
    cls,x,y,bw,bh = map(float,label_path.read_text().split())
    assert cls == 0 and all(0<=v<=1 for v in (x,y,bw,bh)) and bw>0 and bh>0
    reconstructed = [(x-bw/2)*w,(y-bh/2)*h,(x+bw/2)*w,(y+bh/2)*h]
    error = max(abs(z-q) for z,q in zip(box,reconstructed))
    assert error < 1e-8, (ident,error)
    if args.binary:
        with Image.open(image) as img:
            import numpy as np
            import cv2
            mask = preprocess(np.asarray(img.convert("RGB")))
        dest = stage / "images" / split / (ident + ".png")
        if not cv2.imwrite(str(dest), mask, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
            raise IOError(dest)
        row["binary_sha256"] = sha(dest)
    else:
        (stage / "images" / split / image.name).symlink_to(image)
    return dict(row, xyxy=box, yolo_sha256=hashlib.sha256(line.encode()).hexdigest())


with ThreadPoolExecutor(max_workers=4) as pool:
    rows = list(pool.map(convert, samples))
for split in ("train", "val"):
    paths = ["./images/" + split + "/" + r["image_id"] + ".jpg" for r in rows if r["split"] == split]
    if not args.binary:
        (stage / (split + ".txt")).write_text("\n".join(paths) + "\n")
dump(stage / "manifest.json", dict(rows=rows, binary=args.binary,
     fingerprint=hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()))
stage.rename(output)
