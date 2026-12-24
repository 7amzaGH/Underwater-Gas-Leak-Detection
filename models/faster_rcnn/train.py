# ============================================================
# CELL 1: Environment setup and imports
# ============================================================

import argparse
import itertools
from unittest.mock import patch

import os
import sys
import time
import json
import random
import hashlib
import platform
import subprocess
import importlib.metadata
import cv2

from pathlib import Path
from collections import Counter

import xml.etree.ElementTree as ET
import numpy as np
import pandas as pd

from PIL import Image

import torch
import torchvision
import torchvision.transforms as T

from torch.utils.data import Dataset, DataLoader
from torch.amp import autocast, GradScaler

from torchvision.models.detection import (
    fasterrcnn_resnet50_fpn,
    FasterRCNN_ResNet50_FPN_Weights
)

from torchvision.models.detection.faster_rcnn import (
    FastRCNNPredictor
)

from torchmetrics.detection import MeanAveragePrecision

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from tqdm.auto import tqdm

assert torch.cuda.is_available(), "The experiment requires CUDA."

device = torch.device("cuda:0")

print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("CUDA:", torch.version.cuda)
print("Available GPUs:", torch.cuda.device_count())
print("Selected GPU:", torch.cuda.get_device_name(0))

# ============================================================
# CELL 2: Experiment configuration
# ============================================================

CFG = {
    "experiment_id": "M2_FRCNN_RGB_AUG_S42",
    "representation": "RGB",

    "dataset_root": os.environ.get(
        "ELCVIA_DATASET_ROOT", str(Path.cwd() / "datasets" / "VOC1LEAK")
    ),

    "dataset_version": "VOC1LEAK_corrected_v1",

    "architecture": "fasterrcnn_resnet50_fpn",
    "pretrained_weights": "COCO_V1",

    "class_map": {"leak": 1},
    "num_classes": 2,

    "image_width": 1280,
    "image_height": 720,

    "min_size": [576, 648, 720, 792, 864],
    "max_size": 1536,
    "evaluation_min_size": 720,
    "evaluation_max_size": 1280,

    "trainable_backbone_layers": 3,

    "epochs": 15,
    "batch_size": 4,
    "num_workers": 4,

    "optimizer": "SGD",
    "learning_rate": 0.005,
    "momentum": 0.9,
    "weight_decay": 0.0005,

    "scheduler": "StepLR",
    "step_size": 6,
    "gamma": 0.1,

    "amp": True,
    "augmentation": {
        "enabled": True,

        "rotation_angles": [
            0, 45, 90, 135, 180, 225, 270, 315
        ],

        "scale_range": [1.0, 1.0],

        "horizontal_flip_probability": 0.5,

        "rgb_interpolation": "bilinear",
        "binary_interpolation": "nearest",

        "padding_value_rgb": 114,
        "padding_value_binary": 0,

        "canvas_policy": "expand_to_fit",
        "training_only": True,
    },

    "seed": 42,

    "box_score_thresh": 0.000001,
    "box_nms_thresh": 0.5,
    "box_detections_per_img": 100,

    "rpn_nms_thresh": 0.7,
    "rpn_pre_nms_top_n_train": 2000,
    "rpn_pre_nms_top_n_test": 1000,
    "rpn_post_nms_top_n_train": 2000,
    "rpn_post_nms_top_n_test": 1000,

    "metric_backend": "pycocotools",
    "selection_metric": "map",

    "coordinate_convention": "xyxy_as_stored_in_xml"
}

ROOT = Path(CFG["dataset_root"])

IMG_DIR = ROOT / "JPEGImages"
ANNOT_DIR = ROOT / "Annotations"
SPLIT_DIR = ROOT / "Imagesets" / "Main"

EXPERIMENT_DIR = Path(os.environ.get(
    "ELCVIA_EXPERIMENT_DIR", str(Path.cwd() / "experiments")
)) / CFG["experiment_id"]
parser = argparse.ArgumentParser()
parser.add_argument("mode", choices=("benchmark", "train"))
parser.add_argument("--resume", action="store_true")
args = parser.parse_args()
assert not args.resume or args.mode == "train"
RUN_DIR = EXPERIMENT_DIR if args.mode == "train" else EXPERIMENT_DIR / "benchmark"

# Fresh experiment by default.
RESUME = args.resume

# Only used when RESUME = True.
# Set this to your actual saved checkpoint path.
RESUME_PATH = RUN_DIR / "last_checkpoint.pth"

print(json.dumps(CFG, indent=4))

# ============================================================
# CELL 3: Random seeds and reproducibility
# ============================================================

def seed_everything(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


seed_everything(CFG["seed"])

torch.backends.cudnn.benchmark = False
torch.backends.cudnn.deterministic = True

# Strict deterministic algorithms are not enforced because
# some detection operations may not support them.

def seed_worker(worker_id):

    worker_seed = torch.initial_seed() % (2 ** 32)

    np.random.seed(worker_seed)
    random.seed(worker_seed)


train_generator = torch.Generator()
train_generator.manual_seed(CFG["seed"])

val_generator = torch.Generator()
val_generator.manual_seed(CFG["seed"] + 1)

print("Random seed:", CFG["seed"])
print("cuDNN benchmark:", torch.backends.cudnn.benchmark)
print("cuDNN deterministic:", torch.backends.cudnn.deterministic)

# ============================================================
# CELL 4: Verify dataset integrity
# ============================================================

assert IMG_DIR.is_dir()
assert ANNOT_DIR.is_dir()
assert SPLIT_DIR.is_dir()

train_ids = (
    SPLIT_DIR / "train.txt"
).read_text().split()

val_ids = (
    SPLIT_DIR / "test.txt"
).read_text().split()

image_ids = {
    p.stem for p in IMG_DIR.glob("*.jpg")
}

annotation_ids = {
    p.stem for p in ANNOT_DIR.glob("*.xml")
}

assert len(image_ids) == 8622
assert image_ids == annotation_ids

assert len(train_ids) == 6897
assert len(val_ids) == 1725

assert len(train_ids) == len(set(train_ids))
assert len(val_ids) == len(set(val_ids))

assert not set(train_ids) & set(val_ids)

assert set(train_ids) | set(val_ids) == image_ids

# Verify previously corrected split anomalies.
assert train_ids.count("008236") == 1
assert train_ids.count("008326") == 1

print("Total images:", len(image_ids))
print("Total annotations:", len(annotation_ids))
print("Training images:", len(train_ids))
print("Validation images:", len(val_ids))

print("Duplicate IDs: 0")
print("Train/validation overlap: 0")
print("Missing IDs: 0")

print("\nDATASET INTEGRITY: PASSED")

# ============================================================
# CELL 5A: Geometric data augmentation
# ============================================================

def augment_image_and_boxes(image, boxes):

    aug = CFG["augmentation"]

    h, w = image.shape[:2]

    angle = random.choice(aug["rotation_angles"])

    scale = random.uniform(*aug["scale_range"])

    flip = (
        random.random()
        < aug["horizontal_flip_probability"]
    )

    # --------------------------------------------------------
    # 1. Construct rotation and scaling transformation
    # --------------------------------------------------------

    matrix = cv2.getRotationMatrix2D(
        (w / 2, h / 2),
        angle,
        scale
    )

    # Original image boundaries
    image_corners = np.array([
        [0, 0],
        [w, 0],
        [w, h],
        [0, h]
    ], dtype=np.float64)

    transformed_corners = cv2.transform(
        image_corners[None, :, :],
        matrix
    )[0]

    min_xy = np.floor(
        transformed_corners.min(axis=0) + 1e-8
    )

    max_xy = np.ceil(
        transformed_corners.max(axis=0) - 1e-8
    )

    new_w = int(max_xy[0] - min_xy[0])
    new_h = int(max_xy[1] - min_xy[1])

    # Adjust translation to preserve the full image
    matrix[:, 2] -= min_xy

    # --------------------------------------------------------
    # 2. Horizontal flip
    # --------------------------------------------------------

    if flip:

        flip_matrix = np.array([
            [-1, 0, new_w],
            [0, 1, 0],
            [0, 0, 1]
        ], dtype=np.float64)

        affine_matrix = np.vstack([
            matrix,
            [0, 0, 1]
        ])

        matrix = (
            flip_matrix @ affine_matrix
        )[:2]

    # Convert box-edge coordinates to pixel-center coordinates
    # for OpenCV image warping.
    pixel_matrix = matrix.copy()

    pixel_matrix[:, 2] += (
        matrix[:, :2] @ np.array([0.5, 0.5])
        - 0.5
    )

    # --------------------------------------------------------
    # 3. Transform image
    # --------------------------------------------------------

    is_binary = (
        CFG["representation"].lower() == "binary"
    )

    interpolation = (
        cv2.INTER_NEAREST
        if is_binary
        else cv2.INTER_LINEAR
    )

    pad_value = (
        aug["padding_value_binary"]
        if is_binary
        else aug["padding_value_rgb"]
    )

    transformed_image = cv2.warpAffine(
        image,
        pixel_matrix,
        (new_w, new_h),
        flags=interpolation,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(pad_value,) * 3
    )

    # --------------------------------------------------------
    # 4. Transform bounding boxes
    # --------------------------------------------------------

    transformed_boxes = []

    for xmin, ymin, xmax, ymax in boxes:

        corners = np.array([
            [xmin, ymin],
            [xmax, ymin],
            [xmax, ymax],
            [xmin, ymax]
        ], dtype=np.float64)

        corners = cv2.transform(
            corners[None, :, :],
            matrix
        )[0]

        x1 = corners[:, 0].min()
        y1 = corners[:, 1].min()
        x2 = corners[:, 0].max()
        y2 = corners[:, 1].max()

        eps = 1e-4

        assert -eps <= x1 < x2 <= new_w + eps
        assert -eps <= y1 < y2 <= new_h + eps

        transformed_boxes.append([
            np.clip(x1, 0, new_w),
            np.clip(y1, 0, new_h),
            np.clip(x2, 0, new_w),
            np.clip(y2, 0, new_h)
        ])

    transformed_boxes = np.asarray(
        transformed_boxes,
        dtype=np.float32
    ).reshape(-1, 4)

    metadata = {
        "angle": angle,
        "scale": scale,
        "horizontal_flip": flip
    }

    return (
        transformed_image,
        transformed_boxes,
        metadata
    )


print("Augmentation function ready.")

# ============================================================
# CELL 5A.1: Correct only the two problematic XML files
# ============================================================

ORIGINAL_ANNOT_DIR = ROOT / "Annotations"

CORRECTED_ANNOT_DIR = Path(
    str(EXPERIMENT_DIR / "xml_corrections")
)

CORRECTED_ANNOT_DIR.mkdir(exist_ok=True)

correction_log = []

for image_id in ["000017", "000018"]:

    src = ORIGINAL_ANNOT_DIR / f"{image_id}.xml"
    dst = CORRECTED_ANNOT_DIR / f"{image_id}.xml"

    tree = ET.parse(src)
    root = tree.getroot()

    old_width = int(root.findtext("size/width"))
    old_height = int(root.findtext("size/height"))

    root.find("size/width").text = "1280"
    root.find("size/height").text = "720"

    original_boxes = [ET.tostring(node) for node in root.findall("object/bndbox")]
    tree.write(
        dst,
        encoding="utf-8",
        xml_declaration=True
    )

    assert original_boxes == [ET.tostring(node) for node in ET.parse(dst).getroot().findall("object/bndbox")]
    correction_log.append({
        "image_id": image_id,
        "original_dimensions": [old_width, old_height],
        "corrected_dimensions": [1280, 720],
        "bounding_box_modified": False
    })

    print(f"Corrected: {image_id}.xml")


def get_xml_path(image_id):

    corrected = CORRECTED_ANNOT_DIR / f"{image_id}.xml"

    if corrected.exists():
        return corrected

    return ORIGINAL_ANNOT_DIR / f"{image_id}.xml"


print("Corrections completed.")

# ============================================================
# CELL 5C: Validate and cache all XML annotations
# ============================================================

def read_annotation(image_id):

    xml_path = get_xml_path(image_id)

    root = ET.parse(xml_path).getroot()

    width = int(root.findtext("size/width"))
    height = int(root.findtext("size/height"))

    assert (width, height) == (
        CFG["image_width"],
        CFG["image_height"]
    ), f"Invalid XML dimensions: {image_id}"

    objects = root.findall("object")

    assert len(objects) == 1, (
        f"Expected one object: {image_id}"
    )

    boxes = []
    labels = []

    for obj in objects:

        label = obj.findtext("name").strip()

        assert label in CFG["class_map"], (
            f"Unknown class {label}: {image_id}"
        )

        box = obj.find("bndbox")

        xmin = float(box.findtext("xmin"))
        ymin = float(box.findtext("ymin"))
        xmax = float(box.findtext("xmax"))
        ymax = float(box.findtext("ymax"))

        assert np.isfinite(
            [xmin, ymin, xmax, ymax]
        ).all(), f"Non-finite box: {image_id}"

        assert 0 <= xmin < xmax <= width, f"Invalid x bounds: {image_id}, {boxes}, {(xmin, ymin, xmax, ymax)}"
        assert 0 <= ymin < ymax <= height, f"Invalid y bounds: {image_id}, {(xmin, ymin, xmax, ymax)}"

        boxes.append([xmin, ymin, xmax, ymax])
        labels.append(CFG["class_map"][label])

    return {
        "boxes": boxes,
        "labels": labels,
        "source_folder": root.findtext("folder", ""),
        "original_path": root.findtext("path", ""),
        "width": width,
        "height": height
    }


annotations = {}

for image_id in tqdm(
    sorted(image_ids),
    desc="Validating annotations"
):

    ann = read_annotation(image_id)

    with Image.open(IMG_DIR / f"{image_id}.jpg") as img:

        assert img.size == (
            ann["width"],
            ann["height"]
        ), f"Image/XML mismatch: {image_id}"

    annotations[image_id] = ann

assert len(annotations) == 8622

print("Validated annotations:", len(annotations))
print("ANNOTATION VALIDATION: PASSED")

# ============================================================
# CELL 5B: Dataset with training-only augmentation
# ============================================================

class LeakDataset(Dataset):

    def __init__(self, ids, augment=False):

        self.ids = list(ids)
        self.augment = augment
        self.to_tensor = T.ToTensor()

    def __len__(self):

        return len(self.ids)

    def __getitem__(self, idx):

        image_id = self.ids[idx]

        img_path = IMG_DIR / f"{image_id}.jpg"

        with Image.open(img_path) as img:

            image = np.array(
                img.convert("RGB")
            )

        ann = annotations[image_id]

        boxes = np.array(
            ann["boxes"],
            dtype=np.float32
        ).reshape(-1, 4)

        labels = torch.tensor(
            ann["labels"],
            dtype=torch.int64
        )

        # Training-only augmentation
        if (
            self.augment
            and CFG["augmentation"]["enabled"]
        ):

            image, boxes, _ = (
                augment_image_and_boxes(
                    image,
                    boxes
                )
            )

        boxes = torch.tensor(
            boxes,
            dtype=torch.float32
        ).reshape(-1, 4)

        target = {

            "boxes": boxes,

            "labels": labels,

            "image_id": torch.tensor(
                int(image_id),
                dtype=torch.int64
            )
        }

        return self.to_tensor(image), target


def collate_fn(batch):

    return tuple(zip(*batch))


train_ds = LeakDataset(
    train_ids,
    augment=True
)

val_ds = LeakDataset(
    val_ids,
    augment=False
)

image, target = train_ds[0]

print("Training images:", len(train_ds))
print("Validation images:", len(val_ds))

print("Training augmentation:", train_ds.augment)
print("Validation augmentation:", val_ds.augment)

print("Sample image shape:", image.shape)
print("Sample bounding boxes:", target["boxes"])
print("Sample labels:", target["labels"])

assert image.shape[0] == 3
assert target["labels"].tolist() == [1]

val_image, val_target = val_ds[0]

assert val_image.shape == (3, 720, 1280)

print("\nDATASET CLASS: PASSED")

# ============================================================
# CELL 7: Create training and validation DataLoaders
# ============================================================

train_loader = DataLoader(
    train_ds,

    batch_size=CFG["batch_size"],
    shuffle=True,

    collate_fn=collate_fn,

    num_workers=CFG["num_workers"],
    pin_memory=True,

    worker_init_fn=seed_worker,
    generator=train_generator,

    drop_last=False
)

val_loader = DataLoader(
    val_ds,

    batch_size=CFG["batch_size"],
    shuffle=False,

    collate_fn=collate_fn,

    num_workers=CFG["num_workers"],
    pin_memory=True,

    worker_init_fn=seed_worker,
    generator=val_generator,

    drop_last=False
)

print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))

# ============================================================
# CELL 8: Initialize Faster R-CNN ResNet50-FPN V1
# ============================================================

seed_everything(CFG["seed"])


def build_model(pretrained=True):

    weights = (
        FasterRCNN_ResNet50_FPN_Weights.COCO_V1
        if pretrained else None
    )

    model = fasterrcnn_resnet50_fpn(

        weights=weights,
        weights_backbone=None,

        min_size=CFG["min_size"],
        max_size=CFG["max_size"],

        trainable_backbone_layers=(
            CFG["trainable_backbone_layers"]
        ),

        box_score_thresh=CFG["box_score_thresh"],
        box_nms_thresh=CFG["box_nms_thresh"],

        box_detections_per_img=(
            CFG["box_detections_per_img"]
        ),

        rpn_nms_thresh=CFG["rpn_nms_thresh"],

        rpn_pre_nms_top_n_train=(
            CFG["rpn_pre_nms_top_n_train"]
        ),

        rpn_pre_nms_top_n_test=(
            CFG["rpn_pre_nms_top_n_test"]
        ),

        rpn_post_nms_top_n_train=(
            CFG["rpn_post_nms_top_n_train"]
        ),

        rpn_post_nms_top_n_test=(
            CFG["rpn_post_nms_top_n_test"]
        )
    )

    in_features = (
        model.roi_heads
        .box_predictor
        .cls_score
        .in_features
    )

    model.roi_heads.box_predictor = FastRCNNPredictor(
        in_features,
        CFG["num_classes"]
    )

    return model


model = build_model(pretrained=True).to(device)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel()
    for p in model.parameters()
    if p.requires_grad
)

print("Architecture:", CFG["architecture"])
print("Pretrained weights:", CFG["pretrained_weights"])

print(
    "Classifier outputs:",
    model.roi_heads.box_predictor.cls_score.out_features
)

print("Total parameters:", f"{total_params:,}")
print("Trainable parameters:", f"{trainable_params:,}")

print("Internal min size:", model.transform.min_size)
print("Internal max size:", model.transform.max_size)

print("Detection threshold:", model.roi_heads.score_thresh)
print("NMS threshold:", model.roi_heads.nms_thresh)

assert (
    model.roi_heads.box_predictor.cls_score.out_features
    == 2
)

# ============================================================
# CELL 10: Standard object detection evaluation
# ============================================================

@torch.inference_mode()
def _evaluate(model, loader, save_predictions=False):

    model.eval()
    model.transform.min_size = (CFG["evaluation_min_size"],)
    model.transform.max_size = CFG["evaluation_max_size"]
    
    metric = MeanAveragePrecision(

        box_format="xyxy",
        iou_type="bbox",

        iou_thresholds=[
            round(0.50 + 0.05 * i, 2)
            for i in range(10)
        ],

        max_detection_thresholds=[1, 10, 100],

        backend=CFG["metric_backend"]
    )

    records = []

    for images, targets in tqdm(
        loader,
        desc="Validation",
        leave=False
    ):

        images = [
            img.to(device, non_blocking=True)
            for img in images
        ]

        # Evaluate in FP32.
        predictions = model(images)

        predictions = [
            {
                "boxes": pred["boxes"].detach().cpu(),
                "scores": pred["scores"].detach().cpu(),
                "labels": pred["labels"].detach().cpu()
            }
            for pred in predictions
        ]

        ground_truths = [
            {
                "boxes": target["boxes"].cpu(),
                "labels": target["labels"].cpu()
            }
            for target in targets
        ]

        metric.update(predictions, ground_truths)

        if save_predictions:

            for pred, gt, target in zip(
                predictions,
                ground_truths,
                targets
            ):

                image_id = (
                    f"{int(target['image_id'].item()):06d}"
                )

                records.append({

                    "image_id": image_id,

                    "width": annotations[image_id]["width"],
                    "height": annotations[image_id]["height"],

                    "source_folder": (
                        annotations[image_id]["source_folder"]
                    ),

                    "ground_truth": {
                        "boxes": gt["boxes"].tolist(),
                        "labels": gt["labels"].tolist()
                    },

                    "predictions": {
                        "boxes": pred["boxes"].tolist(),
                        "scores": pred["scores"].tolist(),
                        "labels": pred["labels"].tolist()
                    }
                })

    result = metric.compute()

    metrics = {

        key: value.item()

        for key, value in result.items()

        if isinstance(value, torch.Tensor)
        and value.numel() == 1
    }

    assert 0 <= metrics["map"] <= 1
    assert 0 <= metrics["map_50"] <= 1

    return metrics, records

def evaluate(model, loader, save_predictions=False):
    training = model.training
    min_size, max_size = model.transform.min_size, model.transform.max_size
    try:
        return _evaluate(model, loader, save_predictions)
    finally:
        model.transform.min_size, model.transform.max_size = min_size, max_size
        model.train(training)


# ============================================================
# CELL 11: Synthetic metric sanity check
# ============================================================

metric_test = MeanAveragePrecision(
    box_format="xyxy",
    backend=CFG["metric_backend"]
)

gt = [{
    "boxes": torch.tensor(
        [[100., 100., 200., 200.]]
    ),
    "labels": torch.tensor([1])
}]

perfect_prediction = [{
    "boxes": torch.tensor(
        [[100., 100., 200., 200.]]
    ),
    "scores": torch.tensor([0.99]),
    "labels": torch.tensor([1])
}]

metric_test.update(perfect_prediction, gt)

result = metric_test.compute()

assert abs(result["map"].item() - 1.0) < 1e-6
assert abs(result["map_50"].item() - 1.0) < 1e-6

print("Perfect prediction AP:", result["map"].item())

metric_test.reset()

wrong_prediction = [{
    "boxes": torch.tensor(
        [[300., 300., 400., 400.]]
    ),
    "scores": torch.tensor([0.99]),
    "labels": torch.tensor([1])
}]

metric_test.update(wrong_prediction, gt)

result = metric_test.compute()

assert result["map"].item() == 0.0

print("Incorrect prediction AP:", result["map"].item())

del metric_test

print("\nMETRIC SANITY CHECK: PASSED")

# ============================================================
# CELL 12: Experiment documentation and dataset fingerprint
# ============================================================

if RESUME:

    assert RUN_DIR.is_dir(), "Restore the experiment folder first."
    assert RESUME_PATH.is_file(), "Checkpoint not found."

    previous_config = json.loads(
        (RUN_DIR / "config.json").read_text()
    )

    assert previous_config == CFG, (
        "Configuration changed. Create a new experiment."
    )

else:

    RUN_DIR.mkdir(parents=True, exist_ok=True)
    assert not (RUN_DIR / "last_checkpoint.pth").exists(), "Use --resume for existing training."
    config_path = RUN_DIR / "config.json"
    assert not config_path.exists() or json.loads(config_path.read_text()) == CFG


def save_json(data, path):

    with open(path, "w", encoding="utf-8") as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False,
            allow_nan=False
        )


save_json(correction_log, EXPERIMENT_DIR / "xml_correction_history.json")

def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


manifest = []

for split, ids in [
    ("train", train_ids),
    ("val", val_ids)
]:

    for image_id in tqdm(
        ids,
        desc=f"Fingerprinting {split}"
    ):

        manifest.append({

            "image_id": image_id,
            "split": split,

            "image_sha256": sha256_file(
                IMG_DIR / f"{image_id}.jpg"
            ),

            "annotation_sha256": sha256_file(
            get_xml_path(image_id)
            ),

            "source_folder": (
                annotations[image_id]["source_folder"]
            )
        })


dataset_fingerprint = hashlib.sha256(

    json.dumps(
        manifest,
        sort_keys=True
    ).encode("utf-8")

).hexdigest()


dataset_info = {

    "dataset_version": CFG["dataset_version"],

    "fingerprint": dataset_fingerprint,

    "total_images": len(image_ids),

    "train_images": len(train_ids),
    "val_images": len(val_ids),

    "train_split_sha256": sha256_file(
        SPLIT_DIR / "train.txt"
    ),

    "val_split_sha256": sha256_file(
        SPLIT_DIR / "test.txt"
    ),

    "class_map": CFG["class_map"],

    "resolution": [1280, 720],

    "split_type": "corrected_original_frame_level",

    "training_augmentation": CFG["augmentation"],
    "validation_augmentation": "none",
    "augmentation_mode": "dynamic_on_the_fly",

    "known_limitation": (
        "Source-level overlap between training and validation. "
        "Complete recording identities unavailable."
    )
}


environment = {

    "python": platform.python_version(),

    "platform": platform.platform(),

    "torch": torch.__version__,
    "torchvision": torchvision.__version__,

    "cuda": torch.version.cuda,
    "cudnn": torch.backends.cudnn.version(),

    "torchmetrics": importlib.metadata.version(
        "torchmetrics"
    ),

    "pycocotools": importlib.metadata.version(
        "pycocotools"
    ),

    "numpy": np.__version__,
    "pillow": importlib.metadata.version("pillow"),
    "opencv": cv2.__version__,

    "gpu": torch.cuda.get_device_name(0),

    "gpu_memory_gb": (
        torch.cuda.get_device_properties(0).total_memory
        / 1024**3
    ),

    "available_gpus": torch.cuda.device_count(),
    "used_gpu": 0
}


if RESUME:

    previous_dataset = json.loads(
        (RUN_DIR / "dataset_info.json").read_text()
    )

    assert (
        previous_dataset["fingerprint"]
        == dataset_fingerprint
    ), "Dataset has changed."

    previous_environment = json.loads(
        (RUN_DIR / "environment.json").read_text()
    )

    for key in [
        "python",
        "torch",
        "torchvision",
        "cuda",
        "torchmetrics",
        "pycocotools",
        "numpy",
        "pillow",
        "opencv",
        "gpu"
    ]:

        assert (
            previous_environment[key]
            == environment[key]
        ), f"Environment changed: {key}"

else:

    save_json(CFG, RUN_DIR / "config.json")

    save_json(
        environment,
        RUN_DIR / "environment.json"
    )

    save_json(
        dataset_info,
        RUN_DIR / "dataset_info.json"
    )

    save_json(
        manifest,
        RUN_DIR / "dataset_manifest.json"
    )

    with open(RUN_DIR / "requirements.txt", "w") as f:

        subprocess.run(
            [sys.executable, "-m", "pip", "freeze"],
            stdout=f,
            check=True
        )


print("Experiment directory:", RUN_DIR)

print("Dataset fingerprint:", dataset_fingerprint)

print("Experiment documentation saved.")
def capture_rng():
    name, values, position, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": (name, values.tolist(), position, gaussian, cached),
        "cpu": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all(),
        "train": train_generator.get_state(),
        "validation": val_generator.get_state(),
    }

def restore_rng(state):
    random.setstate(state["python"])
    name, values, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(values, dtype=np.uint32), position, gaussian, cached))
    torch.set_rng_state(state["cpu"])
    torch.cuda.set_rng_state_all(state["cuda"])
    train_generator.set_state(state["train"])
    val_generator.set_state(state["validation"])


if args.mode == "benchmark":
    # ============================================================
    # CELL 8B: GPU memory stress test
    # ============================================================

    from unittest.mock import patch

    import gc

    gc.collect()
    torch.cuda.empty_cache()

    def gpu_memory_stress_test():

        model.train()

        original_min_size = model.transform.min_size
        original_max_size = model.transform.max_size

        # Force the largest configured training resolution.
        model.transform.min_size = (max(CFG["min_size"]),)
        model.transform.max_size = CFG["max_size"]

        images = []
        targets = []

        # Mixed orientations to test internal batch padding.
        test_angles = [0, 90, 0, 90]

        test_optimizer = torch.optim.SGD(
            [p for p in model.parameters() if p.requires_grad],
            lr=0.0,
            momentum=CFG["momentum"],
            weight_decay=CFG["weight_decay"]
        )

        test_scaler = GradScaler(
            "cuda",
            enabled=CFG["amp"]
        )

        try:

            for idx, angle in enumerate(test_angles):

                with patch("random.choice", return_value=angle):

                    image, target = train_ds[idx]

                images.append(image.to(device))

                targets.append({
                    k: v.to(device)
                    for k, v in target.items()
                })

                print(
                    f"Image {idx + 1}:",
                    tuple(image.shape),
                    f"| rotation: {angle}°"
                )

            torch.cuda.reset_peak_memory_stats(device)

            # Two iterations also account for optimizer momentum
            # allocated after the first optimizer step.

            for step in range(2):

                test_optimizer.zero_grad(set_to_none=True)

                with autocast(
                    device_type="cuda",
                    enabled=CFG["amp"]
                ):

                    loss_dict = model(images, targets)
                    loss = sum(loss_dict.values())

                assert torch.isfinite(loss).item()

                test_scaler.scale(loss).backward()

                test_scaler.step(test_optimizer)
                test_scaler.update()

                torch.cuda.synchronize(device)

                print(
                    f"Test step {step + 1}:",
                    f"Loss = {loss.item():.4f}"
                )

            peak_allocated = (
                torch.cuda.max_memory_allocated(device)
                / 1024**3
            )

            peak_reserved = (
                torch.cuda.max_memory_reserved(device)
                / 1024**3
            )

            total = (
                torch.cuda.get_device_properties(device).total_memory
                / 1024**3
            )

            memory = {"allocated_gib": peak_allocated, "reserved_gib": peak_reserved, "total_gib": total,
                      "short_side": max(CFG["min_size"]), "long_side_limit": CFG["max_size"],
                      "batch_size": len(images), "angles": test_angles}
            (RUN_DIR / "max_resolution_memory.json").write_text(json.dumps(memory, indent=2))
            print("\nGPU MEMORY STRESS TEST: PASSED")
            print(f"Peak allocated: {peak_allocated:.2f} GB")
            print(f"Peak reserved:  {peak_reserved:.2f} GB")
            print(f"Total GPU RAM:  {total:.2f} GB")
            print(f"Reserved memory usage: {peak_reserved / total * 100:.1f}%")

        finally:

            model.zero_grad(set_to_none=True)

            model.transform.min_size = original_min_size
            model.transform.max_size = original_max_size


    gpu_memory_stress_test()

    gc.collect()
    torch.cuda.empty_cache()

    # Reinitialize clean model weights after the test.
    seed_everything(CFG["seed"])

    del model
    gc.collect()
    torch.cuda.empty_cache()

    model = build_model(pretrained=True).to(device)

    print("\nClean model ready for official training.")

    # ============================================================
    # CELL 9: Verify labels, losses and backward pass
    # ============================================================

    images, targets = next(iter(train_loader))

    images = [
        img.to(device, non_blocking=True)
        for img in images
    ]

    targets = [
        {
            k: v.to(device, non_blocking=True)
            for k, v in target.items()
        }
        for target in targets
    ]

    for target in targets:

        assert target["labels"].tolist() == [1]

    model.train()
    model.transform.min_size = tuple(CFG["min_size"])
    model.transform.max_size = CFG["max_size"]
    model.zero_grad(set_to_none=True)

    with autocast(
        device_type="cuda",
        enabled=CFG["amp"]
    ):

        loss_dict = model(images, targets)
        total_loss = sum(loss_dict.values())

    expected_losses = {
        "loss_classifier",
        "loss_box_reg",
        "loss_objectness",
        "loss_rpn_box_reg"
    }

    assert set(loss_dict.keys()) == expected_losses

    for name, value in loss_dict.items():

        assert torch.isfinite(value).item(), (
            f"Invalid loss: {name}"
        )

        print(f"{name}: {value.item():.6f}")

    print(f"\nTotal loss: {total_loss.item():.6f}")

    assert total_loss.requires_grad

    # Check backward computation without updating model weights.

    sanity_scaler = GradScaler(
        "cuda",
        enabled=CFG["amp"]
    )

    sanity_scaler.scale(total_loss).backward()

    gradient = (
        model.roi_heads
        .box_predictor
        .cls_score
        .weight.grad
    )

    assert gradient is not None
    assert torch.isfinite(gradient).all().item()
    assert gradient.abs().sum().item() > 0

    model.zero_grad(set_to_none=True)

    del images, targets
    del loss_dict, total_loss, gradient, sanity_scaler

    torch.cuda.empty_cache()

    print("\nFORWARD AND BACKWARD CHECK: PASSED")

    seed_everything(CFG["seed"])
    del model
    model = build_model(pretrained=True).to(device)


# ============================================================
# CELL 13: Optimizer, scheduler and checkpoint initialization
# ============================================================

optimizer = torch.optim.SGD(

    [
        p for p in model.parameters()
        if p.requires_grad
    ],

    lr=CFG["learning_rate"],
    momentum=CFG["momentum"],
    weight_decay=CFG["weight_decay"]
)


scheduler = torch.optim.lr_scheduler.StepLR(

    optimizer,

    step_size=CFG["step_size"],
    gamma=CFG["gamma"]
)


scaler = GradScaler(
    "cuda",
    enabled=CFG["amp"]
)


BEST_PATH = RUN_DIR / "best_model.pth"

LAST_PATH = RUN_DIR / "last_checkpoint.pth"

HISTORY_PATH = RUN_DIR / "training_history.csv"


start_epoch = 0

best_map = -float("inf")

best_epoch = None

history = []


def atomic_torch_save(data, path):

    temp_path = path.with_suffix(".tmp")

    torch.save(data, temp_path)

    os.replace(temp_path, path)


if RESUME:

    checkpoint = torch.load(

        RESUME_PATH,
        map_location="cpu",
        weights_only=True
    )

    assert checkpoint["config"] == CFG

    assert (
        checkpoint["dataset_fingerprint"]
        == dataset_fingerprint
    )

    model.load_state_dict(checkpoint["model"])

    optimizer.load_state_dict(checkpoint["optimizer"])

    scheduler.load_state_dict(checkpoint["scheduler"])

    scaler.load_state_dict(checkpoint["scaler"])

    start_epoch = checkpoint["epoch"] + 1

    best_map = checkpoint["best_map"]

    best_epoch = checkpoint["best_epoch"]

    history = checkpoint["history"]

    assert BEST_PATH.exists(), (
        "Restore the saved best model as well."
    )

    pd.DataFrame(history).to_csv(
        HISTORY_PATH, index=False
    )

    restore_rng(checkpoint["rng"])
    del checkpoint

    print("Resuming from epoch:", start_epoch + 1)

else:

    print("Starting fresh training from COCO weights.")


print("Optimizer:", optimizer)

print("Current learning rate:", optimizer.param_groups[0]["lr"])

# ============================================================
# CELL 14: Training function for one epoch
# ============================================================

def train_one_epoch(model, loader, optimizer, scaler, epoch):

    model.train()

    # Deterministic epoch-specific seeding.
    # Helps reproduce the data order when resuming.

    epoch_seed = CFG["seed"] + epoch

    seed_everything(epoch_seed)

    train_generator.manual_seed(epoch_seed)

    loss_totals = {

        "loss_total": 0.0,

        "loss_classifier": 0.0,
        "loss_box_reg": 0.0,

        "loss_objectness": 0.0,
        "loss_rpn_box_reg": 0.0
    }

    sample_count = 0

    skipped_updates = 0

    progress = tqdm(

        loader,

        desc=f"Training epoch {epoch + 1}",

        leave=True
    )

    for batch_idx, (images, targets) in enumerate(progress):

        batch_size = len(images)

        images = [

            img.to(device, non_blocking=True)

            for img in images
        ]

        targets = [

            {
                key: value.to(
                    device,
                    non_blocking=True
                )

                for key, value in target.items()
            }

            for target in targets
        ]

        optimizer.zero_grad(set_to_none=True)

        with autocast(

            device_type="cuda",

            enabled=CFG["amp"]
        ):

            loss_dict = model(images, targets)

            loss = sum(loss_dict.values())

        if not torch.isfinite(loss).item():

            raise RuntimeError(

                f"Non-finite loss at epoch "
                f"{epoch + 1}, batch {batch_idx}"
            )

        scaler.scale(loss).backward()

        scale_before = scaler.get_scale()

        scaler.step(optimizer)

        scaler.update()

        # A reduced scale indicates an overflow and
        # a skipped optimizer update during AMP training.

        if scaler.get_scale() < scale_before:

            skipped_updates += 1

        loss_totals["loss_total"] += (
            loss.item() * batch_size
        )

        for name, value in loss_dict.items():

            loss_totals[name] += (
                value.item() * batch_size
            )

        sample_count += batch_size

        if batch_idx % 50 == 0:

            progress.set_postfix({

                "loss": f"{loss.item():.4f}",

                "avg": (
                    f"{loss_totals['loss_total'] / sample_count:.4f}"
                )
            })


    epoch_losses = {

        name: value / sample_count

        for name, value in loss_totals.items()
    }

    epoch_losses["amp_skipped_updates"] = skipped_updates

    assert sample_count == len(loader.dataset)

    return epoch_losses
class BatchSample:
    def __init__(self, loader, count):
        self.loader = loader
        self.count = count
        self.dataset = range(count * CFG["batch_size"])

    def __iter__(self):
        return itertools.islice(iter(self.loader), self.count)

    def __len__(self):
        return self.count

def run_benchmark():
    assert train_ds.augment and not val_ds.augment
    assert len(train_loader) == 1725 and len(val_loader) == 432
    assert tuple(model.transform.min_size) == tuple(CFG["min_size"])
    # Exercise all angles and both flip branches against real annotations.
    for angle in CFG["augmentation"]["rotation_angles"]:
        for flip in (0.0, 0.99):
            with patch("random.choice", return_value=angle), patch("random.random", return_value=flip):
                image, target = train_ds[0]
            box = target["boxes"][0]
            assert box[0] >= 0 and box[1] >= 0 and box[2] <= image.shape[2] and box[3] <= image.shape[1]
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    losses = train_one_epoch(model, BatchSample(train_loader, 100), optimizer, scaler, 0)
    torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started
    allocated = torch.cuda.max_memory_allocated() / 2**30
    reserved = torch.cuda.max_memory_reserved() / 2**30
    started = time.perf_counter()
    metrics, predictions = evaluate(model, BatchSample(val_loader, 32), save_predictions=True)
    torch.cuda.synchronize()
    val_seconds = time.perf_counter() - started
    assert len(predictions) == 128
    assert model.training and tuple(model.transform.min_size) == tuple(CFG["min_size"])
    assert model.transform.max_size == CFG["max_size"]
    scheduler.step()
    state = capture_rng()
    checkpoint = RUN_DIR / "resume_roundtrip.pth"
    atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                       "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                       "rng": state, "epoch": 0, "config": CFG,
                       "dataset_fingerprint": dataset_fingerprint}, checkpoint)
    def draw_rng():
        return (random.random(), float(np.random.rand()), torch.rand(1).item(),
                torch.rand(1, device=device).item(), torch.rand(1, generator=train_generator).item(),
                torch.rand(1, generator=val_generator).item())
    expected = draw_rng()
    loaded = torch.load(checkpoint, map_location="cpu", weights_only=True)
    restored = build_model(pretrained=True).to(device)
    target_opt = torch.optim.SGD([p for p in restored.parameters() if p.requires_grad],
                                 lr=CFG["learning_rate"], momentum=CFG["momentum"], weight_decay=CFG["weight_decay"])
    target_sched = torch.optim.lr_scheduler.StepLR(target_opt, step_size=CFG["step_size"], gamma=CFG["gamma"])
    target_scaler = GradScaler("cuda", enabled=CFG["amp"])
    restored.load_state_dict(loaded["model"])
    target_opt.load_state_dict(loaded["optimizer"])
    target_sched.load_state_dict(loaded["scheduler"])
    target_scaler.load_state_dict(loaded["scaler"])
    restore_rng(loaded["rng"])
    assert all(torch.equal(value, restored.state_dict()[name]) for name, value in model.state_dict().items())
    assert target_opt.param_groups[0]["lr"] == optimizer.param_groups[0]["lr"]
    assert target_opt.state and len(target_opt.state) == len(optimizer.state)
    assert all(torch.equal(old["momentum_buffer"], new["momentum_buffer"])
               for old, new in zip(optimizer.state.values(), target_opt.state.values()))
    assert target_sched.state_dict() == scheduler.state_dict()
    assert target_scaler.state_dict() == scaler.state_dict()
    assert draw_rng() == expected
    del restored, target_opt, loaded
    checkpoint.unlink()
    hours = ((train_seconds / 100 * len(train_loader) + val_seconds / 32 * len(val_loader)) *
             CFG["epochs"] + val_seconds / 32 * len(val_loader)) / 3600
    report = {"train_batches": 100, "train_seconds": train_seconds, "images_per_second": 400 / train_seconds,
              "peak_allocated_gib": allocated, "peak_reserved_gib": reserved,
              "validation_batches": 32, "validation_seconds": val_seconds,
              "projected_hours": hours, "projected_usd_at_0_89_per_hour": hours * 0.89,
              "benchmark_losses": losses, "benchmark_metrics": metrics, "resume_roundtrip_passed": True,
              "max_resolution": json.loads((RUN_DIR / "max_resolution_memory.json").read_text())}
    save_json(report, RUN_DIR / "report.json")
    save_json(predictions, RUN_DIR / "sample_predictions.json")
    print(json.dumps(report, indent=2))


if args.mode == "benchmark":
    run_benchmark()
else:
    # ============================================================
    # CELL 15: Official training and checkpoint saving
    # ============================================================

    print("=" * 65)

    print("EXPERIMENT:", CFG["experiment_id"])

    print("Training images:", len(train_ds))
    print("Validation images:", len(val_ds))

    print("Total epochs:", CFG["epochs"])
    print("Batch size:", CFG["batch_size"])

    print("=" * 65)


    for epoch in range(start_epoch, CFG["epochs"]):

        epoch_start = time.perf_counter()

        current_lr = optimizer.param_groups[0]["lr"]

        torch.cuda.reset_peak_memory_stats(device)

        # --------------------------------------------------------
        # 1. Training
        # --------------------------------------------------------

        train_start = time.perf_counter()

        train_losses = train_one_epoch(

            model,

            train_loader,

            optimizer,

            scaler,

            epoch
        )

        torch.cuda.synchronize(device)

        train_time = time.perf_counter() - train_start

        peak_memory_gb = (
            torch.cuda.max_memory_allocated(device)
            / 1024**3
        )

        # --------------------------------------------------------
        # 2. Validation
        # --------------------------------------------------------

        val_start = time.perf_counter()

        val_metrics, _ = evaluate(
            model,
            val_loader
        )

        torch.cuda.synchronize(device)

        val_time = time.perf_counter() - val_start

        current_map = val_metrics["map"]

        current_map50 = val_metrics["map_50"]

        # --------------------------------------------------------
        # 3. Learning-rate scheduling
        # --------------------------------------------------------

        scheduler.step()

        # --------------------------------------------------------
        # 4. Record experiment history
        # --------------------------------------------------------

        epoch_record = {

            "epoch": epoch + 1,

            "learning_rate": current_lr,

            **train_losses,

            **val_metrics,

            "train_time_seconds": train_time,

            "val_time_seconds": val_time,

            "epoch_time_seconds": (
                time.perf_counter() - epoch_start
            ),

            "peak_gpu_memory_gb": peak_memory_gb
        }

        history.append(epoch_record)

        # --------------------------------------------------------
        # 5. Save best-performing model
        # --------------------------------------------------------

        improved = current_map > best_map

        if improved:

            best_map = current_map

            best_epoch = epoch + 1

            atomic_torch_save(
                model.state_dict(),
                BEST_PATH
            )

            save_json({

                "best_epoch": best_epoch,

                "selection_metric": "map",

                "metrics": val_metrics

            }, RUN_DIR / "best_model_info.json")

        # --------------------------------------------------------
        # 6. Save full training checkpoint
        # --------------------------------------------------------

        checkpoint = {

            "epoch": epoch,

            "model": model.state_dict(),

            "optimizer": optimizer.state_dict(),

            "scheduler": scheduler.state_dict(),

            "scaler": scaler.state_dict(),

            "best_map": best_map,

            "best_epoch": best_epoch,

            "history": history,

            "config": CFG,

            "dataset_fingerprint": dataset_fingerprint,
            "rng": capture_rng()
        }

        atomic_torch_save(
            checkpoint,
            LAST_PATH
        )

        del checkpoint

        # --------------------------------------------------------
        # 7. Save structured training history
        # --------------------------------------------------------

        pd.DataFrame(history).to_csv(

            HISTORY_PATH,

            index=False
        )

        # --------------------------------------------------------
        # 8. Epoch summary
        # --------------------------------------------------------

        print("\n" + "=" * 65)

        print(f"Epoch {epoch + 1}/{CFG['epochs']}")

        print(f"Learning rate: {current_lr:.6f}")

        print(
            f"Total training loss: "
            f"{train_losses['loss_total']:.6f}"
        )

        print(
            f"Classification loss: "
            f"{train_losses['loss_classifier']:.6f}"
        )

        print(
            f"Box regression loss: "
            f"{train_losses['loss_box_reg']:.6f}"
        )

        print(
            f"RPN objectness loss: "
            f"{train_losses['loss_objectness']:.6f}"
        )

        print(
            f"RPN box regression loss: "
            f"{train_losses['loss_rpn_box_reg']:.6f}"
        )

        print(f"mAP@0.5:0.95: {current_map:.4f}")

        print(f"AP@0.5: {current_map50:.4f}")

        print(f"AP@0.75: {val_metrics['map_75']:.4f}")

        print(
            f"Training time: {train_time / 60:.2f} min"
        )

        print(
            f"Validation time: {val_time / 60:.2f} min"
        )

        print(
            f"Peak GPU memory: {peak_memory_gb:.2f} GB"
        )

        print(
            f"AMP skipped updates: "
            f"{train_losses['amp_skipped_updates']}"
        )

        if improved:

            print("New best model saved.")

        print(f"Best epoch so far: {best_epoch}")

        print(f"Best mAP so far: {best_map:.4f}")

        print("=" * 65)


    print("\nTRAINING COMPLETED")

    print("Best epoch:", best_epoch)

    print("Best mAP:", best_map)

    print("Best model:", BEST_PATH)

    # ============================================================
    # CELL 16: Final evaluation of the selected best checkpoint
    # ============================================================

    assert BEST_PATH.exists(), "Best model not found."

    model.load_state_dict(

        torch.load(

            BEST_PATH,

            map_location="cpu",

            weights_only=True
        )
    )

    model.to(device)

    model.eval()


    final_metrics, final_predictions = evaluate(

        model,

        val_loader,

        save_predictions=True
    )


    assert len(final_predictions) == len(val_ds)

    assert {

        record["image_id"]

        for record in final_predictions

    } == set(val_ids)


    save_json({

        "experiment_id": CFG["experiment_id"],

        "checkpoint_epoch": best_epoch,

        "dataset_fingerprint": dataset_fingerprint,

        "metrics": final_metrics

    }, RUN_DIR / "validation_metrics.json")


    save_json(

        final_predictions,

        RUN_DIR / "validation_predictions.json"
    )


    print("=" * 60)

    print("FINAL VALIDATION RESULTS")

    print("Best epoch:", best_epoch)

    print(f"mAP@0.5:0.95: {final_metrics['map']:.4f}")
    print(f"AP@0.5:       {final_metrics['map_50']:.4f}")
    print(f"AP@0.75:      {final_metrics['map_75']:.4f}")

    print(f"AP small:     {final_metrics['map_small']:.4f}")
    print(f"AP medium:    {final_metrics['map_medium']:.4f}")
    print(f"AP large:     {final_metrics['map_large']:.4f}")

    print(f"AR@1:         {final_metrics['mar_1']:.4f}")
    print(f"AR@10:        {final_metrics['mar_10']:.4f}")
    print(f"AR@100:       {final_metrics['mar_100']:.4f}")

    print("=" * 60)

    FIG_DIR = RUN_DIR / "figures"
    FIG_DIR.mkdir(exist_ok=True)
    df = pd.read_csv(HISTORY_PATH)
    plt.figure(figsize=(8, 5))

    plt.plot(

        df["epoch"],

        df["loss_total"],

        marker="o",

        label="Total training loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Faster R-CNN RGB: Training Loss")

    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(

        FIG_DIR / "training_loss.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.show()

    plt.figure(figsize=(9, 5))

    for column, label in [

        ("loss_classifier", "Classification"),

        ("loss_box_reg", "Box regression"),

        ("loss_objectness", "RPN objectness"),

        ("loss_rpn_box_reg", "RPN box regression")
    ]:

        plt.plot(

            df["epoch"],

            df[column],

            marker="o",

            label=label
        )

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Faster R-CNN RGB: Loss Components")

    plt.grid(alpha=0.3)
    plt.legend()

    plt.tight_layout()

    plt.savefig(

        FIG_DIR / "loss_components.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.show()

    plt.figure(figsize=(9, 5))

    plt.plot(

        df["epoch"],

        df["map_50"],

        marker="o",

        label="AP@0.5"
    )

    plt.plot(

        df["epoch"],

        df["map"],

        marker="s",

        label="mAP@0.5:0.95"
    )

    plt.plot(

        df["epoch"],

        df["map_75"],

        marker="^",

        label="AP@0.75"
    )

    plt.axvline(

        best_epoch,

        linestyle="--",

        label=f"Best epoch ({best_epoch})"
    )

    plt.xlabel("Epoch")

    plt.ylabel("Average Precision")

    plt.ylim(0, 1.05)

    plt.title("Faster R-CNN RGB: Validation Performance")

    plt.legend()

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIG_DIR / "validation_ap.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.show()

    plt.figure(figsize=(8, 4))

    plt.step(

        df["epoch"],

        df["learning_rate"],

        where="post"
    )

    plt.yscale("log")

    plt.xlabel("Epoch")

    plt.ylabel("Learning rate")

    plt.title("Faster R-CNN RGB: Learning Rate Schedule")

    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(

        FIG_DIR / "learning_rate.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.show()

    # ============================================================
    # CELL 18: Visualize qualitative detection results
    # ============================================================

    VIS_THRESHOLD = 0.5

    rng = random.Random(CFG["seed"])

    samples = rng.sample(final_predictions, 9)

    fig, axes = plt.subplots(3, 3, figsize=(18, 11))


    for ax, sample in zip(axes.flat, samples):

        image_id = sample["image_id"]

        with Image.open(
            IMG_DIR / f"{image_id}.jpg"
        ) as image:

            image = image.convert("RGB")

        ax.imshow(image)

        # --------------------------------------------------------
        # Ground truth: green dashed box
        # --------------------------------------------------------

        for box in sample["ground_truth"]["boxes"]:

            xmin, ymin, xmax, ymax = box

            rect = patches.Rectangle(

                (xmin, ymin),

                xmax - xmin,

                ymax - ymin,

                linewidth=2,

                edgecolor="lime",

                linestyle="--",

                facecolor="none"
            )

            ax.add_patch(rect)

        # --------------------------------------------------------
        # Predictions: red box
        # --------------------------------------------------------

        predictions = sample["predictions"]

        for box, score in zip(

            predictions["boxes"],

            predictions["scores"]
        ):

            if score < VIS_THRESHOLD:

                continue

            xmin, ymin, xmax, ymax = box

            rect = patches.Rectangle(

                (xmin, ymin),

                xmax - xmin,

                ymax - ymin,

                linewidth=2,

                edgecolor="red",

                facecolor="none"
            )

            ax.add_patch(rect)

            ax.text(

                xmin,

                max(0, ymin - 5),

                f"leak {score:.2f}",

                color="white",

                fontsize=9,

                bbox={
                    "facecolor": "red",
                    "alpha": 0.8
                }
            )

        ax.set_title(image_id)

        ax.axis("off")


    fig.suptitle(

        "Faster R-CNN RGB: Ground Truth vs Predictions",

        fontsize=16
    )

    legend_items = [

        patches.Patch(

            facecolor="none",

            edgecolor="lime",

            linestyle="--",

            label="Ground truth"
        ),

        patches.Patch(

            facecolor="none",

            edgecolor="red",

            label="Prediction"
        )
    ]

    fig.legend(

        handles=legend_items,

        loc="lower center",

        ncol=2
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.95])

    plt.savefig(

        FIG_DIR / "qualitative_results.png",

        dpi=300,

        bbox_inches="tight"
    )

    plt.show()


    save_json({

        "visualization_seed": CFG["seed"],

        "confidence_threshold": VIS_THRESHOLD,

        "image_ids": [
            sample["image_id"]
            for sample in samples
        ]

    }, RUN_DIR / "qualitative_samples.json")

    # ============================================================
    # CELL 19: Save final experiment summary
    # ============================================================

    df = pd.read_csv(HISTORY_PATH)

    summary = {

        "experiment_id": CFG["experiment_id"],

        "status": "completed",

        "architecture": CFG["architecture"],

        "representation": CFG["representation"],

        "dataset_version": CFG["dataset_version"],

        "dataset_fingerprint": dataset_fingerprint,

        "seed": CFG["seed"],

        "completed_epochs": len(df),

        "best_epoch": best_epoch,

        "best_validation_metrics": final_metrics,

        "total_parameters": total_params,

        "trainable_parameters": trainable_params,

        "training_hours": float(
            df["train_time_seconds"].sum() / 3600
        ),

        "validation_hours": float(
            df["val_time_seconds"].sum() / 3600
        ),

        "mean_training_epoch_minutes": float(
            df["train_time_seconds"].mean() / 60
        ),

        "peak_gpu_memory_gb": float(
            df["peak_gpu_memory_gb"].max()
        ),

        "total_amp_skipped_updates": int(
            df["amp_skipped_updates"].sum()
        ),

        "hardware": environment["gpu"],

        "checkpoint_sha256": sha256_file(BEST_PATH)
    }


    assert len(df) == CFG["epochs"]


    save_json(

        summary,

        RUN_DIR / "experiment_summary.json"
    )


    print(json.dumps(summary, indent=4))

