"""Model adapters return all retained native-coordinate candidates and stage timings."""
import hashlib
import json
import os
from pathlib import Path
import sys
from time import perf_counter

PROJECT = Path(__file__).resolve().parent.parent
BEST = {
    "m1": ("yolov5n_rgb", "official/weights/best.pt",
           "96b05aa602ca648beec24435389fda5a277e15f904d8217171eb389905a3f366"),
    "m2": ("faster_rcnn_rgb", "best_model.pth",
           "90e3b6ca9b1df45fbe820e691cd8eed4b501a777b43e46bba8dc542378cb8fa6"),
}
FROZEN_HASH = "7a5a79a60d44351a4c4aaf7f06e99d15ebddc55d8fb9976d671fc926136ddd74"


def file_hash(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Neural:
    representations = {"RGB"}
    def __init__(self, name, project, device, checkpoint=None):
        import torch
        import torchvision
        self.torch = torch
        self.device = torch.device(device)
        folder, rel, expected = BEST[name]
        self.root = project / folder
        self.checkpoint = self.root / rel if checkpoint is None else Path(checkpoint)
        actual = file_hash(self.checkpoint)
        if checkpoint is None and actual != expected:
            raise ValueError(f"Checkpoint hash mismatch: {self.checkpoint}")
        config_path = (self.root / "config.json" if checkpoint is None else
                       PROJECT / "models/faster_rcnn/configs/rgb.json")
        self.config = json.loads(config_path.read_text(encoding="utf-8"))
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        self.metadata = dict(model=name, checkpoint=str(self.checkpoint), checkpoint_sha256=actual,
                             config_sha256=file_hash(config_path), architecture=self.config["architecture"],
                             device=str(self.device), torch=torch.__version__, torchvision=torchvision.__version__,
                             cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                             precision="FP32", tf32=False, tta=False)

    def mark(self):
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
        return perf_counter()


class M1(Neural):
    def __init__(self, project, device):
        super().__init__("m1", project, device)
        os.environ.setdefault("M1_MODE", "eval")
        sys.path[:0] = [str(self.root), str(self.root / "yolov5")]
        from models.experimental import attempt_load
        from utils.augmentations import letterbox
        from utils.general import non_max_suppression, scale_boxes
        self.letterbox, self.nms, self.scale = letterbox, non_max_suppression, scale_boxes
        self.model = attempt_load(str(self.checkpoint), device=self.device, fuse=False)
        self.settings = self.config["validation"]
        self.metadata["settings"] = self.settings
        self.metadata["fused"] = False

    def predict(self, images):
        import numpy as np
        torch = self.torch
        size = self.settings["input_size"]
        begin = self.mark()
        prepared = [self.letterbox(img, new_shape=(size, size), auto=False, scaleFill=False,
                                   scaleup=False, stride=32) for img in images]
        array = np.stack([p[0].transpose(2, 0, 1) for p in prepared])
        batch = torch.from_numpy(array).to(self.device).float() / 255
        with torch.inference_mode():
            ready = self.mark()
            output = self.model(batch, augment=False)[0]
            inferred = self.mark()
            detections = self.nms(output, conf_thres=self.settings["conf_floor"],
                                  iou_thres=self.settings["nms_iou"], multi_label=False,
                                  agnostic=False, max_det=self.settings["max_det"])
            results = []
            for image, (_, ratio, pad), det in zip(images, prepared, detections):
                model_boxes = det[:, :4].clone()
                # Archive remaps with scale_boxes, which clips to native bounds.
                self.scale((size, size), det[:, :4], image.shape[:2], (ratio, pad))
                results.append([dict(box=row[:4], score=row[4], category_id=1, model_box=raw)
                                for row, raw in zip(det.cpu().tolist(), model_boxes.cpu().tolist())])
            finished = self.mark()
        return results, elapsed(begin, ready, inferred, finished)


class M2(Neural):
    def __init__(self, project, device, checkpoint=None):
        super().__init__("m2", project, device, checkpoint=checkpoint)
        from torchvision.models.detection import fasterrcnn_resnet50_fpn
        from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
        cfg = self.config
        kwargs = {k: cfg[k] for k in ("box_score_thresh", "box_nms_thresh", "box_detections_per_img",
                                      "rpn_nms_thresh", "rpn_pre_nms_top_n_test", "rpn_post_nms_top_n_test",
                                      "rpn_pre_nms_top_n_train", "rpn_post_nms_top_n_train")}
        kwargs.update(min_size=cfg["evaluation_min_size"], max_size=cfg["evaluation_max_size"])
        model = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None, **kwargs)
        model.roi_heads.box_predictor = FastRCNNPredictor(model.roi_heads.box_predictor.cls_score.in_features,
                                                         cfg["num_classes"])
        model.load_state_dict(self.torch.load(self.checkpoint, map_location="cpu", weights_only=True))
        self.model = model.to(self.device).float().eval()
        self.metadata["settings"] = kwargs
        self.metadata["timing_note"] = "ROI and RPN filtering/NMS are inside inference_ms"

    def predict(self, images):
        from collections import OrderedDict
        torch = self.torch
        begin = self.mark()
        sizes = [img.shape[:2] for img in images]
        with torch.inference_mode():
            inputs = [torch.from_numpy(img).permute(2, 0, 1).contiguous().to(self.device).float() / 255
                      for img in images]
            transformed, _ = self.model.transform(inputs, None)
            ready = self.mark()
            features = self.model.backbone(transformed.tensors)
            if isinstance(features, torch.Tensor):
                features = OrderedDict([("0", features)])
            proposals, _ = self.model.rpn(transformed, features, None)
            candidates, _ = self.model.roi_heads(features, proposals, transformed.image_sizes, None)
            inferred = self.mark()
            model_boxes = [x["boxes"].clone() for x in candidates]
            native = self.model.transform.postprocess(candidates, transformed.image_sizes, sizes)
            results = [[dict(box=b, score=s, category_id=c, model_box=m)
                        for b,s,c,m in zip(x["boxes"].cpu().tolist(), x["scores"].cpu().tolist(),
                                           x["labels"].cpu().tolist(), raw.cpu().tolist())]
                       for x, raw in zip(native, model_boxes)]
            finished = self.mark()
        return results, elapsed(begin, ready, inferred, finished)


def elapsed(begin, ready, inferred, finished):
    return dict(preprocess_ms=1000*(ready-begin), inference_ms=1000*(inferred-ready),
                postprocess_ms=1000*(finished-inferred))


def decode(data, representation, model):
    import cv2
    import numpy as np
    from PIL import Image
    from io import BytesIO
    if model == "faster-rcnn-rgb" and representation == "RGB":
        with Image.open(BytesIO(data)) as image:
            return np.array(image.convert("RGB"))
    flag = cv2.IMREAD_COLOR if representation == "RGB" else cv2.IMREAD_UNCHANGED
    if representation == "RGB" and model.startswith("lcc"):
        flag |= cv2.IMREAD_IGNORE_ORIENTATION
    array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), flag)
    if array is None:
        raise ValueError("Image decode failed")
    if representation == "RGB":
        return cv2.cvtColor(array, cv2.COLOR_BGR2RGB)
    if array.ndim != 2 or array.dtype != np.uint8 or not np.isin(array, [0, 255]).all():
        raise ValueError("Expected an 8-bit single-channel binary PNG")
    return array


class LargestComponent:
    def __init__(self, project, variant):
        import cv2
        import numpy as np
        sys.path.insert(0, str(PROJECT / "preprocessing"))
        sys.path.insert(0, str(PROJECT / "models/lcc"))
        from pipeline import preprocess
        from largest_component import largest_component
        cv2.setNumThreads(1)
        self.component = largest_component
        self.preprocess = preprocess
        self.representations = {"RGB"}
        self.metadata = dict(model="lcc", device="cpu", opencv=cv2.__version__, numpy=np.__version__,
                             score="foreground_area_fraction")

    def predict(self, images):
        begin = perf_counter()
        masks = [self.preprocess(img)
                 if img.ndim == 3 else img for img in images]
        ready = perf_counter()
        components = [self.component(mask)[0] for mask in masks]
        inferred = perf_counter()
        results = [[dict(box=list(d.box), score=d.normalized_area, category_id=1)] if d else []
                   for d in components]
        return results, elapsed(begin, ready, inferred, perf_counter())
