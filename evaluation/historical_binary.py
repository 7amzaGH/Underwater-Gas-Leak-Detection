"""Use the verified trained M3 model and its archived binary validation input."""
import json
import os
from pathlib import Path
import sys

from model_adapters import M1, file_hash

CHECKPOINTS = {
    "V0": "f2b3f71312002305e1a7fe9d4b130f698630d5781531d3e7f187cc85e6991fde",
    "V1": "6eadfdeb62c76172b9d33180467734d4049613a42cac020bc86db4125e6d7a2d",
}
BINARY_INPUT_SHA256 = "8f44ccd5165660e2cc9c749df56a1760d41e53e9a8cb6edbc3a9f4f512377d84"


class HistoricalBinary(M1):
    """Reuse M1's FP32 forward, NMS, output export and synchronized timing."""

    def __init__(self, variant, experiments, device):
        import cv2
        import numpy as np
        import torch
        import torchvision

        self.torch = torch
        self.device = torch.device(device)
        self.root = experiments / "yolov5n_binary"
        self.checkpoint = self.root / "official/weights/best.pt"
        binary_path = self.root / "binary_input.py"
        if file_hash(self.checkpoint) != CHECKPOINTS[variant]:
            raise ValueError(f"M3 {variant} checkpoint or binary input source differs from the verified archive")
        config_path = self.root / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        self.settings = config["validation"]
        if (config["variant"] != variant or config["representation"] != "binary"
                or self.settings["input_size"] != 640 or self.settings["precision"] != "FP32"
                or self.settings["tta"] or self.settings["multi_label"] or not self.settings["class_aware"]):
            raise ValueError(f"Unexpected archived M3 validation configuration: {config_path}")
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
        os.environ["M3_MODE"] = "eval"
        sys.path[:0] = [str(self.root), str(self.root / "yolov5")]
        from binary_input import letterbox
        from models.experimental import attempt_load
        from utils.general import non_max_suppression, scale_boxes

        def prepare(mask, **_):
            # read_binary in the archive is fixed to VOC dimensions. The external
            # adapter already verifies native grayscale uint8 values and dimensions.
            if mask.ndim == 3:
                sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "preprocessing"))
                from pipeline import preprocess
                mask = preprocess(mask)
            image = cv2.cvtColor(mask, cv2.COLOR_GRAY2RGB)
            padded, (sx, sy), (left, top) = letterbox(image)
            return padded, (sy, sx), (left, top)

        self.letterbox, self.nms, self.scale = prepare, non_max_suppression, scale_boxes
        self.representations = {variant, "RGB"}
        checks = {}
        for width, height, left, top in ((640,480,0,80), (320,240,160,200)):
            mask = np.zeros((height,width), dtype=np.uint8)
            mask[0,0] = mask[-1,-1] = 255
            padded, ratio, pad = prepare(mask)
            assert padded.shape == (640,640,3) and ratio == (1,1) and pad == (left,top)
            assert np.array_equal(padded[top:top+height,left:left+width,0],mask)
            assert np.array_equal(padded[:,:,0],padded[:,:,1]) and np.array_equal(padded[:,:,1],padded[:,:,2])
            assert np.count_nonzero(padded)==6
            native = torch.tensor([[0,0,width,height],[1,2,width-1,height-2],
                                   [-3,-4,width+3,height+4],[0,-8,5,-1]],dtype=torch.float32)
            model = native + torch.tensor([left,top,left,top])
            result = scale_boxes((640,640),model,(height,width),(ratio,pad))
            expect = torch.tensor([[0,0,width,height],[1,2,width-1,height-2],
                                   [0,0,width,height],[0,0,5,0]],dtype=torch.float32)
            assert torch.equal(result,expect)
            checks[f"{width}x{height}"] = dict(gain=ratio[0], left=left, top=top,
                                                roundtrip_exact=True, clipping=True, degenerate_retained=True)
        self.model = attempt_load(str(self.checkpoint), device=self.device, fuse=False)
        self.metadata = dict(model="yolov5n-binary-historical", checkpoint=str(self.checkpoint),
                             checkpoint_sha256=CHECKPOINTS[variant], config_sha256=file_hash(config_path),
                             binary_input_sha256=file_hash(binary_path), variant=variant,
                             settings=self.settings, geometry_checks=checks, fused=False, precision="FP32",
                             tta=False, tf32=False, device=str(self.device), torch=torch.__version__,
                             torchvision=torchvision.__version__, cuda=torch.version.cuda,
                             gpu=torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None)


def create(args):
    return HistoricalBinary("V0", args.project.resolve(), args.device)
