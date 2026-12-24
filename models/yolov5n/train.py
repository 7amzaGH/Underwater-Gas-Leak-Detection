import ast
import os
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
mode = sys.argv[1]
assert mode in {"benchmark","train"}
assert mode == "benchmark" or os.environ.get("M1_OFFICIAL_APPROVED")=="yes", "Official run requires approval"
resume = "--resume" in sys.argv[2:]
assert sys.argv[2:] in ([],["--resume"]) and (not resume or mode=="train")
os.environ["M1_MODE"]=mode
os.environ["YOLOv5_AUTOINSTALL"]="false"
os.environ["WANDB_MODE"]="disabled"
os.environ["COMET_MODE"]="DISABLED"
os.environ["MPLBACKEND"]="Agg"
os.chdir(root)
sys.path.insert(0,str(root/"yolov5"))
import json,platform,importlib.metadata
import torch,torchvision,cv2
import yaml
assert torch.cuda.is_available() and "4090" in torch.cuda.get_device_name(0)
assert torch.__version__=="2.8.0+cu129" and torchvision.__version__=="0.23.0+cu129"
import m1_hooks as m1
assert (root/"repository_commit.txt").read_text().strip()==m1.CONFIG["repository_commit"]
from train import main,parse_opt
from copy import deepcopy

opts=parse_opt(known=True)
opts.weights=str(root/"yolov5n.pt")
opts.data=str(root/"dataset.yaml")
opts.hyp=str(root/"hyp.yaml")
opts.project=str(root)
opts.name="benchmark" if mode=="benchmark" else "official"
opts.exist_ok=True
opts.epochs,opts.batch_size,opts.imgsz,opts.workers=50,16,640,4
opts.optimizer,opts.seed,opts.patience,opts.device="SGD",42,0,"0"
opts.multi_scale=True
opts.noplots=False
if resume:
    opts.resume=str(root/"official/weights/last.pt")
elif mode=="train":
    assert not (root/"official").exists(), "Official output already exists; use --resume"
m1.write_json(root/"environment.json",{"python":platform.python_version(),"torch":torch.__version__,
              "torchvision":torchvision.__version__,"cuda":torch.version.cuda,"gpu":torch.cuda.get_device_name(0),
              "opencv":cv2.__version__, **{p:importlib.metadata.version(p) for p in ("numpy","pycocotools","torchmetrics")}})
main(opts)
