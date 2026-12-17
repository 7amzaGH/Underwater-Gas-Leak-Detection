"""Stage a fresh training directory from user-supplied assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("representation", choices=["rgb", "binary"])
parser.add_argument("dataset", type=Path)
parser.add_argument("upstream", type=Path, help="Local git checkout of YOLOv5 v7.0")
parser.add_argument("initial_weights", type=Path)
parser.add_argument("run", type=Path)
args = parser.parse_args()
base = Path(__file__).resolve().parent
commit = "915bbf294bb74c859f0b41f1c23bc395014ea679"
expected = "4f180cf23ba0717ada0badd6c685026d73d48f184d00fc159c2641284b2ac0a3"
if hashlib.sha256(args.initial_weights.read_bytes()).hexdigest() != expected:
    parser.error("Expected the YOLOv5 v7.0 COCO initialization")
manifest = args.dataset / "manifest.json"
if json.loads(manifest.read_text())["binary"] != (args.representation == "binary"):
    parser.error("Dataset representation mismatch")
run = args.run.resolve()
run.mkdir(parents=True, exist_ok=False)
subprocess.run(["git","clone","--local",str(args.upstream.resolve()),str(run/"yolov5")],check=True)
subprocess.run(["git","checkout","--detach",commit],cwd=run/"yolov5",check=True)
(run/"repository_commit.txt").write_text(commit)
(run/"pretrained_sha256.txt").write_text(expected+"  yolov5n.pt")
shutil.copyfile(args.initial_weights,run/"yolov5n.pt")
shutil.copyfile(manifest,run/"dataset_manifest.json")
cfg=json.loads((base/"configs"/(args.representation+".json")).read_text())
cfg["dataset_root"]=str(args.dataset.resolve())
(run/"config.json").write_text(json.dumps(cfg,indent=2))
suffix=".txt" if args.representation=="rgb" else ""
prefix="" if suffix else "images/"
(run/"dataset.yaml").write_text("path: "+json.dumps(str(args.dataset.resolve()))+
    "\ntrain: "+prefix+"train"+suffix+"\nval: "+prefix+"val"+suffix+"\nnames: [leak]\nnc: 1\n")
shutil.copyfile(base/"augmentation.yaml",run/"hyp.yaml")
for p in (base/args.representation).glob("*.py"):
    shutil.copyfile(p,run/("m1_hooks.py" if p.name=="training_hooks.py" else p.name))
subprocess.run([sys.executable,str(base/"apply_patch.py")],cwd=run,check=True)
print(run/"run_training.py")
