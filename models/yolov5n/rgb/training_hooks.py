from pathlib import Path
from collections import Counter
from copy import deepcopy
from unittest.mock import patch
import json
import hashlib
import os
import random
import time
import platform

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchmetrics.detection import MeanAveragePrecision
import torchvision
import yaml

from geometry import augment_image_and_boxes
from utils.augmentations import letterbox
from utils.dataloaders import seed_worker
from utils.general import scale_boxes
from utils.torch_utils import smart_resume

ROOT = Path(__file__).resolve().parent
CONFIG = json.loads((ROOT / "config.json").read_text())
DATA = Path(CONFIG["dataset_root"])
MANIFEST = json.loads((ROOT / "dataset_manifest.json").read_text())
BY_ID = {row["image_id"]: row for row in MANIFEST["rows"]}
BENCHMARK = os.environ["M1_MODE"] == "benchmark"
SIZES = tuple(range(512, 769, 32))
BATCH_HISTOGRAM = Counter()
TRAIN_SECONDS = 0.0
BATCHES = 0
LAST_COMMON = None
RECORDS = []
STRESS = None
EFFECTIVE = None
VAL_SECONDS = 0.0
BENCH_LIMIT = 100
VAL_LIMIT = 12

def write_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)

def trusted_load(path, map_location="cpu"):
    path = Path(path).resolve(strict=True)
    if path == ROOT / "yolov5n.pt":
        with path.open("rb") as source:
            actual = hashlib.file_digest(source, "sha256").hexdigest()
        assert actual == (ROOT/"pretrained_sha256.txt").read_text().split()[0]
    else:
        assert path.is_relative_to(ROOT) and path.name in {"last.pt", "best.pt", "resume_probe.pt"}, path
    return torch.load(path, map_location=map_location, weights_only=False)

def save_checkpoint(state, path):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)

def capture_rng():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state_all())

def restore_rng(state):
    py, np_state, cpu, cuda = state
    random.setstate(py)
    np.random.set_state(np_state)
    torch.set_rng_state(cpu)
    torch.cuda.set_rng_state_all(cuda)

class RGBDataset(Dataset):
    def __init__(self, split):
        self.split = split
        self.rows = [row for row in MANIFEST["rows"] if row["split"] == split]
        self.n = len(self.rows)
        assert self.n == (6897 if split == "train" else 1725)
        self.im_files = [str(DATA / "images" / split / (r["image_id"]+".jpg")) for r in self.rows]
        self.labels = []
        self.shapes = np.tile((1280.,720.), (self.n,1))
        for row in self.rows:
            path = DATA / "labels" / split / (row["image_id"]+".txt")
            line = path.read_bytes()
            assert hashlib.sha256(line).hexdigest() == row["yolo_sha256"], path
            self.labels.append(np.asarray([list(map(float,line.split()))],dtype=np.float32))

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        path = self.im_files[i]
        bgr = cv2.imread(path)
        assert bgr is not None and bgr.shape == (720,1280,3), path
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        _,x,y,w,h = self.labels[i][0].astype(np.float64)
        boxes = np.array([[(x-w/2)*1280,(y-h/2)*720,(x+w/2)*1280,(y+h/2)*720]])
        assert np.allclose(boxes[0],self.rows[i]["xyxy"],rtol=0,atol=1e-4), path
        if self.split == "train":
            rgb, boxes, _ = augment_image_and_boxes(rgb,boxes)
        height,width = rgb.shape[:2]
        padded, ratio, pad = letterbox(rgb,new_shape=(640,640),auto=False,scaleFill=False,scaleup=False,stride=32)
        assert padded.shape == (640,640,3)
        sx,sy = round(width*ratio[0])/width,round(height*ratio[1])/height
        left,top = round(pad[0]-0.1),round(pad[1]-0.1)
        x1,y1,x2,y2 = (np.asarray(boxes[0])*[sx,sy,sx,sy]+[left,top,left,top])
        assert -1e-5 <= x1 < x2 <= 640.00001 and -1e-5 <= y1 < y2 <= 640.00001
        target = torch.tensor([[0.,0.,(x1+x2)/1280,(y1+y2)/1280,(x2-x1)/640,(y2-y1)/640]],dtype=torch.float32)
        return torch.from_numpy(np.ascontiguousarray(padded.transpose(2,0,1))),target,path,((720,1280),((sy,sx),(left,top)))

def collate(batch):
    images, labels, paths, shapes = zip(*batch)
    for i,label in enumerate(labels):
        label[:,0] = i
    return torch.stack(images),torch.cat(labels),paths,shapes

def create_dataloader(path,imgsz,batch_size,stride,single_cls=False,**kwargs):
    role = "train" if kwargs.get("augment",False) else "val"
    assert imgsz==640 and stride==32 and not single_cls
    assert Path(path).resolve() == DATA / f"{role}.txt"
    assert not any(kwargs.get(name) for name in ("cache","rect","quad","image_weights"))
    ds = RGBDataset(role)
    generator = torch.Generator().manual_seed(42 if role=="train" else 43)
    loader = DataLoader(ds,batch_size=batch_size,shuffle=role=="train",num_workers=kwargs["workers"],
                        pin_memory=True,worker_init_fn=seed_worker,collate_fn=collate,generator=generator)
    return loader, ds

def init_optimizer(model,opt,optimizer,amp,gs,accumulate,save_dir):
    global EFFECTIVE
    assert amp and gs == 32 and opt.epochs == 50 and opt.batch_size == 16
    EFFECTIVE = [{"index":i,"lr":g["lr"],"initial_lr":g["initial_lr"],"momentum":g["momentum"],
                  "weight_decay":g["weight_decay"],"nesterov":g["nesterov"],"parameters":len(g["params"])}
                 for i,g in enumerate(optimizer.param_groups)]
    assert {g["weight_decay"] for g in EFFECTIVE} == {0.0,0.0005}
    write_json(save_dir/"effective_optimizer.json",{"groups":EFFECTIVE,"nominal_batch":64,
                 "post_warmup_accumulation":int(accumulate),"amp":True,"optimizer":"SGD"})
    detect = model.model[-1]
    count = sum(p.numel() for p in model.parameters())
    assert detect.nc==1 and detect.nl==3 and detect.na==3 and model.yaml["depth_multiple"]==0.33
    assert model.yaml["width_multiple"]==0.25 and 1_700_000 < count < 2_000_000
    write_json(save_dir/"architecture.json",{"parameters":count,"strides":model.stride.tolist(),
               "anchors_per_head":detect.na,"heads":detect.nl,"nc":detect.nc,"model_yaml":model.yaml})

def metric():
    return MeanAveragePrecision(box_format="xyxy",iou_type="bbox",iou_thresholds=[round(.5+.05*i,2) for i in range(10)],
                                max_detection_thresholds=[1,10,100],backend="pycocotools")

def verify_metric():
    collector=metric()
    boxes=torch.tensor([[10.,10.,20.,20.]])
    gt={"boxes":boxes,"labels":torch.tensor([1])}
    pred={"boxes":boxes,"labels":torch.tensor([1]),"scores":torch.tensor([.9])}
    collector.update([pred],[gt])
    assert abs(collector.compute()["map"].item()-1)<1e-6
    collector.reset()
    collector.update([dict(pred,boxes=boxes+30)],[gt])
    assert collector.compute()["map"].item()==0

def begin_eval():
    global RECORDS, VAL_SECONDS
    RECORDS=[]
    torch.cuda.synchronize()
    VAL_SECONDS=time.perf_counter()

def record_prediction(pred,path,model_size,shapes,targets):
    ident=Path(path).stem
    row=BY_ID[ident]
    assert row["split"]=="val" and len(targets)==1 and int(targets[0,0])==0
    shape,ratio_pad=shapes
    assert tuple(model_size)==(640,640) and tuple(shape)==(720,1280), (model_size,shape)
    from utils.general import xywh2xyxy
    target_original=scale_boxes(model_size,xywh2xyxy(targets[:,1:5]),shape,ratio_pad)
    assert torch.allclose(target_original.cpu(),torch.tensor([row["xyxy"]],dtype=torch.float32),atol=2e-4,rtol=0)
    pred=pred.detach().clone()
    scale_boxes(model_size,pred[:,:4],shape,ratio_pad)
    assert len(pred)<=100 and torch.isfinite(pred).all() and (pred[:,5]==0).all()
    pred=pred.cpu()
    RECORDS.append({"image_id":ident,"width":1280,"height":720,"source_folder":row["source_folder"],
                   "predictions":{"boxes":pred[:,:4].tolist(),"scores":pred[:,4].tolist(),"labels":[1]*len(pred)},
                   "ground_truth":{"boxes":[row["xyxy"]],"labels":[1]}})

def finish_eval(save_dir, epoch, native, final=False):
    global LAST_COMMON, VAL_SECONDS
    torch.cuda.synchronize()
    count=VAL_LIMIT*32 if BENCHMARK else 1725
    assert len(RECORDS)==len({r["image_id"] for r in RECORDS})==count
    if not BENCHMARK:
        assert {r["image_id"] for r in RECORDS}=={r["image_id"] for r in MANIFEST["rows"] if r["split"]=="val"}
    evaluator=metric()
    def tensors(data):
        result={"boxes":torch.tensor(data["boxes"],dtype=torch.float32).reshape(-1,4),
                "labels":torch.tensor(data["labels"],dtype=torch.int64)}
        if "scores" in data:
            result["scores"]=torch.tensor(data["scores"],dtype=torch.float32)
        return result
    evaluator.update([tensors(r["predictions"]) for r in RECORDS],[tensors(r["ground_truth"]) for r in RECORDS])
    LAST_COMMON = {key:value.item() for key,value in evaluator.compute().items() if value.numel()==1}
    assert 0<=LAST_COMMON["map"]<=1
    VAL_SECONDS=time.perf_counter()-VAL_SECONDS
    document={"epoch":epoch+1,"dataset_fingerprint":MANIFEST["fingerprint"],"common":LAST_COMMON,
              "native":dict(zip(("precision","recall","map_50","map","box_loss","obj_loss","cls_loss"),map(float,native))),
              "validation_images":len(RECORDS),"evaluation_seconds":VAL_SECONDS}
    if final:
        write_json(save_dir/"validation_predictions.json",RECORDS)
        write_json(save_dir/"validation_metrics.json",document)
    else:
        target=save_dir/"validation"/f"epoch-{epoch+1:02}"
        target.mkdir(parents=True,exist_ok=True)
        write_json(target/"metrics.json",document)
        write_json(target/"predictions.json",RECORDS)
    return LAST_COMMON["map"]

def verify_geometry(save_dir):
    from matplotlib import pyplot as plt
    from matplotlib.patches import Rectangle
    sample=next(row for row in MANIFEST["rows"] if row["split"]=="train")
    src=cv2.cvtColor(cv2.imread(str(DATA/"images"/"train"/(sample["image_id"]+".jpg"))),cv2.COLOR_BGR2RGB)
    b=np.asarray([sample["xyxy"]],dtype=np.float64)
    fig,axes=plt.subplots(2,4,figsize=(14,7))
    for angle,axis in zip(range(0,360,45),axes.flat):
        with patch("random.choice",return_value=angle),patch("random.random",return_value=.9):
            rotated,boxes,_=augment_image_and_boxes(src,b)
        with patch("random.choice",return_value=angle),patch("random.random",return_value=.1):
            flipped,other,_=augment_image_and_boxes(src,b)
        x1,y1,x2,y2=boxes[0]
        width=rotated.shape[1]
        assert np.allclose(other,[[width-x2,y1,width-x1,y2]],atol=2e-4,rtol=0)
        assert flipped.shape==rotated.shape and 0<=x1<x2<=width and 0<=y1<y2<=rotated.shape[0]
        rad=np.deg2rad(angle)
        mat=np.array([[np.cos(rad),np.sin(rad)],[-np.sin(rad),np.cos(rad)]])
        corners=np.array([[0,0],[1280,0],[1280,720],[0,720]])
        center=np.array([640,360])
        bounds=(corners-center)@mat.T+center
        box_corners=np.array([[b[0,0],b[0,1]],[b[0,2],b[0,1]],[b[0,2],b[0,3]],[b[0,0],b[0,3]]])
        q=(box_corners-center)@mat.T+center-np.floor(bounds.min(0)+1e-8)
        assert np.allclose(boxes,[list(q.min(0))+list(q.max(0))],atol=2e-4,rtol=0)
        axis.imshow(rotated)
        axis.add_patch(Rectangle((x1,y1),x2-x1,y2-y1,fill=False,edgecolor="lime",linewidth=2))
        axis.set_title(f"{angle} degrees")
        axis.axis("off")
    fig.tight_layout()
    fig.savefig(save_dir/"augmentation_rotations.png",dpi=125)
    plt.close(fig)

def stress(model,loader,optimizer,compute_loss,save_dir):
    global STRESS
    rng=capture_rng()
    disposable=deepcopy(model).train()
    from utils.loss import ComputeLoss
    loss_function=ComputeLoss(disposable)
    device=next(model.parameters()).device
    images,targets,_,_=collate([loader.dataset[i] for i in range(16)])
    images=torch.nn.functional.interpolate(images.to(device).float()/255,size=(768,768),mode="bilinear",align_corners=False)
    trial=torch.optim.SGD(disposable.parameters(),lr=0.,momentum=.937)
    scaler=torch.amp.GradScaler("cuda")
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    for _ in range(2):
        trial.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda"):
            loss,items=loss_function(disposable(images),targets.to(device))
        assert items.shape==(3,) and torch.isfinite(items).all() and torch.isfinite(loss)
        scaler.scale(loss).backward()
        scaler.unscale_(trial)
        grad=next(p.grad for p in disposable.parameters() if p.grad is not None)
        assert torch.isfinite(grad).all() and torch.count_nonzero(grad)>0
        scaler.step(trial)
        scaler.update()
    torch.cuda.synchronize()
    STRESS={"size":768,"batch_size":16,"peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
            "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30,"loss_components":items.tolist()}
    write_json(save_dir/"max_resolution_memory.json",STRESS)
    del disposable,trial,loss_function,images
    torch.cuda.empty_cache()
    restore_rng(rng)

def begin_training():
    global TRAIN_SECONDS
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    TRAIN_SECONDS=time.perf_counter()

def train_batch(size,items):
    global BATCHES
    assert size in SIZES and items.shape==(3,) and torch.isfinite(items).all()
    BATCH_HISTOGRAM[size]+=1
    BATCHES+=1

def capture_benchmark():
    global TRAIN_SECONDS
    torch.cuda.synchronize()
    TRAIN_SECONDS={"seconds":time.perf_counter()-TRAIN_SECONDS,
                   "peak_allocated_gib":torch.cuda.max_memory_allocated()/2**30,
                   "peak_reserved_gib":torch.cuda.max_memory_reserved()/2**30}

def resume_probe(state,save_dir):
    from utils.torch_utils import ModelEMA, smart_optimizer
    path=save_dir/"resume_probe.pt"
    save_checkpoint(state,path)
    fresh=deepcopy(state["model"])
    fresh.requires_grad_(True)
    opt=smart_optimizer(fresh,"SGD",.01,.937,.0005)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda x: (1-x/50)*.99+.01)
    ema=ModelEMA(fresh)
    scaler=torch.amp.GradScaler("cuda")
    data=trusted_load(path)
    restored_fitness,start,epochs=smart_resume(data,opt,ema,str(path),50,True)
    fresh.load_state_dict(data["model"].state_dict())
    scheduler.load_state_dict(data["scheduler"])
    scaler.load_state_dict(data["scaler"])
    restore_rng(data["rng"])
    assert start==1 and epochs==50 and restored_fitness==data["best_fitness"]
    assert opt.state and len(opt.state)==len(data["optimizer"]["state"]) and ema.updates==data["updates"]
    assert all(torch.equal(old.cpu(),new.cpu()) for old,new in zip(state["model"].state_dict().values(),fresh.state_dict().values()))
    assert all(torch.equal(old.cpu(),new.cpu()) for old,new in zip(state["ema"].state_dict().values(),ema.ema.state_dict().values()))
    assert all(torch.equal(old["momentum_buffer"].cpu(),new["momentum_buffer"].cpu())
               for old,new in zip(state["optimizer"]["state"].values(),opt.state.values()))
    assert scheduler.state_dict()==state["scheduler"] and scaler.state_dict()==state["scaler"]
    again=capture_rng()
    assert again[0]==data["rng"][0] and np.array_equal(again[1][1],data["rng"][1][1])
    assert again[1][2:]==data["rng"][1][2:] and torch.equal(again[2],data["rng"][2])
    assert all(torch.equal(a,b) for a,b in zip(again[3],data["rng"][3]))
    path.unlink()

def benchmark_report(state,save_dir,nb,val_nb):
    assert BATCHES==BENCH_LIMIT
    resume_probe(state,save_dir)
    hours=((TRAIN_SECONDS["seconds"]/BENCH_LIMIT*nb+VAL_SECONDS/VAL_LIMIT*val_nb)*50+VAL_SECONDS/VAL_LIMIT*val_nb)/3600
    report={"train_batches":BATCHES,"train_images":16*BATCHES,**TRAIN_SECONDS,
            "images_per_second":16*BATCHES/TRAIN_SECONDS["seconds"],"stress":STRESS,
            "validation_batches":VAL_LIMIT,"validation_seconds":VAL_SECONDS,
            "nominal_sizes":SIZES,"observed_size_histogram":dict(sorted(BATCH_HISTOGRAM.items())),
            "projected_hours":hours,"estimated_usd_at_0_89_per_hour":hours*.89,
            "resume_roundtrip_passed":True,"validation_common_smoke_metrics":LAST_COMMON}
    write_json(save_dir/"report.json",report)
    print("BENCHMARK_COMPLETE",json.dumps(report),flush=True)

def epoch_metrics(save_dir,epoch,loss,lr):
    import csv
    path=save_dir/"training_history.csv"
    if path.exists():
        with path.open() as stream:
            history=[row for row in csv.DictReader(stream) if int(row["epoch"])<epoch+1]
    else:
        history=[]
    history.append({"epoch":epoch+1,"loss_box":float(loss[0]),"loss_objectness":float(loss[1]),
                    "loss_classification":float(loss[2]),"lr_bias":lr[0],"lr_weight":lr[1],"lr_norm":lr[2],**LAST_COMMON})
    tmp=path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        writer=csv.DictWriter(stream,fieldnames=history[-1].keys())
        writer.writeheader()
        writer.writerows(history)
    tmp.replace(path)

def final_artifacts(save_dir,best_epoch,last,best):
    import pandas as pd
    from matplotlib import pyplot as plt
    figures=save_dir/"figures"
    figures.mkdir(exist_ok=True)
    history=pd.read_csv(save_dir/"training_history.csv")
    for names,filename in ((("loss_box","loss_objectness","loss_classification"),"loss_components"),
                           (("map","map_50","map_75"),"validation_ap"),
                           (("lr_bias","lr_weight","lr_norm"),"learning_rate")):
        ax=history.plot(x="epoch",y=list(names))
        ax.figure.savefig(figures/f"{filename}.png",dpi=150,bbox_inches="tight")
        plt.close(ax.figure)
    import shutil
    for name in ("PR_curve.png","F1_curve.png","P_curve.png","R_curve.png","val_batch0_pred.jpg","val_batch0_labels.jpg"):
        src=save_dir/name
        if src.exists():
            shutil.copy2(src,figures/name)
    assert (figures/"PR_curve.png").is_file(), "Native PR curve missing"
    with best.open("rb") as stream:
        checksum=hashlib.file_digest(stream,"sha256").hexdigest()
    write_json(save_dir/"experiment_summary.json",{"experiment_id":CONFIG["experiment_id"],"status":"completed",
               "best_epoch":best_epoch+1,"completed_epochs":len(history),"best_checkpoint_sha256":checksum,
               "dataset_fingerprint":MANIFEST["fingerprint"],"best_validation_metrics":LAST_COMMON})
