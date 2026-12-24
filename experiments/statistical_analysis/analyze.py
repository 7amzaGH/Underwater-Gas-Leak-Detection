"""Section 4.4: offline summaries of genuine, already exported candidates only."""
from pathlib import Path
import argparse
from itertools import combinations
import csv
import json
import math
import sys
import numpy as np

HERE = Path(__file__).resolve().parent

def configure(root, output):
    global ROOT, OUT, ARCH, R, S, M, T
    ROOT, OUT = root, output
    ARCH = ROOT / "RunPod_Archives_2026-12-10/External_Evaluation_Complete"
    R = ARCH / "results"
    S = ROOT / "Synthetic_Final_Experimentation"
    M = S / "Measured_Reference_Results"
    T = S / "Scientific_Report/Tables"

sys.path.insert(0, str(HERE.parent / "cross_domain_evaluation" / "code"))
from metrics import primary, iou, score_image

FINAL = ("M1", "M2", "M5")
MODELS = FINAL
GROUPS = ("1", "2", "3", "dd", "ff", "katkrkl", "katsr")
NN = (.50, .25, .05)
DRAWS, SEED = 10000, 42
SIZES = {"Cijevi": (1029,155), "CoLMar": (4500,2029)}

def load(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

def save(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def indexed(name, group=False):
    return {(d["dataset"], d["model"], float(d["threshold"])) +
            ((d["recording_id"],) if group else ()): d
            for d in load(M / (name+".csv"))
            if d["provenance"]=="Measured" and float(d.get("iou",0.5))==.5}

def tag(model, ds):
    rep = {"M5":"m5_v0"}
    return f"{rep.get(model,model.lower())}_{ds.lower()}_{'binary' if model in rep else 'rgb'}"

def cutoffs(model):
    return (.05,) if model.startswith("M5") else NN

def check(ok, info):
    if not ok:
        raise ValueError(str(info))

def close(a,b):
    return math.isclose(float(a),float(b),abs_tol=1e-12,rel_tol=1e-12)

def counts(y, score, t):
    yes = score >= t
    return tuple(int(np.sum(x)) for x in (y & yes, ~y & yes, ~y & ~yes, y & ~yes))

def old_counts(row):
    return tuple(int(row[k]) for k in ("tp","fp","tn","fn"))

def load_inputs():
    comp, boxes, failures = (indexed(s) for s in ("comparison","boxes","failures"))
    t16 = {(d["Set"],d["ID"],float(d["Cutoff"])):d for d in load(T/"T16.csv")}
    t17 = {(d["Set"],d["ID"]):d for d in load(T/"T17.csv")}
    verified = {}
    for name in ("verified_summary","verified_m5_summary"):
        verified.update(json.loads((R/(name+".json")).read_text()))
    loc, inputs = [], {}
    for ds,(size,pos) in SIZES.items():
        reference = None
        for model in MODELS:
            stem = tag(model,ds)
            rows = load(R/stem/"image_scores.csv")
            key = [(r["image_id"],r["positive"],r["source_group"]) for r in rows]
            if reference is None:
                reference = key
            check(key==reference and len(rows)==size==len({r[0] for r in key}), stem)
            y = np.array([r["positive"]=="True" for r in rows])
            scores = np.array([float(r["confidence"]) for r in rows])
            check(y.sum()==pos and np.all((scores>=0)&(scores<=1)),stem)
            if ds=="Cijevi":
                inputs[model] = (y,scores,np.array([r["source_group"] for r in rows]),
                                 verified[stem]["classification"]["roc_auc"])
            for t in cutoffs(model):
                k = ds,model,t
                tp,fp,tn,fn = counts(y,scores,t)
                if model in FINAL:
                    check((tp,fp,tn,fn)==old_counts(comp[k])==
                          tuple(int(t16[k][x]) for x in ("TP","FP","TN","FN")),k)
                    b = boxes[k]
                    matched,wrong = int(b["tp"]),int(b["fp"])
                    check((matched,wrong)==(int(failures[k]["box_tp"]),int(failures[k]["box_fp"])),k)
                    if t==.5:
                        check(wrong==int(t17[ds,model]["FP boxes"]),k)
                total = matched + wrong
                precision = matched/total if total else None
                recall = matched/pos
                f1 = 2*matched/(total+pos)
                check(0<=matched<=tp and fn+(tp-matched)+matched==pos and wrong>=fp+(tp-matched),k)
                if model in FINAL:
                    check((close(precision,b["precision"]) if total else not b["precision"])
                          and close(recall,b["recall"]) and close(f1,b["f1"]), k)
                loc.append(dict(dataset=ds,model=model,cutoff=t,positive_frames=pos,
                                missed=fn,mislocalized=tp-matched,correct=matched,
                                fp_boxes=wrong,box_precision=precision,box_recall=recall,box_f1=f1))
            print("Checked",stem,flush=True)
    return loc,inputs

def concordance(pos,neg):
    neg=np.sort(neg)
    return (np.searchsorted(neg,pos,side="left").sum()+
            np.searchsorted(neg,pos,side="right").sum())/2

def interval(a):
    check(a.shape==(DRAWS,) and np.isfinite(a).all(),"bootstrap support")
    return np.quantile(a,[.025,.975],method="linear").tolist()

def bootstrap(inputs):
    # Row zero represents the observed pooled sample. All other rows are paired draws.
    draws = np.random.default_rng(SEED).integers(0,len(GROUPS),size=(DRAWS,len(GROUPS)))
    w = np.vstack([np.ones(7,dtype=int),np.stack([(draws==i).sum(1) for i in range(7)],axis=1)])
    check(np.all(w.sum(1)==7), "draw sizes")
    save(OUT/"group_multiplicities.csv", [dict(iteration=i, **dict(zip(GROUPS,row)))
                                         for i,row in enumerate(w[1:],1)])
    prev = indexed("per_recording",True)
    t18 = {x["Group"]:x for x in load(T/"T18.csv") if x["Set"]=="Cijevi"}
    group_rows, estimates, paired = [],[],[]
    metrics = {}
    for model in MODELS:
        y,sc,g,ref_auc = inputs[model]
        check(set(g)==set(GROUPS),model)
        ix = [g==k for k in GROUPS]
        p = [sc[mask & y] for mask in ix]
        n = [sc[mask & ~y] for mask in ix]
        support = np.array([[len(a),len(b)] for a,b in zip(p,n)])
        check(support.min()>0 and support.sum()==1029,model)
        P,N = (w @ support).T
        concord = np.array([[concordance(a,b) for b in n] for a in p])
        auc = ((w@concord)*w).sum(1)/(P*N)
        check(close(auc[0],ref_auc),(model,"AUC"))
        for i in (1, 42, 10000):
            # Directly replicate frames for a check independent of the 7x7 weighting.
            expanded = np.concatenate([np.flatnonzero(ix[k]) for k in draws[i-1]])
            a,b = sc[expanded][y[expanded]], sc[expanded][~y[expanded]]
            check(close(auc[i],concordance(a,b)/(len(a)*len(b))), (model,i))
        for t in cutoffs(model):
            mat = np.array([counts(y[mask],sc[mask],t) for mask in ix])
            for j,group in enumerate(GROUPS):
                tp,fp,tn,fn = map(int,mat[j])
                rec,fpr = tp/(tp+fn),fp/(fp+tn)
                ga = concord[j,j]/(len(p[j])*len(n[j]))
                if model in FINAL:
                    old = prev["Cijevi",model,t,group]
                    check(old_counts(old)==(tp,fp,tn,fn),(model,group,t))
                    if t==cutoffs(model)[0]:
                        check(f"{rec*100:.2f}"==t18[group][model+" R"] and
                              f"{fpr*100:.2f}"==t18[group][model+" FPR"], (model,group))
                group_rows.append(dict(group=group,model=model,cutoff=t,images=tp+fp+tn+fn,
                                       tp=tp,fp=fp,tn=tn,fn=fn,recall=rec,fpr=fpr,roc_auc=ga))
            TP,FP,TN,FN = (w@mat).T
            check(np.all(TP+FN==P) and np.all(TN+FP==N),model)
            for field,data in (("recall",TP/P),("fpr",FP/N),("roc_auc",auc)):
                metrics[model,t,field] = data
                lo,hi = interval(data[1:])
                estimates.append(dict(model=model,cutoff=t,metric=field,estimate=data[0],
                                      lower95=lo,upper95=hi,valid_draws=DRAWS))
    for left,right in combinations(MODELS,2):
        thresholds = NN if len(cutoffs(left))+len(cutoffs(right))>2 else (.05,)
        for t in thresholds:
            a,b = (t if len(cutoffs(m))>1 else .05 for m in (left,right))
            for field in ("recall","fpr","roc_auc"):
                delta = metrics[left,a,field]-metrics[right,b,field]
                lo,hi = interval(delta[1:])
                paired.append(dict(left=left,right=right,left_cutoff=a,right_cutoff=b,
                                   metric=field,left_minus_right=delta[0],lower95=lo,
                                   upper95=hi,valid_draws=DRAWS))
    return group_rows,estimates,paired

def run():
    loc,inputs=load_inputs()
    groups,estimates,pairs=bootstrap(inputs)
    save(OUT/"localization.csv", loc)
    save(OUT/"cijevi_groups.csv", groups)
    save(OUT/"bootstrap_intervals.csv", estimates)
    save(OUT/"paired_differences.csv", pairs)
    print("Verified paired samples and pooled AUC.",np.__version__,flush=True)

if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    archive = args.archive_root.resolve()
    if output.is_relative_to(archive) or output.is_relative_to(HERE.parent.parent):
        parser.error("Use a new output directory outside the repository and research archive.")
    output.mkdir(parents=True, exist_ok=False)
    configure(archive, output)
    run()

