"""Local V0 percentile sensitivity. Inputs are read-only, outputs stay here."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import csv
import json
import platform
import sys
import os

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PHASE = ROOT / 'Phase3_Preprocessing'
SRC = PHASE / 'src'
EXT = ROOT / 'External_Evaluation'
ARCHIVE = ROOT / 'RunPod_Archives_2026-12-10' / 'External_Evaluation_Complete'
RESULTS = ARCHIVE / 'results'
VOC = Path(os.environ.get('VOC1LEAK_ZIP', Path.home() / 'Desktop/datasets/VOC1LEAK.zip'))
RELEASES = {'CoLMar': 'CoLMar_EXT_v1', 'Cijevi': 'Cijevi_EXT_v2'}
N = {'Laboratory': (1725, 1725), 'CoLMar': (4500, 2029), 'Cijevi': (1029, 155)}
sys.path[:0] = [str(SRC), str(EXT)]
sys.path.append(str(ROOT / '.venvs/scoring/Lib/site-packages'))
import cv2
import numpy as np
from datasets import Release, sha, valid_box
from model_adapters import FROZEN_HASH, decode, file_hash
from predict_m5 import COMPONENT_HASH, SHARED
from metrics import coco, classification, iou
from pipelines_08 import pipeline_settings, preprocess
from quantitative_evaluation import largest_component
from voc_validation import ValidationSet


def read_json(file):
    return json.loads(file.read_text(encoding='utf-8-sig'))


def check(value, note):
    if not value:
        raise ValueError(str(note))


def check_code():
    cv2.setNumThreads(1)
    check(file_hash(SRC/'pipelines_08.py') == FROZEN_HASH, 'V0 source mismatch')
    check(file_hash(SRC/'quantitative_evaluation.py') == COMPONENT_HASH, 'LCC source mismatch')
    check(file_hash(EXT/'metrics.py') == file_hash(ARCHIVE/'implementation/External_Evaluation/metrics.py'), 'scorer mismatch')
    check((cv2.__version__, np.__version__, version('pycocotools')) ==
          ('5.1.0', '2.5.5', '2.0.10'), 'frozen runtime mismatch')


def laboratory():
    dataset = ValidationSet(ROOT/'Underwater-Gas-Plume-Detection/training', VOC)
    with (PHASE/'results/09/classical_predictions.csv').open(encoding='utf-8-sig') as f:
        saved = [r for r in csv.DictReader(f) if r['pipeline'] == 'V0']
    check(dataset.ids == [r['image_id'] for r in saved], 'Experiment 09 order')
    for order, (s, old) in enumerate(zip(dataset.iter_images(), saved, strict=True)):
        h, w = s.rgb.shape[:2]
        box = [int(old['pred_'+k]) for k in ('xmin','ymin','xmax','ymax')]
        pixels = int(old['component_pixels'])
        check(len(s.boxes)==1 and abs(iou(box, s.boxes[0])-float(old['best_box_iou']))<1e-8, s.image_id)
        check(abs(pixels/(w*h)-float(old['normalized_component_area']))<1e-8, s.image_id)
        pred = [dict(box=box, score=pixels/(w*h), component_pixels=pixels, category_id=1)]
        yield dict(order=order, image_id=s.image_id, height=h, width=w, positive=True,
                   ground_truth=s.boxes), s.rgb, pred


def external(name):
    stem = 'm5_v0_'+name.lower()+'_binary'
    with (RESULTS/(stem+'.jsonl')).open(encoding='utf-8') as f:
        log = [json.loads(line) for line in f]
    old = [r for r in log if r['type']=='image']
    with Release(ROOT/'RunPod_External_Package/datasets'/(RELEASES[name]+'.zip')) as release:
        rows, digest = release.index()
        check(digest == log[0]['rgb_manifest_sha256'] and log[-1]['images']==len(rows)
              and log[-1]['type']=='complete' and not log[0]['partial'], name)
        check(log[0]['adapter']['preprocessor_sha256']==FROZEN_HASH and
              log[0]['adapter']['source_file_sha256']==COMPONENT_HASH, name)
        for r, o in zip(rows, old, strict=True):
            check(all(r[k]==o[k] for k in SHARED), r['image_id'])
            data = release.read(r['image_path'])
            check(not r['image_sha256'] or sha(data)==r['image_sha256'], r['image_id'])
            yield r, decode(data,'RGB','lcc-v0'), o['predictions']


def evaluate(name, pct, records):
    check((len(records),sum(r['positive'] for r in records))==N[name], name)
    check(len({r['image_id'] for r in records})==len(records),name)
    scores = coco(records)
    row = dict(dataset=name, percentile=pct, images=len(records),
               ap50=scores['ap50'], ap75=scores['ap75'], ap50_95=scores['ap'],
               roc_auc=None, recall_at_1pct_fpr=None, achieved_fpr=None, threshold=None,
               tp=None, fp=None, tn=None, fn=None, source='reused' if pct==85 else 'local')
    if name in RELEASES:
        cls = classification(records)
        eligible = [pt for pt in cls['sweep'] if pt['threshold'] is not None
                    and 100*pt['fp'] <= cls['negatives']]
        pt = max(eligible, key=lambda x:(x['tp'], -x['fp'], x['threshold']), default=cls['sweep'][0])
        row.update(roc_auc=cls['roc_auc'], recall_at_1pct_fpr=pt['sensitivity'],
                   achieved_fpr=pt['fp']/cls['negatives'],
                   **{k:pt[k] for k in ('threshold','tp','fp','tn','fn')})
        if pct==85:
            ref = read_json(RESULTS/('m5_v0_'+name.lower()+'_binary')/'metrics.json')
            check(all(abs(scores[k]-ref['coco'][k])<1e-12 for k in ('ap50','ap75','ap')), name)
            check(abs(cls['roc_auc']-ref['classification']['roc_auc'])<1e-12, name)
            check((pt['tp'],pt['fp'])=={'CoLMar':(0,1),'Cijevi':(67,8)}[name], name)
    elif pct==85:
        previous = (0.2864374285057691,0.02880064819873184,0.08571464696540157)
        check(all(abs(scores[k]-val)<1e-12 for k,val in zip(('ap50','ap75','ap'),previous)), name)
    return row


def process(name):
    check_code()
    frames = laboratory() if name=='Laboratory' else external(name)
    records = {80:[],85:[],90:[]}
    for idx,(r,rgb,old) in enumerate(frames,1):
        w,h = r['width'], r['height']
        check(rgb.shape==(h,w,3) and rgb.dtype==np.uint8, r['image_id'])
        smooth, base, kernel, iterations = pipeline_settings('V0',min(h,w))
        check(not smooth and base==85 and kernel.shape==(3,3) and iterations==5,'V0')
        for pct, table in records.items():
            if pct==base:
                pred=old
            else:
                _,_,mask = preprocess(rgb,smooth,pct,kernel,iterations)
                hit,_ = largest_component(mask,area_threshold=0.0)
                pred = [dict(box=list(hit.box),score=hit.normalized_area,category_id=1,
                             component_pixels=hit.pixels)] if hit else []
            check(len(pred)<=1 and all(valid_box(x['box'],w,h) and x['category_id']==1 and
                  x['score']==x['component_pixels']/(w*h) for x in pred),r['image_id'])
            table.append(dict(image_id=r['image_id'],width=w,height=h,positive=r['positive'],
                              ground_truth=r['ground_truth'],predictions=pred))
        if idx%500==0:
            print(name,idx,flush=True)
    rows=[]
    for pct, table in records.items():
        row=evaluate(name,pct,table)
        with (HERE/f'{name}_P{pct}.jsonl').open('w',encoding='utf-8') as f:
            for rec in table:
                f.write(json.dumps(rec,separators=(',',':'),allow_nan=False)+'\n')
        rows.append(row)
        print(row,flush=True)
    return rows


if __name__=='__main__':
    check_code()
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for block in pool.map(process,N) for r in block]
    with (HERE/'results.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta=dict(python=platform.python_version(),opencv=cv2.__version__,numpy=np.__version__,
              pycocotools=version('pycocotools'),preprocessor_sha256=FROZEN_HASH,
              lcc_sha256=COMPONENT_HASH,metrics_sha256=file_hash(EXT/'metrics.py'),
              p85_reuse_checks_passed=True,results=rows)
    (HERE/'results.json').write_text(json.dumps(meta,indent=2,allow_nan=False)+'\n',encoding='utf-8')
