import os,sys,json,csv,time,argparse,hashlib,traceback
from pathlib import Path
from inspect_device import info,digest
EVIDENCE = Path(__file__).resolve().parents[1] / 'end_to_end'
ROOT = Path(os.environ.get('RB3_ARCHIVE_ROOT', str(EVIDENCE.parent))).resolve()
OUTPUT = Path(os.environ.get('RB3_OUTPUT_ROOT', str(ROOT / 'results'))).resolve()
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[key]='1'
import numpy as np,cv2
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
sys.path.insert(0, str(EVIDENCE.parents[2] / 'preprocessing/code'))
from pipelines_08 import preprocess,pipeline_settings
from component import largest_component
from binary_input import letterbox
frames=json.loads((EVIDENCE/'frames.json').read_text())
MODEL_RECEIPTS = {'yolov5n_binary_v0': EVIDENCE/'yolov5n/yolov5n_binary_v0.json',
                  'fasterrcnn_rgb': EVIDENCE/'faster_rcnn/fasterrcnn_rgb.json'}
cfg=json.loads(MODEL_RECEIPTS['yolov5n_binary_v0'].read_text())['source']['settings']
models=ROOT/'models'
def save(path,data):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data,indent=2,allow_nan=False,default=str))
    tmp.replace(path)
def mask(rgb):return preprocess(rgb,*pipeline_settings('V0',min(rgb.shape[:2])))[2]
def load(r):
    folder=ROOT/'data'/r['dataset']
    bgr=cv2.imread(str(folder/r['image']),cv2.IMREAD_COLOR|cv2.IMREAD_IGNORE_ORIENTATION)
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    if hashlib.sha256(rgb.tobytes()).hexdigest()!=r['rgb_sha256']:raise ValueError('RGB decode differs: '+r['image'])
    return rgb
def verify(rows,folder):
    checks=[]
    for r in rows:
        rgb=load(r)
        got=mask(rgb)
        path=ROOT/'data'/r['dataset']/(r['frame']+'.mask.png')
        ref=cv2.imread(str(path),-1)
        err=int(np.count_nonzero(got!=ref))
        d,n=largest_component(got)
        checks.append(dict(id=r['frame'],dataset=r['dataset'],phase=r['phase'],pixel_mismatches=err,components=n,box=d.box if d else None))
    save(folder/'pixels.json',checks)
    if any(c['pixel_mismatches'] for c in checks):raise ValueError('V0 mask mismatch. See pixels.json')
def fmt(m):
    return np.ascontiguousarray(m.transpose(2,0,1)[None],dtype=np.float32)/255
def prep(m,yolo):
    h,w=m.shape
    if yolo:
        img,(sx,sy),pad=letterbox(cv2.cvtColor(m,cv2.COLOR_GRAY2RGB))
        return fmt(img),((sy,sx),pad)
    s=min(720/h,1280/w)
    nh,nw=round(h*s),round(w*s)
    top,left=(720-nh)//2,(1280-nw)//2
    if (h,w)!=(720,1280):
        resized=cv2.resize(m,(nw,nh),interpolation=cv2.INTER_NEAREST)
        m=cv2.copyMakeBorder(resized,top,720-nh-top,left,1280-nw-left,cv2.BORDER_CONSTANT,value=0)
    return fmt(cv2.cvtColor(m,cv2.COLOR_GRAY2RGB)),((nh/h,nw/w),(left,top))
def detect(raw,shape,geo,yolo):
    if yolo:
        import post
        det=post.non_max_suppression(post.torch.from_numpy(raw[0]),conf_thres=cfg['conf_floor'],iou_thres=cfg['nms_iou'],multi_label=False,agnostic=False,max_det=cfg['max_det'])[0]
        post.scale_boxes((640,640),det[:,:4],shape,geo)
        a=det.numpy()
        return a[:,:4],a[:,5].astype(np.int64)+1,a[:,4]
    b,l,c=raw
    (sy,sx),(x,y)=geo
    if sx!=1 or sy!=1 or x or y:
        b=b.copy()
        b[:,::2]=np.clip((b[:,::2]-x)/sx,0,shape[1])
        b[:,1::2]=np.clip((b[:,1::2]-y)/sy,0,shape[0])
    return b,l,c
def engine(mode,meta):
    if mode.startswith('yolo'):
        import post
        post.torch.set_num_threads(1)
        meta.update(torch=post.torch.__version__,torchvision=post.torchvision.__version__)
    if mode=='yolo_gpu':
        from gpu import open_gpu
        return open_gpu(models/'yolo.tflite',meta)
    import onnxruntime as ort
    p=models/('fasterrcnn_rgb.onnx' if mode=='frcnn' else 'yolov5n_binary_v0.onnx')
    if digest(p)!=json.loads(MODEL_RECEIPTS[p.stem].read_text())['sha256']:raise ValueError('Model changed')
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=args.threads
    opts.inter_op_num_threads=1
    opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
    s=ort.InferenceSession(str(p),opts,providers=['CPUExecutionProvider'])
    meta.update(ort=ort.__version__,providers=s.get_providers(),threads=args.threads)
    return lambda x:s.run(None,{'images':x})
def numerical(run,yolo,folder):
    checks=[]
    for r in frames:
        if r['phase']!='validation':continue
        key=r['frame']
        m=mask(load(r))
        x,geo=prep(m,yolo)
        out=run(x)
        if not all(np.isfinite(o).all() for o in out):raise ValueError('Nonfinite model output')
        b,l,c=detect(out,m.shape,geo,yolo)
        np.savez_compressed(folder/(key+'.npz'),*out,boxes=b,labels=l,scores=c)
        row=dict(frame=key,count=len(c))
        if yolo:
            a=np.load(ROOT/'ref'/('yolo_'+key+'.npy'))
            if out[0].shape!=a.shape:raise ValueError('YOLO output shape')
            diff=np.abs(out[0]-a)
            row.update(xywh_max_px=float(diff[:,:,:4].max()),confidence_max=float(diff[:,:,4:].max()))
            rb,rl,rc=detect([a],m.shape,geo,True)
            ok=row['xywh_max_px']<=.05 and row['confidence_max']<=.0001
            # NMS ties at the confidence floor may change low-ranked detections.
            row.update(ref_count=len(rc),top_error_px=float(abs(b[0]-rb[0]).max()) if len(b) else None)
            ok=ok and len(c)>0 and row['top_error_px']<=.1 and abs(c[0]-rc[0])<=.0001
        else:
            ref=np.load(ROOT/'ref'/('frcnn_'+key+'.npz'))
            rb,rl,rc=[ref[n] for n in ['boxes','labels','scores']]
            row['ref_count']=len(rc)
            ok=len(c)==len(rc)
            if ok:
                # One-to-one, minimum total maximum-coordinate error over 5 to 8 boxes.
                import itertools
                cost=np.abs(b[:,None,:]-rb[None,:,:]).max(2)
                idx=list(min(itertools.permutations(range(len(c))),key=lambda j:sum(cost[i,k] for i,k in enumerate(j))))
                row.update(box_max_px=float(abs(b-rb[idx]).max()),score_max=float(abs(c-rc[idx]).max()),labels_equal=bool(np.array_equal(l,rl[idx])))
                ok=row['labels_equal'] and row['box_max_px']<=.1 and row['score_max']<=.0001
        row['pass']=bool(ok)
        checks.append(row)
        save(folder/'numerical.json',checks)
    if len(checks)!=3 or not all(c['pass'] for c in checks):raise ValueError('Numerical validation failed')
def benchmark(mode,dataset,run,folder):
    rows=[r for r in frames if r['dataset']==dataset and r['phase'] in ('warmup','measured')]
    if args.smoke:rows=[r for r in rows if r['iteration']==1]
    if len(rows)!=(2 if args.smoke else 120):raise ValueError('Unexpected sample count')
    batch=[(r,load(r)) for r in rows]
    yolo=mode.startswith('yolo')
    def once(rgb):
        if mode=='lcc':
            fresh=mask(rgb)
            t=time.perf_counter_ns()
            result=largest_component(fresh)
        else:
            t=time.perf_counter_ns()
            m=mask(rgb)
            if mode=='v0':result=m
            elif mode=='v0_lcc':
                d,_=largest_component(m)
                result=[dict(box=list(d.box),score=d.normalized_area,category_id=1)] if d else []
            else:
                x,geo=prep(m,yolo)
                result=detect(run(x),m.shape,geo,yolo)
        elapsed=time.perf_counter_ns()-t
        return elapsed,result
    times=[]
    path=folder/(dataset+'.csv')
    with path.open('x',newline='') as f:
        w=csv.writer(f)
        w.writerow(['phase','iteration','frame','latency_ns','detections'])
        for r,rgb in batch:
            elapsed,obj=once(rgb)
            count=(len(obj[1]) if run else int(obj[0] is not None) if mode=='lcc' else len(obj) if mode=='v0_lcc' else '')
            w.writerow([r['phase'],r['iteration'],r['frame'],elapsed,count])
            if r['phase']=='measured':times.append(elapsed)
            if mode=='frcnn':f.flush()
    x=np.array(times)/1e6
    return dict(mode=mode,dataset=dataset,n=len(x),mean_ms=x.mean(),sd_ms=x.std(ddof=1) if len(x)>1 else None,median_ms=np.median(x),p95_ms=np.percentile(x,95),fps=1000/x.mean())
def main():
    folder=OUTPUT/(time.strftime('%Y%m%d_%H%M%S')+'_'+args.mode+'_'+str(os.getpid()))
    folder.mkdir(parents=True)
    print(folder,flush=True)
    meta=dict(info=info(),args=vars(args),opencv=cv2.__version__,numpy=np.__version__,opencv_threads=cv2.getNumThreads(),status='started',training='RGB weights on binary inputs' if args.mode=='frcnn' else 'Binary V0' if args.mode.startswith('yolo') else 'classical')
    try:
        verify([r for r in frames if r['dataset'] in args.datasets or r['phase']=='validation'],folder)
        run=engine(args.mode,meta) if args.mode in ('frcnn','yolo','yolo_gpu') else None
        save(folder/'run.json',meta)
        if run:numerical(run,args.mode!='frcnn',folder)
        if not args.verify_only:
            results=[]
            for ds in args.datasets:
                res=benchmark(args.mode,ds,run,folder)
                print(res,flush=True)
                results.append(res)
                save(folder/'summary.json',results)
        meta['status']='smoke' if args.smoke else 'verified' if args.verify_only else 'complete'
    except Exception:
        meta.update(status='failed',error=traceback.format_exc())
        raise
    finally:
        meta['end_environment']=info()
        save(folder/'run.json',meta)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['v0','lcc','v0_lcc','yolo','frcnn','yolo_gpu'])
    names=['Laboratory','Cijevi','CoLMar']
    p.add_argument('--datasets',nargs='+',choices=names,default=names)
    p.add_argument('--threads',type=int,default=2)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--verify-only',action='store_true')
    args=p.parse_args()
    if args.threads<1:p.error('threads must be positive')
    main()
