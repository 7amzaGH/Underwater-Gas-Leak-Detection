"""Local CPU reproduction of the archived paired device measurements."""
import csv
import json
import time
import types

import bench as b

def main():
    if b.OUTPUT.is_relative_to(b.EVIDENCE.parents[2]):
        raise ValueError('Set RB3_OUTPUT_ROOT outside the prototype repository')
    root = b.OUTPUT / time.strftime('embedded_%Y%m%d_%H%M%S')
    root.mkdir(parents=True, exist_ok=False)
    strict = b.EVIDENCE / 'strict_original.json'
    save = b.save
    save(root/'environment.json', b.info())
    try:b.verify(b.frames,root)
    except ValueError as e:
        if str(e)!='V0 mask mismatch. See pixels.json':raise
    rows=json.loads((root/'pixels.json').read_text())
    bad={r['id']:r['pixel_mismatches'] for r in rows if r['pixel_mismatches']}
    assert len(rows)==363 and rows==json.loads(strict.read_text()) and len(bad)==12 and sum(bad.values())==41,bad
    for r,c in zip(b.frames,rows):
        ref=b.cv2.imread(str(b.ROOT/'data'/r['dataset']/(r['frame']+'.mask.png')),-1)
        d,_=b.largest_component(ref)
        assert (list(d.box) if d else None)==c['box']
    print('Accepted 41 pixels, 363 matching LCC boxes')
    b.args=types.SimpleNamespace(threads=2,smoke=False)
    def test(mode):
        folder=root/mode
        folder.mkdir()
        meta=dict(mode=mode,opencv=b.cv2.__version__,numpy=b.np.__version__,cv_threads=b.cv2.getNumThreads(),opencl=b.cv2.ocl.useOpenCL(),batch=1,training={'frcnn':'RGB trained, binary input','yolo':'Binary V0','yolo_gpu':'Binary V0'}.get(mode),threads_env={k:v for k,v in os.environ.items() if k.endswith('_NUM_THREADS')})
        run=None
        if mode in ['yolo','frcnn']:
            run=b.engine(mode,meta)
            b.numerical(run,mode!='frcnn',folder)
            if mode!='yolo_gpu':assert meta['providers']==['CPUExecutionProvider']
        save(folder/'run.json',meta)
        for ds in ['Laboratory','Cijevi','CoLMar']:
            print('START',mode,ds,flush=True)
            ns=[]
            def timed(x):
                t=time.perf_counter_ns()
                out=run(x)
                ns.append(time.perf_counter_ns()-t)
                return out
            result=b.benchmark(mode,ds,timed if run else None,folder)
            if run:
                assert len(ns)==120
                p=folder/(ds+'_inference.csv')
                with p.open('x',newline='') as f:
                    w=csv.writer(f)
                    w.writerow(['phase','iteration','frame','latency_ns'])
                    for r,n in zip([r for r in b.frames if r['dataset']==ds and r['phase']!='validation'],ns):
                        w.writerow([r['phase'],r['iteration'],r['frame'],n])
            save(folder/(ds+'.json'),result)
            print('DONE',mode,ds,result['mean_ms'],flush=True)
        save(folder/'end.json',b.info())
    for mode in ['v0','lcc','v0_lcc','yolo','frcnn']:
        test(mode)


if __name__ == "__main__":
    main()
