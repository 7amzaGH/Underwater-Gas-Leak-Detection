import csv,json,statistics as st,hashlib
from pathlib import Path
import argparse
parser=argparse.ArgumentParser(description='Summarize a separate local RB3 run')
parser.add_argument('run_dir',type=Path)
args=parser.parse_args()
run_dir=args.run_dir.resolve()
evidence=Path(__file__).resolve().parents[1]/'end_to_end'
if run_dir.is_relative_to(evidence.parents[2]):
    parser.error('Use a measurement folder outside the prototype repository')
frames=json.loads((evidence/'frames.json').read_text())
results=[]
for ds in ['Laboratory','Cijevi','CoLMar']:
    src=[r for r in frames if r['dataset']==ds and r['phase']!='validation']
    assert len(src)==120
    for mode in ['v0','lcc','v0_lcc','yolo','frcnn','yolo_gpu']:
        folder=run_dir/mode
        path=folder/(ds+'.csv')
        if not path.exists():continue
        meta=json.loads((folder/'run.json').read_text())
        neural=mode.startswith('yolo') or mode=='frcnn'
        if neural:
            checks=json.loads((folder/'numerical.json').read_text())
            assert len(checks)==3 and all(c['pass'] for c in checks)
            if mode!='yolo_gpu':assert meta['providers']==['CPUExecutionProvider']
        def read(p):
            data=list(csv.DictReader(p.open()))
            assert [(r['frame'],r['phase'],int(r['iteration'])) for r in data]==[(r['frame'],r['phase'],int(r['iteration'])) for r in src],p
            x=[int(r['latency_ns'])/1e6 for r in data if r['phase']=='measured']
            assert len(x)==100 and min(x)>0
            return x
        full=read(path)
        sets=[]
        if neural:
            inf=read(folder/(ds+'_inference.csv'))
            assert all(a<b for a,b in zip(inf,full))
            sets.append((mode+'_inference',inf))
        sets.append((mode,full))
        for name,x in sets:
            avg=st.mean(x)
            metrics=[avg,st.stdev(x),st.median(x),st.quantiles(x,n=100,method='inclusive')[94],1000/avg]
            if name==mode:
                orig=json.loads(path.with_suffix('.json').read_text())
                for k,v in zip(['mean_ms','sd_ms','median_ms','p95_ms','fps'],metrics):assert abs(orig[k]-v)<1e-6,(path,k,orig[k],v)
            print(ds,name,*['%.3f'%v for v in metrics])
            results.append([ds,src[0]['resolution'],name,'1280x720' if mode=='frcnn' else '640x640' if neural else '',meta.get('training'),'CPU' if mode!='yolo_gpu' else 'see delegate log',meta.get('threads',''),meta['cv_threads'],100,*metrics])
with (run_dir/'summary.csv').open('x',newline='') as f:
    w=csv.writer(f)
    w.writerow('dataset source_wh mode model_wh training placement ort_intra cv_threads n mean_ms sd_ms median_ms p95_ms fps'.split())
    w.writerows(results)
