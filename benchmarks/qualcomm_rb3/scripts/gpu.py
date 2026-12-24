"""Optional QNN GPU plugin. Do not infer a delegate option spelling from Hub flags."""
import os,json
from pathlib import Path
import numpy as np
def open_gpu(path,meta):
    config=os.environ.get('QDC_GPU_CONFIG')
    if not config:raise RuntimeError('No QDC_GPU_CONFIG. GPU not run. See README.')
    cfg=json.loads(Path(config).read_text())
    lib=Path(cfg['delegate'])
    opt=cfg['options']
    if not (lib.is_file() and 'QnnTFLiteDelegate' in lib.name and opt.get('backend_type')=='gpu'
            and Path(opt['library_path']).is_file() and 'QnnGpu' in Path(opt['library_path']).name
            and cfg.get('fp32_verified_on_this_build') is True and cfg.get('evidence')
            and any('precision' in k.lower() for k in opt)):
        raise RuntimeError('Require matching QNN GPU backend, explicit FP32 option and SDK evidence')
    try:from ai_edge_litert import interpreter as rt
    except ImportError:from tflite_runtime import interpreter as rt
    delegate=rt.load_delegate(str(lib),{k:str(v) for k,v in opt.items()})
    it=rt.Interpreter(model_path=str(path),experimental_delegates=[delegate],num_threads=1,
        experimental_op_resolver_type=rt.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    it.allocate_tensors()
    inp,=it.get_input_details()
    out,=it.get_output_details()
    shape=tuple(inp['shape'])
    if inp['dtype']!=np.float32 or out['dtype']!=np.float32 or shape not in [(1,3,640,640),(1,640,640,3)] or tuple(out['shape'])!=(1,25200,6):
        raise RuntimeError('Unexpected GPU interface')
    ops=it._get_ops_details()
    nodes=[n for n in ops if n['op_name']=='DELEGATE']
    if len(nodes)!=1 or inp['index'] not in nodes[0]['inputs'] or out['index'] not in nodes[0]['outputs']:
        raise RuntimeError('Cannot verify one delegated input-to-output partition. No GPU timing.')
    internal=set(int(i) for n in ops if n['op_name']!='DELEGATE' for i in n['outputs'])
    if internal.intersection(map(int,nodes[0]['inputs'])):
        raise RuntimeError('Undelegated upstream operations found')
    meta.update(gpu_config=cfg,runtime=rt.__name__,delegate_partitions=len(nodes),placement='QNN GPU requested; confirm precision and placement with vendor logs',model_id='mmr6ypv8x')
    def run(x):
        if shape[-1]==3:x=np.ascontiguousarray(x.transpose(0,2,3,1))
        it.set_tensor(inp['index'],x)
        it.invoke()
        return [it.get_tensor(out['index'])]
    return run
