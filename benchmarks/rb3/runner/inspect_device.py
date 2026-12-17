"""Standard library only. Does not install packages or allocate a device."""
import sys,os,platform,shutil,json,hashlib,importlib.metadata as md,ctypes.util
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def check():
    manifest=ROOT/'SHA256SUMS'
    for line in manifest.read_text().splitlines():
        sha,name=line.split('  ',1)
        if digest(ROOT/name)!=sha:raise ValueError('File mismatch: '+name)
    return len(manifest.read_text().splitlines())
def read(p):
    try:return Path(p).read_text(errors='replace').replace('\x00',' ').strip()
    except OSError:return None
def info():
    packages={}
    for name in ['numpy','opencv-python','opencv-python-headless','onnxruntime','torch','torchvision','ai-edge-litert','tflite-runtime']:
        try:packages[name]=md.version(name)
        except md.PackageNotFoundError:packages[name]=None
    return dict(machine=platform.machine(),kernel=platform.release(),os=read('/etc/os-release'),python=sys.version,
        libc=platform.libc_ver(),board=read('/proc/device-tree/model'),soc=read('/sys/devices/soc0/machine'),
        cpu_count=os.cpu_count(),cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else None,
        memory=(read('/proc/meminfo') or '').splitlines()[:3],free_bytes=shutil.disk_usage(ROOT).free,
        packages=packages,libraries={k:ctypes.util.find_library(k) for k in ['QnnGpu','QnnTFLiteDelegate','OpenCL']},
        temperatures={str(p.parent):read(p) for p in Path('/sys/class/thermal').glob('thermal_zone*/temp')},
        governors={str(p.parent):read(p) for p in Path('/sys/devices/system/cpu/cpufreq').glob('policy*/scaling_governor')})
if __name__=='__main__':
    print(json.dumps(info(),indent=2))
    if '--verify' in sys.argv:print('Verified files:',check())
