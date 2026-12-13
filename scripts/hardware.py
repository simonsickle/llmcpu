"""Print the CPU features and resource limits relevant to these measurements."""
from pathlib import Path
import json
import os
import platform
import shutil
import subprocess


def read(path):
    f=Path(path)
    return f.read_text().strip() if f.exists() else None


def hardware():
    info=Path('/proc/cpuinfo').read_text().split('\n\n')[0]
    fields=dict(tuple(v.strip() for v in line.split(':',1)) for line in info.splitlines() if ':' in line)
    features=sorted(f for f in fields['flags'].split()
                    if f.startswith(('avx','amx','sse')) or f in ('fma','f16c'))
    caches=Path('/sys/devices/system/cpu/cpu0/cache')
    return {
        'cpu':fields['model name'],
        'affinity':sorted(os.sched_getaffinity(0)),
        'cpu.max':read('/sys/fs/cgroup/cpu.max'),
        'memory.max':read('/sys/fs/cgroup/memory.max'),
        'simd_flags':features,
        'cpu0_caches':[{k:read(d/k) for k in ('level','type','size','shared_cpu_list')}
                       for d in sorted(caches.glob('index*'))],
        'cxx':subprocess.check_output(['g++','--version'],text=True).splitlines()[0] if shutil.which('g++') else None,
        'python':platform.python_version(),
        'omp':{k:v for k,v in os.environ.items() if k in ('OMP_NUM_THREADS','OMP_PLACES',
              'OMP_PROC_BIND','OMP_WAIT_POLICY','GOMP_CPU_AFFINITY')},
        'kernel':platform.release(),
    }


if __name__ == '__main__':
    print(json.dumps(hardware(), indent=2))
