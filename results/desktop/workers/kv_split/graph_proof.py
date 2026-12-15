"""Exercise constant split counts on synthetic b13171 attention graphs."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

def need(x,reason):
    if not x: raise ValueError(reason)

def check(a):
    shapes = [(64,9,256),(64,9,512),(64,9,768),(128,12,512),(128,16,1024),
              (64,16,1536),(128,32,2048),(64,8,513),(128,8,1041)]
    count = sum(4*d*h for d,h,n in shapes)
    def fingerprint(b):return sha256(b).hexdigest()
    binary=a.binary.resolve()
    initial=fingerprint(binary.read_bytes())
    records=[]
    def run(workers,parts=None,stock=False):
        env={k:v for k,v in os.environ.items() if not k.startswith(('LLMCPU_','GGML_'))}
        env.update(LLMCPU_STOCK=str(int(stock)),LLMCPU_TRACE='1')
        if parts is not None:env['LLMCPU_KV_PARTS']=str(parts)
        if a.avx2:env.update(LLMCPU_VNNI='0',LLMCPU_AVX512='0')
        proc=sp.run([binary,str(workers)],capture_output=True,env=env,timeout=60)
        need(proc.returncode==0,(workers,parts,proc.returncode,proc.stderr[-900:]))
        need(len(proc.stdout)==count*4,(workers,parts,len(proc.stdout),count*4))
        events=[x for x in proc.stderr.decode(errors="replace").splitlines() if x.startswith('llmcpu KV parts ')]
        active=type(parts) is int and parts in (1,2,3,4,5) and not stock
        expected=[f"llmcpu KV parts {parts} workers {workers}"] if active else []
        need(events==expected,(workers,parts,stock,events,expected))
        records.append(dict(workers=workers,requested=parts,stock=stock,events=events,sha256=fingerprint(proc.stdout)))
        return proc.stdout
    baseline={k:run(k) for k in (1,2,3,4,5)}
    for workers,part in [(3,4),(4,3),(3,3),(4,4),(1,4),(2,4),(5,4),(3,5),(2,1),(5,2)]:
        v=run(workers,part)
        diff=sum(v[j:j+4]!=baseline[part][j:j+4] for j in range(0,len(v),4))
        drift=sum(baseline[workers][j:j+4]!=baseline[part][j:j+4] for j in range(0,len(v),4))
        need(not diff,(workers,part,diff))
        fixed_end=shapes[0][0]*shapes[0][1]*16
        need(v[:fixed_end]==baseline[workers][:fixed_end],"Short case changed")
        if workers!=part: need(drift>0,"Missing negative control")
        print(workers,'workers',part,'parts',count,'exact vs target',drift,'changes from original')
        records[-1].update(compared=count,changed_from_original=drift,incorrect=diff)
    for n in ('','0','2x','-1','65','2147483647777777'):
        need(run(3,n)==baseline[3],"Invalid setting ran a new kernel")
    need(run(3,4,True)==baseline[3],"Stock selected fixed split")
    need(initial==fingerprint(binary.read_bytes()),'Binary changed')
    return dict(binary_sha256=initial,shapes=shapes,cpus=sorted(os.sched_getaffinity(0)),avx2=a.avx2,rows=records)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('binary',type=Path)
    p.add_argument('--avx2',action='store_true')
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args()
    need(not a.out.exists(),'choose fresh output')
    result=check(a)
    with a.out.open('x') as f:json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
