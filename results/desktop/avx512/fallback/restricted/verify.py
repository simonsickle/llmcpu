"""Verify archived AVX2 controls offline. Optionally inspect four new CMake build directories."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

D=Path(__file__).resolve().parent
H=next(p/'results/desktop/kv-wide/hint' for p in D.parents if (p/'results/desktop/kv-wide/hint/build.json').exists())
BASE='1a9d2f66b7aa6d164b1e86667995902716d1fa0527220c4b041ffeae44504045'
OBJ='llama/ggml/src/CMakeFiles/ggml-cpu.dir/__/__/__/desktop-ops.cpp.o'
WIDE=(78543,134,124)
NARROW=(78185,0,0)
CASES=[
    ('before','ON',WIDE,'cfd4dac09dae533e6746d6743ec59fd5f91152e9967462c390156b5f1e2b0bd9'),
    ('after','ON',NARROW,'b713a52040b7d4e044ea67d6d80b965ad20642e2537634725bf21729bf316bde'),
    ('after','OFF',WIDE,'4101fc093091248ea58529678af42162c34fbd0f6af80a38b8fa3c7dfde6a768'),
    ('after','ON',NARROW,'aa3f3f673d5cd729cd5ef0a39324851404be3632a299b5873003d1fe38ee9495'),
]


def need(ok,label):
    if not ok:
        raise ValueError(label)


def pinned(path,digest):
    raw=path.read_bytes()
    if path.suffix=='.gz':
        raw=gzip.decompress(raw)
    need(sha256(raw).hexdigest()==digest,str(path))
    return raw.decode()


def archive():
    meta=json.loads(pinned(H/'build.json','7501c85ab56a368d3e8f7a97a0332da788d0c5cc211ef03a7eed98d9857230c3'))
    pinned(D/'restricted.patch.gz','b5b8e8b18bbf94531bc4fbff95b9c58b249052bb4e579a58d9a27f7b35d4ed83')
    before=pinned(D/'opsbefore.log','97985a50dc3d6369ae997fe1f5da108c2b97ff5d4c118a3ef3bdac9becc8f9b7')
    after=pinned(D/'opsafter.log','79b973d8a8d51890e5ce7d354b869a8fae0c743a576135b2cd95d83fa923ad4a')
    rows=(before+after).split('Study ')
    need(len(rows)==5 and not rows[0],'Four control records')
    for i,(step,flag,counts,digest) in enumerate(CASES):
        lines=rows[i+1].splitlines()
        ref=meta['tree'] if i==3 else BASE
        report=' '.join(map(str,counts))
        need(lines[:4]==[f'{ref} {step} avx2={flag}',OBJ,digest+'  '+OBJ,report] and lines[-1]==report,ref)
        symbols=re.findall(r'::kv512::(scores|values)\(',rows[i+1])
        need(symbols==(['scores','values'] if counts==WIDE else []),'Paired helper symbols')
    log=pinned(D/'fullbuild.log.gz','384feb4c6a4815626595ddebeb8fbca94381d3c560a43b2851bc37d99d9335b0')
    proof=D/'proof.sha256'
    need(sha256(proof.read_bytes()).hexdigest()+'  /dev/shm/avx2ops87hint/src/build/desktop-avx2/proof.sha256' in log,'Binaries')
    g=D/'guard'
    receipts=pinned(g/'receipts.sha256','227f0208b84ac2fa014659609e1e9098d810f7a080f6985df113ac7c7c798d5b')
    files={k:h for h,k in (s.split('  ',1) for s in receipts.splitlines())}
    need(files=={f.name:sha256(f.read_bytes()).hexdigest() for f in g.iterdir() if f.name!='receipts.sha256'},'Guard files')
    for k in ('guard.sh','partial.cpp'):
        need(sha256((H/k).read_bytes()).hexdigest()+'  ' in (g/'linked.sha256').read_text(),k)
    checks=re.findall(r'^PASS (\S+) wide=0 prefetch=0$',log,re.M)
    layout=[f'KV layout {n} matched all 15 chunks, 0 used AVX-512.' for n in range(4)]
    suite=['Paired KV matched all 180 chunks, 0 used AVX-512.',*layout]
    need(len(set(checks))==len(checks)==18 and not (g/'kernels.txt').read_bytes(),'Restricted guard')
    for i,key in enumerate(checks):
        n=int(key[-1]) if key.startswith('layout-') else 0
        need((g/(key+'.log')).read_text().splitlines()==(suite if i<3 else [layout[n]]),key)
    need(all(t in log for t in [*suite,'Skipped VNNI kernels. AVX2 dispatch checks passed.',
             'PASS 18 isolated processes, 945 worker chunks','passed isolated attention and full AVX2 fallback suite']),'Full suite')
    print('Verified four recorded objects, full AVX2-only build and 945 isolated chunks')


def inspect(build,case,exact):
    path=build/OBJ
    data=subprocess.check_output(['objdump','-d','-w','-Mintel',path],text=True)
    lines=[s.split('\t') for s in data.splitlines() if re.match(r'^\s*[0-9a-f]+:',s)]
    counts=(len(lines),sum(s[1].startswith('62 ') for s in lines),sum('zmm' in s[2] for s in lines))
    dots=sum(bool(re.search(r'\bvpdp',s[2])) for s in lines)
    wide=case[2]==WIDE
    digest=sha256(path.read_bytes()).hexdigest()
    print(build,digest,*counts,'vpdp',dots)
    need(counts[0]>0 and (min(counts[1:])>0 if wide else not any((*counts[1:],dots))),'Unexpected SIMD')
    need(not exact or (counts,digest)==case[2:],'Different recorded build')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('builds',type=Path,nargs='*',help='Four builds in order: before, after, normal, hint')
    parser.add_argument('--exact',action='store_true',help='Require matching original object digests and counts')
    args=parser.parse_args()
    need(len(args.builds)==4 or (not args.builds and not args.exact),'Supply all four directories')
    archive()
    for directory,case in zip(args.builds,CASES):
        inspect(directory,case,args.exact)
