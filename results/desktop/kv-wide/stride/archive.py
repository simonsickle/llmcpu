"""Seal the KV stride transcript or check the public copy offline."""
import argparse
import gzip
from hashlib import file_digest,sha256
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

HERE=Path(__file__).resolve().parent
RECEIPTS={
    'drivers.sha256':'0b59ad568624f99088329d1aab86c5ac556f01d99f4dfdadda2c7d27d295922f',
    'inputs.sha256':'f72985f6f1418e1ac89df6b0d994e33e3c349164bce0fe7a39a20f32c5c9d9b8',
    'binary.sha256':'d3b16477f4841993275fd13b0bbd18e17162471c873add900783efc28db02810',
    'guards.sha256':'26eb1cbab179454b16869806b2f97abd2bff3ec2871c72fd1d3163fd04ae6d79',
}
SOURCES=('archive.py','test_archive.py','README.md')
PASS=b'PASS 36 worker chunks, 74880 FP32 per arm, 14 explicit declines\n'
ORDERS=('012','120','201','021','210','102')
ARMS=('Original','Heads','Blocks')
PAIRS=((0,1),(0,2),(1,2))
STATIC='results/desktop/kv-wide/probe/static.sha256'


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(data):
    return sha256(data).hexdigest()


def checked(path,h):
    data=path.read_bytes()
    need(sha(data)==h,'Digest mismatch '+str(path))
    return data


def entries(body):
    return {name:h for h,name in (line.split('  ',1) for line in body.decode().splitlines())}


def verify_files(root,listing):
    for name,h in listing.items():
        with (root/name).open('rb') as stream:
            need(file_digest(stream,'sha256').hexdigest()==h,'Unexpected bytes '+name)


def receipts(root):
    return {name:entries(checked(root/name,h)) for name,h in RECEIPTS.items()}


def source_check(repo,info):
    verify_files(repo,info['inputs.sha256'])
    verify_files(repo,entries((repo/STATIC).read_bytes()))


def build_check(build,info):
    for receipt,h in RECEIPTS.items():
        checked(build/receipt,h)
    for receipt in ('binary.sha256','guards.sha256'):
        verify_files(build,info[receipt])


def timing(data):
    lines=data.splitlines(keepends=True)
    need(len(lines)==81 and lines[0]==PASS,'Wrong guard or record count')
    pos=1
    cases={}
    for padded,visible in ((2304,2049),(3840,3585)):
        rows=[]
        for n in range(-1,12):
            order='012' if n<0 else ORDERS[n%6]
            if n>=6:
                order=order[::-1]
            row={}
            for place,ch in enumerate(order):
                line=lines[pos]
                pos+=1
                pieces=line.split()
                need(len(pieces)==9,'Missing clock')
                wall,cpu=map(int,pieces[-2:])
                need(0<cpu<2**63 and 0<wall<2**63,'Invalid clock')
                expected=f'interval 0 {padded} {visible} {n} {place} {ch} {wall} {cpu}\n'
                need(expected.encode()==line,'Wrong affinity, shape, order or clock')
                row[int(ch)]=(place,wall,cpu)
            if n>=0:
                rows.append(row)
        end=f'PASS {visible} visible rows, 8 layers, 12 rotations, all partials exact\n'
        need(lines[pos]==end.encode(),'Incomplete exactness check')
        pos+=1
        cases[visible]=rows
    return cases


def paired(rows,left,right,metric):
    ratios=[r[left][metric]/r[right][metric] for r in rows]
    m=median(ratios)
    def split(earlier):
        part=[x for x,r in zip(ratios,rows,strict=True)
              if (r[left][0]<r[right][0])==earlier]
        need(len(part)==6,'Unbalanced ordering')
        return median(part)
    return dict(first=ARMS[left],second=ARMS[right],paired=m,wins=sum(x>1 for x in ratios),
                first_ms=median(r[left][metric] for r in rows)/8e6,
                second_ms=median(r[right][metric] for r in rows)/8e6,
                first_earlier=split(True),second_earlier=split(False),
                mad=median(abs(x-m) for x in ratios),ratios=ratios)


def stats(data):
    cases=timing(data)
    return dict(timing_sha256=sha(data),cpu=0,serial_chunks=3,layers=8,
                visible={str(n):{name:[paired(rows,a,b,i) for a,b in PAIRS]
                                 for name,i in [('wall',1),('thread',2)]}
                         for n,rows in cases.items()})


def render(report):
    lines=['# AVX-512 cache row order on synthetic Qwen3 shapes','',
           '[Method](README.md) · [Intervals](raw/time.log) · [Every paired ratio](summary.json)','',
           'Each interval covers eight synthetic layers. One CPU runs the three worker chunks in sequence. '
           'The times are median milliseconds per layer. Each ratio divides the first time by the second '
           'within one rotation. The last two columns split the median by which arm ran earlier. '
           'A win means a shorter interval for the second arm.','']
    for metric,title in [('wall','Elapsed time'),('thread','Thread CPU time')]:
        lines+=['## '+title,'',
                '| Visible | First | Second | First ms | Second ms | Paired | Wins | MAD | First earlier | Second earlier |',
                '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
        for n,series in report['visible'].items():
            for r in series[metric]:
                lines.append(f"| {int(n):,} | {r['first']} | {r['second']} | {r['first_ms']:.4f} | "
                             f"{r['second_ms']:.4f} | {r['paired']:.4f}× | {r['wins']}/12 | "
                             f"{r['mad']:.4f} | {r['first_earlier']:.4f}× | {r['second_earlier']:.4f}× |")
        lines.append('')
    lines+=['The guard compared 74,880 FP32 values per policy across 36 chunks. '
            'The timing run checked all partials after every interval. '
            'These measurements exclude other model operations and give no token rate.']
    return ('\n'.join(lines)+'\n').encode()


def reports(data):
    result=stats(data)
    return {'summary.json':(json.dumps(result,indent=2)+'\n').encode(),
            'summary.md':render(result)}


def scan(files):
    return ''.join(f'{sha(files[name])}  {name}\n' for name in sorted(files)).encode()


def snapshot(history):
    return {name:(HERE/name).read_bytes() for name in history}


def guards(info):
    return {'receipts/'+name:PASS if name=='guards/selected.log' else b'PASS unavailable\n'
            for name in info['guards.sha256']}


def collect(log,build,drivers,repo):
    need(not (HERE/'SHA256SUMS').exists(),'Refusing replacement')
    info=receipts(build)
    build_check(build,info)
    source_check(repo,info)
    files=snapshot(SOURCES)
    for name,h in info['drivers.sha256'].items():
        files['native/'+name]=checked(drivers/name,h)
    for name,h in RECEIPTS.items():
        files['receipts/'+name]=checked(build/name,h)
    compiler=checked(build/'compiler.log',info['binary.sha256']['compiler.log'])
    files['receipts/compiler.log.gz']=gzip.compress(compiler,mtime=0)
    files['receipts/static.sha256']=checked(repo/STATIC,info['inputs.sha256'][STATIC])
    for key,value in guards(info).items():
        body=(build/key.removeprefix('receipts/')).read_bytes()
        need(body==value,'Unexpected guard '+key)
        files[key]=body
    raw=log.read_bytes()
    files['raw/time.log']=raw
    files.update(reports(raw))
    files['SHA256SUMS']=scan(files)
    for k in files:
        if k not in SOURCES:
            need(not (HERE/k).exists() and not (HERE/k).is_symlink(),'Occupied path '+k)
    for k,content in files.items():
        if k not in SOURCES:
            p=HERE/k
            p.parent.mkdir(exist_ok=True,parents=True)
            with p.open('xb') as f:
                f.write(content)


def audit(build=None,repo=None):
    base=HERE/'receipts'
    info=receipts(base)
    if build:
        build_check(build,info)
    if repo:
        source_check(repo,info)
    verify_files(HERE/'native',info['drivers.sha256'])
    verify_files(base,info['guards.sha256'])
    checked(base/'static.sha256',info['inputs.sha256'][STATIC])
    body=gzip.decompress((base/'compiler.log.gz').read_bytes())
    need(sha(body)==info['binary.sha256']['compiler.log'],'Wrong compiler log')
    for name,expected in guards(info).items():
        need((HERE/name).read_bytes()==expected,'Wrong guard '+name)
    raw=(HERE/'raw/time.log').read_bytes()
    outputs=reports(raw)
    need(snapshot(outputs)==outputs,'Regenerated summary differs')
    names=set(SOURCES)|set(outputs)|set(guards(info))|{'raw/time.log','receipts/compiler.log.gz',
                                                       'receipts/static.sha256'}
    names.update('native/'+p for p in info['drivers.sha256'])
    names.update('receipts/'+p for p in RECEIPTS)
    present={str(p.relative_to(HERE)) for p in HERE.rglob('*')
             if p.is_file() and '__pycache__' not in p.parts}
    need(present==names|{'SHA256SUMS'},'Unexpected inventory '+str(present^names^{'SHA256SUMS'}))
    need((HERE/'SHA256SUMS').read_bytes()==scan(snapshot(names)),'Checksum mismatch')
    subprocess.run([sys.executable,'-BS',HERE/'native/report.py',HERE/'raw/time.log'],
                   check=True,stdout=subprocess.DEVNULL)
    print('Verified 36 worker chunks, 14 declines, 9 disabled launches, 78 exact timed and warm intervals')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--add',type=Path,help='Original timing log, one collection only')
    parser.add_argument('--drivers',type=Path)
    parser.add_argument('--build',type=Path)
    parser.add_argument('--repo',type=Path)
    flags=parser.parse_args()
    if flags.add:
        need(flags.drivers and flags.build and flags.repo,'Supply measured --build, --repo and --drivers')
        collect(flags.add,flags.build,flags.drivers,flags.repo)
    audit(flags.build,flags.repo)
