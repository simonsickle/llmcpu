"""Model-free verification of the 8,192-column Linux attention extension."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import shlex
import subprocess
from tempfile import TemporaryDirectory

D=Path(__file__).resolve().parent
ROOT=next(x for x in D.parents if (x/'results/desktop/kv-wide/hint/integrated/tree').exists())
OLD=ROOT/'results/desktop/kv-wide/hint/integrated'
BASE='63e6d179091bf5371f8b6660729d8d78164b63c34344bf91946f1aa6338deb96'
TREE='ad7e84930885ed406b0fc5a0d06292c23315ee55330dea2718fd62fa60fee8a2'
SERVER='51bce86a0c66a45c4f6a60be7e1c5a05c6bc9a7ac7cf928a46b14218ddde336b'
CONTROL='0adf22da1a29658394d3190f8536235e82265e8719eeb89c1300e349b7b04f03'
PATCH='c3f3fca9c4df7de21ed6b0c7b9cce368b599a5c8a80a5aa11ec3cf2ad6ed256a'
PINS={
 'wide':('8ea58d812ddca9c3db037a78cbde4fd22b072368334f06b13d613dc1b2d16c0b',
         '92bcb7b65a2bbfd7b1dd1791bf501b3f468f938d84be85caa50574e24518cce0'),
 'restricted':('1f45d20ab60a2d18fc6eec3021c6affc8b5d1d9da5131b6a5fdf8b83825b74fc',
               '0f69ebf79df358130e00cd168e0a0a0ba041e2098d1ca10e9e590c9e5b48a7d1')}
NAMES='README.md archive.py pack.py guard.sh partial.cpp link.py before.sha256 after.sha256 release.patch.gz native.json.gz build.json'.split()
CASES='ordinary ordinary-all old-limit extended hinted invalid-hint layout-1 layout-2 layout-3 long-0 long-01 long-true alone KV512=0 KV512=01 AVX512=0 AVX512=256 VNNI=0 STOCK=1 NO_F32=1'.split()


def need(ok,label):
    if not ok:
        raise ValueError(label)


def digest(data):
    return sha256(data).hexdigest()


def encode(value):
    return (json.dumps(value,sort_keys=True,indent=2)+'\n').encode()


def hashes(data):
    return {k:h for h,k in (row.split('  ',1) for row in data.splitlines())}


def ledger(data):
    return ''.join(f'{data[k]}  {k}\n' for k in sorted(data)).encode()


def files(root):
    paths=[p for k in ('src','scripts','tests') for p in (root/k).rglob('*')
           if p.is_file() and '__pycache__' not in p.parts]
    paths.extend(root/k for k in ('Makefile','README.md','DESKTOP.md','llmcpu.ps1','examples/gpt-oss-fact.jsonl'))
    return {str(p.relative_to(root)):digest(p.read_bytes()) for p in paths}


def patched(before,data):
    with TemporaryDirectory() as tmp:
        root=Path(tmp)
        for k,body in before.items():
            (root/k).parent.mkdir(parents=True,exist_ok=True)
            (root/k).write_bytes(body.encode())
        subprocess.run(['patch','--batch','--forward','-s','-F0','-p1'],cwd=root,input=data,check=True)
        return {k:digest((root/k).read_bytes()) for k in before}


def suite(raw,mode):
    logs=raw['logs']
    g=raw['guard'][mode]
    n=int(mode=='wide')
    pin,full=PINS[mode]
    need(digest(g['receipts.sha256'].encode())==pin,'Guard seal')
    need(hashes(g['receipts.sha256'])=={k:digest(v.encode()) for k,v in g.items() if k!='receipts.sha256'},mode)
    libraries=hashes(logs[mode+'.sha256'])
    linked={Path(k).name:h for k,h in hashes(g['linked.sha256']).items()}
    for k,h in libraries.items():
        if k.endswith('.a'):
            need(linked[Path(k).name]==h,k)
    for k in ('guard.sh','partial.cpp','after.sha256'):
        need(digest((D/k).read_bytes())==linked[k],k)
    body=logs[mode+'-check.log']
    need(digest(body.encode())==full and f'Long KV matched all 270 chunks, {100*n} used AVX-512.' in body,mode)
    summary=[]
    for i,key in enumerate(CASES):
        wide=n*int(i<9 and i!=2)
        hints=n*int(i in (1,4))
        long=wide*int(i>=2)
        rows=g[key+'.log'].splitlines()
        markers=['llmcpu paired KV '+s+'AVX-512' for s,b in zip(('','prefetch ','long '),(wide,hints,long)) if b]
        need([s for s in rows if s.startswith('llmcpu paired KV')]==markers,key)
        count,used=(180,50) if i<2 else (270,100) if i<6 else (15,10)
        need(rows[-1]==f'{"Paired" if i<2 else "Long"} KV matched all {count} chunks, {wide*used} used AVX-512.',key)
        summary.append(f'PASS {key} wide={wide} prefetch={hints} long={long}')
    summary.append('PASS 20 isolated processes, 1650 worker chunks')
    need('\n'.join(summary) in raw['driver'][mode+'.log'],'Guard summary')
    return libraries


def inspect(raw,release):
    logs=raw['logs']
    old=raw['inputs']
    before=hashes((D/'before.sha256').read_text())
    after=hashes((D/'after.sha256').read_text())
    need(len(old)==344 and digest(ledger(old))=='04492674cf0365f4acc8804513722d96c0dc92839de50077f20dc9cc9cbf4bbb','Integrated source')
    need(logs['base']==(OLD/'tree').read_text()==BASE+'\n' and logs['tree']==TREE+'\n','Trees')
    need(hashes((OLD/'binaries.sha256').read_text())['bin/llama-server']==CONTROL,'Control server')
    need(all(old[k]==h for k,h in hashes((OLD/'release.sha256').read_text()).items()),'Release pins')
    original=raw['preimages']
    need({k:digest(v.encode()) for k,v in original.items()}==before and len(before)==3 and
         all(old[k]==h for k,h in before.items()),'Original files')
    author=raw['author'].encode()
    need(digest(author)=='6ec137aeed6c0bba4d97424401e7f7df73b6a325405d7b781c809b9b0f9ddfaa' and digest(release)==PATCH,'Patch')
    need(patched(original,release)==patched(original,author)==after,'Wrong three-file change')
    checks={mode:suite(raw,mode) for mode in PINS}
    link=logs['link.log']
    need(digest(link.encode())=='6a0e793d4708ea9c54835b2115898ba21548aa905ac8f070bed37b84bbb0d86c','Link record')
    need(raw['driver']['link.py'].encode()==(D/'link.py').read_bytes(),'Link driver')
    lines=link.splitlines()
    cmds=[shlex.split(x) for x in lines if x.startswith('/usr/bin/c++')]
    olddir='/dev/shm/llmcpu-release90/linux/'
    newdir='/dev/shm/llmcpu-long91/linux/'
    need(CONTROL+' '+olddir+'bin/llama-server' in lines and CONTROL+' /dev/shm/relink-long91/control' in lines and
         SERVER+' '+newdir+'bin/llama-server' in lines and logs['server.sha256'].split()[0]==SERVER,'Server link')
    changed={k for k in checks['wide'] if k.endswith('.a')}
    need(len(changed)==3 and all(checks['wide'][k]+' '+newdir+k in lines for k in changed),'Tested archives')
    need([newdir+x[len(olddir):] if x.startswith(olddir) and x[len(olddir):] in changed else x
          for x in cmds[0][5:]]==cmds[1][5:],'Non-GGML input changed')
    return dict(base=BASE,tree=TREE,binary=SERVER,control=CONTROL,sources=old|after,before=before,after=after,
                release=PATCH,checks=checks,isolated_chunks_per_build=1650,receipts=digest(encode(raw)))


def sums():
    return ledger({k:digest((D/k).read_bytes()) for k in NAMES})


def verify():
    need(sums()==(D/'SHA256SUMS').read_bytes(),'Archive checksums')
    info=inspect(json.loads(gzip.decompress((D/'native.json.gz').read_bytes())),
                 gzip.decompress((D/'release.patch.gz').read_bytes()))
    need(encode(info)==(D/'build.json').read_bytes(),'Manifest')
    return info


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--source',type=Path)
    args=cli.parse_args()
    info=verify()
    if args.source:
        need(files(args.source)==info['sources'],'Different export')
    print('Verified three-file change, both native suites, 40 isolated controls and server',info['binary'])
