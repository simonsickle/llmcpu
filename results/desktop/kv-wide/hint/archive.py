"""Verify the production prefetch build, native fixtures and dispatch logs offline."""
import argparse
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(x for x in HERE.parents if (x/'results/desktop/batching/rebuild83/provenance.py').is_file())
DESKTOP=ROOT/'results/desktop'
BUNDLE=DESKTOP/'batching/rebuild83'
SPREAD=DESKTOP/'kv-wide/spread'
PROVENANCE='ea360a3a1d9e68e48a9b3f4f43588b9fd97addb6bc27e7180db4a4eb87179e4d'
if sha256((BUNDLE/'provenance.py').read_bytes()).hexdigest()!=PROVENANCE:
    raise ValueError('Changed source verifier')
sys.path.insert(0,str(BUNDLE))
import provenance as p
from provenance import eq,need,sha,read,require_digest

need(Path(p.__file__).resolve()==BUNDLE/'provenance.py','Incorrect verifier')
GUARD='7290a607b300b55836b4305736d18b17b0cfaed3a8cfcdd076af58fde704dea8'
TREE='293befc11f19a086f2a6e54ea605b891b06787465f669f9b0dc9326ffbea9474'
BINARY='8ede59bc35b7cf2e7b9bf225af154582b540094c5ac1288fedb6712afa41a199'
CHECKER='ecc85c75a7ddcd377c2296d77f683ff8b817c1d57894f0b0c66bb0b3105f56ea'
PARTIAL='a19cc13dd5d7278fa5a17f16ca106965f0f699d5dae68f0415b3124dd84f3b91'
RELEASE='9046583d9901a79273636f6675ccb51c8b88b9cc11eff29857e7e4cc0dd154d8'
SOURCES={
    'makehint.sh':'07143876691952d62bcc335c22a8a5eebe7279aed6866538ae0d8b0d46fb4d5a',
    'checkhint.sh':'10b8c94a6df69b949d06c89918d417afd1e4ac015b42dbd7698704de3b377d38',
    'native.patch':'9b686c0c992a4f8f9194be78ba1ad6b64b82b2414a9a1f132e142c483aed3907',
    'tests.patch':'2114c9db69f2378bf0dfe59b417d1ba4c1cc9a6f00b4bcb3f36f3504391007af',
    'guard-to-hinted.patch':'ebc5053816198f28c52a1d8256e5866cf8e383bcee7e2c11013f14b669a24c1d',
    'base-to-hinted.patch':'dbb862fa3725be9f6c17a09b41071791bc626b012891b7680c42c7623923cd27',
}
DRIVERS={'sources.sha256':'e04af1528c3059160c1ed95fa4a88af6aeeeb26fc7a400ddf822366501b580fd',
         'partial.cpp':'e976188df82ded1ff671c3a2bf932e9a9ef18d66a79e843e087839441b4e4aa9',
         'guard.sh':'fe4556fe391cbc94c6c54f85942f508edbf34cb7f930f24290a89ac28078dde0',
         'after.sha256':'d88b21222deea6f2ef6fa4751bf1b63e8f3274cba9184dc823af3f0d6745590f'}
FILES=(*DRIVERS,'archive.py','test_archive.py','README.md','release.patch.gz','source.json.gz',
       'receipts.json.gz','build.json')
TAG='kvhint87'
STAGE='local-runs/index-check/raw17/build/stage'
SLOT='local-runs/slot87/'+TAG+'/'
RUNS=('hinted','paired','plain','restricted')
METADATA='base launcher guard tree binaries.sha256 binary.log checker.sha256 compile.log compiled.log hinted.log paired.log plain.log restricted.log park.log preflight.log python.log source.log strings.log sync.log test.sha256 version.log native-passed'.split()
LOGS=('hintprep.log','hintbuild.log','hinttests.log','isolated.log',*(TAG+'/'+n for n in METADATA))
LOG_PIN='3ba03737de5541e25a22b3f298f17e50517247a16a64e7647b02f170acbb9c8e'
GUARD_PIN='5e6b03674482d29e409c81e9de8a6083a4e2b09d96ab741abcbb4e2ff9f493da'
CASES=('reference','original','requested','alone','layout-0','layout-1','layout-2','layout-3',
       'invalid-0','invalid-01','invalid-true','KV512=0','KV512=01','AVX512=0','AVX512=256',
       'VNNI=0','STOCK=1','NO_F32=1')
ISOLATED=('linked.sha256','kernels.txt',*sorted(x+'.log' for x in CASES))
DIRS=('src','scripts','tests')
TOP=('Makefile','README.md','DESKTOP.md','llmcpu.ps1')


def ledger(rows):
    return ''.join(h+'  '+name+'\n' for name,h in rows)


def directory_proof():
    """Read just the launcher root and the source paths in the build export."""
    def listing(*args):
        data=subprocess.check_output(['git','-C',str(ROOT),'ls-tree','-z',*args])
        result={}
        for row in data.rstrip(b'\0').split(b'\0'):
            attrs,name=row.split(b'\t',1)
            mode,kind,h=attrs.decode().split()
            result[name.decode()]=[mode.lstrip('0'),h]
        return result
    return dict(root=listing(p.TREE),files=listing('-r',p.TREE,'--',*DIRS))


def git_tree(proof,files,changed=False):
    root=proof['root'].copy()
    for directory in DIRS:
        sub={k.split('/',1)[1].encode():(mode.encode(),bytes.fromhex(h))
             for k,(mode,h) in files.items() if k.startswith(directory+'/')}
        entry=['40000',p.tree_id(sub)]
        if not changed:
            eq(root[directory],entry,'Git tree of '+directory)
        root[directory]=entry
    ordered=sorted(root,key=lambda k:k.encode()+(b'/' if root[k][0]=='40000' else b''))
    payload=b''.join(root[k][0].encode()+b' '+k.encode()+b'\0'+bytes.fromhex(root[k][1]) for k in ordered)
    return p.object_id(b'tree',payload).hex()


def blob(text):
    return p.object_id(b'blob',text.encode()).hex()


def reconstruct(source,release):
    """Reconstruct the full staged source tree from the two published ancestors."""
    need(set(source)==set(SOURCES)|{'directory'} and sha(release)==RELEASE,'Source inventory')
    a={k:require_digest(source[k].encode(),v,k) for k,v in SOURCES.items()}
    for k,h in DRIVERS.items():
        require_digest((HERE/k).read_bytes(),h,k)
    _,(base,_,launcher),_=p.source()
    meta=read(require_digest((SPREAD/'build.json').read_bytes(),
              '99786cee3e48d0c9edbd22f490196c3cc20f11c72ac4472e327fd1515001bff2','worker proof'))
    scripts=read(gzip.decompress(require_digest((SPREAD/'scripts.json.gz').read_bytes(),
                                               meta['scripts']['compressed'],'worker inputs')))
    spread=gzip.decompress((SPREAD/'release.patch.gz').read_bytes())
    require_digest(spread,meta['release'],'worker patch')
    old='tests/paired_attention.inc'
    base=base|{old:scripts[old]}
    launcher=launcher|{old:scripts[old]}
    for name,h in meta['before'].items():
        require_digest(launcher[name].encode(),h,name)
    worker=p.apply(launcher,spread)
    for name,h in meta['after'].items():
        require_digest(worker[name].encode(),h,name)
    authored=a['native.patch']+a['tests.patch']
    require_digest(authored,'55fd1622a6f0d9a9ab0fa10b04bf458b84570ef19b3951db09ed92d026cd042f','author')
    final=p.apply(worker,authored)
    eq(final,p.apply(worker,a['guard-to-hinted.patch']),'Different staged prefetch change')
    eq(final,p.apply(launcher,release),'Different launcher change')
    eq(final,p.apply(base,a['base-to-hinted.patch']),'Different combined change')
    names=sorted(p.changes(release))
    need(set(names)==set(p.changes(authored)) and len(names)==4,'Unexpected file set')
    after={k:sha(final[k].encode()) for k in names}
    eq((HERE/'after.sha256').read_text(),ledger(after.items()),'Postimage ledger')

    proof=source['directory']
    eq(sorted(proof),['files','root'],'Directory proof')
    original=proof['files']
    need(all(k.split('/')[0] in DIRS and '..' not in k.split('/') and mode in ('100644','100755')
             for k,(mode,h) in original.items()),'Source modes')
    eq(git_tree(proof,original),p.TREE,'Original launcher tree')
    for name,body in launcher.items():
        if not name.startswith('examples/'):
            eq(original[name][1],blob(body),'Launcher blob '+name)
    new='tests/prefetch_attention.inc'
    need(new not in original,'New test already exists')
    for state,target in ((worker,GUARD),(final,TREE)):
        updated=original.copy()
        for name in names:
            if name in state:
                updated[name]=['100644',blob(state[name])]
        eq(git_tree(proof,updated,True),target,'Reconstructed tree')
    files=updated|{k:proof['root'][k] for k in TOP if k in proof['root']}
    eq(len(files),343,'Source export count')
    extra=('scripts/batch_prompts.py','scripts/oss_answer.py',
           *('src/desktop/'+n for n in ('slot_context.inc','slot_order.inc','slots.hpp',
                                        'prefix_blocks.cmake','prefix_blocks.hpp','prefix_oss.inc')))
    pins={k:sha(final[k].encode()) if k in final else h for k,h in meta['sources'].items()}|after
    pins.update({k:sha(final[k].encode()) for k in extra})
    eq((HERE/'sources.sha256').read_text(),ledger(sorted(pins.items())),'Server source ledger')
    return files,after,{k:sha(worker[k].encode()) for k in names if k in worker},pins


def check_source(path,files):
    for k,(_,h) in files.items():
        f=path/k
        need(f.is_file() and not f.is_symlink() and p.object_id(b'blob',f.read_bytes()).hex()==h,
             'Different build source '+k)
    for line in (HERE/'sources.sha256').read_text().splitlines():
        h,k=line.split('  ',1)
        require_digest((path/k).read_bytes(),h,k)


def guard_log(name):
    wide=name in ('original','requested') or name.startswith(('layout-','invalid-'))
    hints=name in ('requested','layout-0')
    expected=[]
    if wide:
        expected.extend(['llmcpu F32 AVX2-FMA','llmcpu paired KV AVX-512'])
    if hints:
        expected.append('llmcpu paired KV prefetch AVX-512')
    if name=='STOCK=1':
        expected.append('llmcpu F32 stock')
    all_cases=name in CASES[:3]
    if all_cases:
        expected.append(f'Paired KV matched all 180 chunks, {50*wide} used AVX-512.')
    layout=int(name[-1]) if name.startswith('layout-') else 0
    for i in (range(4) if all_cases else [layout]):
        expected.append(f'KV layout {i} matched all 15 chunks, {10*wide} used AVX-512.')
    return '\n'.join(expected)+'\n',f'PASS {name} wide={int(wide)} prefetch={int(hints)}\n'


def assembly(text):
    groups=re.split(r'(?m)^[0-9a-f]+ <void .*?::kv512::(values|scores)<(true|false)>\(.*?>:\n',text)
    need(len(groups)==13 and groups[0]=='','Expected four kernel bodies')
    counts={}
    for i in range(1,len(groups),3):
        label,on,body=groups[i:i+3]
        name=label+'_'+on
        need(name not in counts and re.search(r'vfmadd\d+ps.*zmm',body),'Missing vector FMA')
        offsets=re.findall(r'\bprefetcht0\s+([^( \t\n]*)\(',body)
        eq(offsets,['','0x40','0x80','0xc0'] if on=='true' else [],'Prefetch offsets '+name)
        counts[name]=len(offsets)
    return counts


def check_logs(logs):
    full,guard=logs['build'],logs['guard']
    need(set(logs)=={'build','guard'} and set(full)==set(LOGS) and
         set(guard)==set(ISOLATED)|{'receipts.sha256'},'Log inventory')
    l={k:full[TAG+'/'+k] for k in METADATA}
    for key,value in dict(base=p.BASE,launcher=p.TREE,guard=GUARD,tree=TREE).items():
        eq(l[key],value+'\n','Git receipt '+key)
    eq(l['binaries.sha256'],ledger([('build/kvhint87/llama-server',BINARY)]),'Server receipt')
    eq(l['checker.sha256'],ledger([(STAGE+'/bin/check-kquants',CHECKER)]),'Checker receipt')
    for k in ('preflight','source','compiled'):
        eq(l[k+'.log'],'Verified 343 private export files for kvhint87\n','Export identity')
    need('Ran 383 tests in ' in l['python.log'] and l['python.log'].endswith('OK (skipped=4)\n'),
         'Python suite')
    need(all(t in l['compile.log'] for t in ('CMAKE_BUILD_TYPE=Release','desktop-ops.cpp.o',
         'Linking CXX executable bin/check-kquants','Linking CXX executable bin/llama-server')) and
         'commit 88405c1af' in l['version.log'] and 'GNU 14.2.0' in l['version.log'],'Build receipt')
    need({'LLMCPU_KV512','LLMCPU_KV512_PREFETCH','llmcpu paired KV AVX-512'}<=
         set(l['strings.log'].splitlines()),'Missing server capability')
    for name in RUNS:
        lines=l[name+'.log'].splitlines()
        expected=guard_log('original' if name in RUNS[:2] else 'reference')[0].splitlines()[-5:]
        eq([s for s in lines if s.startswith(('Paired KV ','KV layout ','llmcpu paired KV'))],
           expected,'Native partials '+name)
        need(lines[-1].endswith('AVX2 dispatch checks passed.' if name=='restricted' else
                               'including signed extremes and output guards.'),'Suite incomplete')
    eq(l['test.sha256'],ledger((SLOT+n+'.log',sha(l[n+'.log'].encode())) for n in RUNS),'Full log pins')
    eq(sha(ledger((k,sha(full[k].encode())) for k in LOGS).encode()),LOG_PIN,'Original build records')

    terminal=''
    for case in CASES:
        transcript,line=guard_log(case)
        eq(guard[case+'.log'],transcript,'Isolated selector '+case)
        terminal+=line
    eq(full['isolated.log'],terminal+'PASS 18 isolated processes, 945 worker chunks\n','Guard summary')
    instructions=assembly(guard['kernels.txt'])
    index=ledger((k,sha(guard[k].encode())) for k in ISOLATED)
    eq(guard['receipts.sha256'],index,'Guard receipts')
    eq(sha(index.encode()),GUARD_PIN,'Original guard ledger')
    linked={f:h for h,f in (row.split('  ',1) for row in guard['linked.sha256'].splitlines())}
    eq(linked['/dev/shm/hintguard87/partial'],PARTIAL,'Guard executable')
    for k in ('guard.sh','partial.cpp'):
        eq(linked['/workspace/llmcpu/local-runs/kvhint87/'+k],DRIVERS[k],'Guard source')
    return instructions,linked


def inspect(blobs,export=None,binaries=False,extract=None):
    source,logs=(read(gzip.decompress(blobs[n+'.json.gz'])) for n in ('source','receipts'))
    release=gzip.decompress(blobs['release.patch.gz'])
    files,after,before,pins=reconstruct(source,release)
    instructions,linked=check_logs(logs)
    if export:
        check_source(export,files)
    if binaries:
        paths=linked|{'build/kvhint87/llama-server':BINARY,STAGE+'/bin/check-kquants':CHECKER}
        for k,h in paths.items():
            require_digest((ROOT/k).read_bytes(),h,k)
    if extract:
        extract.mkdir(parents=True)
        for k in SOURCES:
            p.put(extract/k,source[k].encode())
        p.put(extract/'launcher-to-hinted.patch',release)
        for group,rows in logs.items():
            for k,body in rows.items():
                p.put(extract/group/k,body.encode())
    return dict(tag=TAG,base=p.BASE,launcher=p.TREE,guard=GUARD,tree=TREE,release=RELEASE,
                patch_gzip_sha256=sha(blobs['release.patch.gz']),binary=BINARY,checker=CHECKER,partial=PARTIAL,
                upstream='88405c1afe4557e6e90e078650d94d61a3a568aa',before=before,after=after,sources=pins,
                compiled_sources=len(files),drivers=DRIVERS,source_artifacts=SOURCES,
                source_gzip_sha256=sha(blobs['source.json.gz']),receipts_gzip_sha256=sha(blobs['receipts.json.gz']),
                linked={Path(k).name:v for k,v in linked.items()},build_log_pin=LOG_PIN,guard_log_pin=GUARD_PIN,
                prefetch_instructions=instructions,suites={k:50 if k in RUNS[:2] else 0 for k in RUNS},
                isolated_processes=len(CASES),isolated_chunks=945)


def manifest(info):
    return (json.dumps(info,indent=2,sort_keys=True)+'\n').encode()


def sums():
    return ledger((k,sha((HERE/k).read_bytes())) for k in sorted(FILES)).encode()


def collect(binaries):
    slot=ROOT/'local-runs/slot87'
    guard=Path('/dev/shm/hintguard87')
    src=ROOT/'local-runs/index-check'/TAG
    text=lambda path:path.read_bytes().decode()
    scripts={k:text(slot/k if k.endswith('.sh') else slot/TAG/k) for k in SOURCES}
    scripts['directory']=directory_proof()
    logs={'build':{k:text(slot/k) for k in LOGS},
          'guard':{k:text(guard/k) for k in (*ISOLATED,'receipts.sha256')}}
    blobs={'release.patch.gz':p.zipped((slot/TAG/'launcher-to-hinted.patch').read_bytes()),
           'source.json.gz':p.zipped(p.encode(scripts)),'receipts.json.gz':p.zipped(p.encode(logs))}
    result=inspect(blobs,src,binaries)
    for k,raw in blobs.items():
        p.put(HERE/k,raw)
    p.put(HERE/'build.json',manifest(result))
    p.put(HERE/'SHA256SUMS',sums())


def inputs():
    return {k:(HERE/k).read_bytes() for k in FILES if k.endswith('.gz')}


def native_entries(folder):
    # The server trials and combined build each have their own checksum ledger.
    separate={'serve','integrated','__pycache__'}
    return {f.name for f in folder.iterdir()
            if f.name not in separate or not f.is_dir() or f.is_symlink()}


def verify(source=None,binaries=False,extract=None):
    present=native_entries(HERE)
    need(present==set(FILES)|{'SHA256SUMS'},'Unexpected native archive inventory')
    need((HERE/'SHA256SUMS').read_bytes()==sums(),'Native checksums')
    info=inspect(inputs(),source,binaries,extract)
    need((HERE/'build.json').read_bytes()==manifest(info),'Changed native manifest')
    return info


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--collect',action='store_true',help='Capture original local build outputs once')
    cli.add_argument('--binaries',action='store_true',help='Compare private binaries and linked archives too')
    cli.add_argument('--source',type=Path,help='Check every original build source in an export')
    cli.add_argument('--extract',type=Path,help='Write original patches, scripts and logs to a new directory')
    args=cli.parse_args()
    if args.collect:
        collect(args.binaries)
    info=verify(args.source,args.binaries,args.extract)
    print('PASS',info['tree'],'343 sources, 4 native suites and 18 isolated controls')
