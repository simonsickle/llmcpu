"""Verify and time Qwen3 AVX-512 attention key packing and prefetch at two long prefixes."""
import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
from statistics import median
import sys

import generate as gen

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(gen.BASE))
import run as r
from run import need,eq

ALIAS='qwen3-0.6b'
ARMS=('original','packed','packed_hints','hints')
PAIRS=((0,1),(0,3),(0,2),(1,2),(3,2),(1,3))
LENGTHS=(2048,3584)
MARK='llmcpu paired KV lookahead AVX-512'
PRIMARY='0a7c143a997344ff32afe79f6686564a22663a774e3ab1f751f673058d352faf'
DRIVERS=('inputs.sha256','native.sha256','build.sh','bridge.cpp','generate.py','measure.py')
BINARIES=('look.cpp','layer.inc','reducer.inc',*gen.KERNELS,'bridge.o','look','disassembly.txt')
OPTIONS=('absent','positive','LOOK_TEST=0','LOOK_TEST=01','KV512=0','GROUPED_KV=1',
         'AVX512=0','AVX512=256','VNNI=0','STOCK=1','NO_F32=1')
RECEIPTS=('drivers','binary','guards')


def config(check):
    need(type(check) is bool,'Invalid phase')
    cfg=r.settings(ALIAS,0,check)
    del cfg['first']
    env=dict(LLMCPU_STOCK='0',LLMCPU_AVX512='512',LLMCPU_KV512='1',LLMCPU_LOOK_TEST='1')
    if check:
        env.update(LLMCPU_TRACE='1')
    cfg.update(lengths=list(LENGTHS),arms=list(ARMS),primary_sha256=PRIMARY,env=env,
               wall='CLOCK_MONOTONIC_RAW',cpu='CLOCK_PROCESS_CPUTIME_ID',
               order=[] if check else gen.ORDERS)
    return cfg


def primary():
    path=gen.WIDE/'raw/kvbench65-check-qwen3-0.6b.json.gz'
    raw=gzip.decompress(path.read_bytes())
    eq(r.sha(raw),PRIMARY,'Different 0.6B score record')
    doc=r.read(raw)
    ids,records=r.verify(doc)
    return ids,{n:records[n] for n in LENGTHS}


def ledger(names,data):
    return ''.join(f'{data[name]}  {name}\n' for name in names).encode()


def seal_for(info):
    names={'drivers':DRIVERS,'binary':BINARIES,'guards':sorted('guards/'+x+'.log' for x in OPTIONS)}
    digests={k+'.sha256':r.sha(ledger(names[k],info[k])) for k in RECEIPTS}
    return r.sha(ledger(digests,digests))


def verify_build(info,seal):
    need(r.valid_hash(seal),'Supply the recorded build seal')
    drivers={f:r.digest(HERE/f) for f in DRIVERS}
    data=info['binary']
    need(set(data)==set(BINARIES) and all(r.valid_hash(h) for h in data.values()),'Artifacts')
    for k,h in gen.generated().items():
        eq(data[k],h,'Different generated file '+k)
    logs={}
    for name in OPTIONS:
        key='guards/'+name+'.log'
        body=info['logs'][key]
        expected=['PASS lookahead disabled'] if name!='positive' else [
              *gen.report.HEAD,'PASS lookahead adapter']
        eq([s for s in body.splitlines() if s.startswith(('PASS ','FAIL ','Failed '))],
           expected,'Divergent guard '+name)
        logs[key]=body
    for path,h in gen.pins.items():
        if path.startswith('results/'):
            eq(r.digest(gen.ROOT/path),h,'Different public input '+path)
    eq(info,dict(drivers=drivers,binary=data,seal=seal,logs=logs,inputs=gen.pins,native=gen.native,
                 static=r.hashes(gen.BASE/'static.sha256'),
                 guards={n:r.sha(t.encode()) for n,t in logs.items()}),'Build inputs')
    eq(seal_for(info),seal,'Different linked build')


def build(work,seal):
    eq(r.digest(work/'seal.sha256'),seal,'Build seal')
    eq(r.hashes(work/'seal.sha256'),
       {k+'.sha256':r.digest(work/(k+'.sha256')) for k in RECEIPTS},'Build receipt')
    info={name:r.hashes(work/(name+'.sha256')) for name in RECEIPTS}
    eq(info['binary'],{name:r.digest(work/name) for name in BINARIES},'Different binary')
    logs={'guards/'+k+'.log':(work/'guards'/(k+'.log')).read_bytes().decode() for k in OPTIONS}
    info.update(logs=logs,seal=seal,inputs=gen.pins,native=gen.native,static=r.hashes(gen.BASE/'static.sha256'))
    verify_build(info,seal)
    return info


def order(check):
    for a in range(4):
        yield -1,a,a
    if not check:
        for j,t in enumerate(gen.ORDERS):
            for i,a in enumerate(t):
                yield j,i,a
    for i in range(4):
        yield -2,i,3-i


def hits(mode,n,step):
    counts=[0]*12
    counts[mode]=28*3
    counts[4+mode]=28*8*(n+step+1)
    counts[8+mode]=28*3*16*130
    return counts


def records(doc):
    cfg=doc['settings']
    check=cfg['check']
    ids,ref=primary()
    eq(doc['header'],dict(phase='check' if check else 'time',heads=16,layers=28,kv_heads=8,
                          tokens=ids),'Input tokenization or geometry')
    events=doc['events']
    if check:
        need(type(events) is list and all(type(t) is str and t.startswith('llmcpu ') for t in events)
             and events.count(MARK)==1 and r.MODELS[ALIAS][-1] in events and r.GROUP not in events,
             'Expected mapped Q8_0 and lookahead activation only')
    else:
        eq(events,[],'Timed trace enabled')
    schedule=list(order(check))
    rows=doc['rows']
    need(type(rows) is list and len(rows)==(1+len(schedule))*len(LENGTHS),'Incomplete replay')
    it=iter(rows)
    base=0
    for n in LENGTHS:
        top,scores=ref[n]
        for group,place,mode in schedule:
            row=next(it)
            need(set(row)==set('prefix pair place mode top hits wall_ns cpu_ns usage'.split()),'Row fields')
            eq([row[k] for k in ('prefix','pair','place','mode','top')],
               [n,group,place,mode,top],'Wrong order, winner or prefix')
            expected=[hits(mode,n,i) for i in range(r.STEPS)] if group<0 else []
            eq(row['hits'],expected,'Wrong worker, position or partial coverage')
            for k in ('wall_ns','cpu_ns'):
                t=row[k]
                need(type(t) is list and len(t)==(0 if group<0 else r.STEPS) and
                     all(type(v) is int and v>0 for v in t),'Missing or invalid clocks')
            u=row['usage']
            need(type(u) is list and len(u)==4 and all(type(x) is int and x>=0 for x in u) and
                 (group>=0 or not any(u)),'Resource counters')
        eq(next(it),dict(prefix=n,base=base,scores=scores),'Changed FP32 logits or prefill')
        base=n
    return ref


def stats(doc):
    if doc['settings']['check']:
        return dict(values_per_arm=2*(r.STEPS+1)*r.WIDTH,upstream_fp32=2*r.STEPS*r.WIDTH)
    result={}
    for n in LENGTHS:
        rows=[x for x in doc['rows'] if x['prefix']==n and x.get('pair',-1)>=0]
        metrics={}
        for clock in ('wall_ns','cpu_ns'):
            t=[[sum(x[clock]) for x in rows if x['mode']==j] for j in range(4)]
            data={'median_ms':{name:median(v)/r.STEPS/1e6 for name,v in zip(ARMS,t,strict=True)}}
            for i,j in PAIRS:
                ratios=[a/b for a,b in zip(t[i],t[j],strict=True)]
                earlier=[s.index(i)<s.index(j) for s in gen.ORDERS]
                need(len(ratios)==24 and sum(earlier)==12,'Unbalanced comparisons')
                m=median(ratios)
                data[ARMS[i]+'_over_'+ARMS[j]]=dict(paired=m,mad=median(abs(v-m) for v in ratios),
                    wins=sum(v>1 for v in ratios),ratios=ratios,combined=sum(t[i])/sum(t[j]),
                    first=median(v for v,e in zip(ratios,earlier,strict=True) if e),
                    second=median(v for v,e in zip(ratios,earlier,strict=True) if not e))
            metrics[clock]=data
        result[str(n)]=metrics
    return result


def prerequisite(raw,info,seal):
    need(raw,'Timing requires --proof')
    prior=r.read(raw)
    eq(prior['settings'],config(True),'Wrong proof settings')
    eq(prior['build'],info,'Different measured build')
    verify(prior,None,seal)


def verify(doc,proof,seal):
    need(set(doc)==set('settings build header rows events proof_sha256 summary'.split()),'Report fields')
    check=doc['settings']['check']
    eq(doc['settings'],config(check),'Settings')
    verify_build(doc['build'],seal)
    if check:
        need(proof is None and doc['proof_sha256'] is None,'Unexpected proof')
    else:
        prerequisite(proof,doc['build'],seal)
        eq(doc['proof_sha256'],r.sha(proof),'Proof link')
    records(doc)
    eq(doc['summary'],stats(doc),'Summary drift')


def check_proof(path,expected):
    # The recorded digest covers the exact bytes, including final whitespace.
    need(path.read_bytes()==expected,'Proof changed')


def capture(args,proof):
    check=args.action=='check'
    need(check==(proof is None),'Only timing needs the score proof')
    need(not args.out.exists() and not args.out.is_symlink() and args.out.parent.is_dir(),'Fresh output path')
    need(sorted(os.sched_getaffinity(0))==[0,2,4],'Expected taskset -c 0,2,4')
    cfg=config(check)
    work=args.work.resolve(strict=True)
    info=build(work,args.seal)
    primary()
    if not check:
        prerequisite(proof,info,args.seal)
    filename,size,digest,*_=r.MODELS[ALIAS]
    model=(gen.ROOT/'models'/ALIAS/filename).resolve(strict=True)
    exe=work/'look'
    paths=[model,exe]+([args.proof] if args.proof else [])
    before=[r.identity(p) for p in paths]
    with model.open('rb') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(handle.fileno()),model.stat()) and
             model.stat().st_size==size and r.digest(model)==digest,'Wrong mapped weights')
        fd=os.memfd_create('lookahead86') if check else None
        try:
            body,events=r.invoke([exe,model,ALIAS,args.action,str(fd if check else -1),'0'],
                                 cfg['env'],r.text(),fd)
            lines=[r.read(line) for line in body.splitlines()]
            doc=dict(settings=cfg,build=info,header=lines[0],rows=lines[1:],events=events,
                     proof_sha256=None if check else r.sha(proof))
            ref=records(doc)
            if check:
                block=(r.STEPS+1)*r.ROW
                eq(os.fstat(fd).st_size,block*len(LENGTHS),'Unexpected raw score size')
                for j,n in enumerate(LENGTHS):
                    raw=os.pread(fd,block,j*block)
                    eq([r.sha(raw[i*r.ROW:(i+1)*r.ROW]) for i in range(r.STEPS+1)],
                       ref[n][1],'Raw FP32 mismatch')
        finally:
            if fd is not None:
                os.close(fd)
    eq(before,[r.identity(p) for p in paths],'Inputs changed')
    eq(build(work,args.seal),info,'Build changed')
    if args.proof:
        check_proof(args.proof,proof)
    doc['summary']=stats(doc)
    verify(doc,proof,args.seal)
    with args.out.open('x') as f:
        json.dump(doc,f,allow_nan=False,separators=(',',':'))
        f.write('\n')
    return doc


def show(doc,raw):
    result=doc['summary']
    if doc['settings']['check']:
        print(result['values_per_arm'],'FP32 per arm,',result['upstream_fp32'],'linked to b13171')
    else:
        for n,table in result.items():
            for clock,data in table.items():
                print(n,clock,'ms per token',json.dumps(data['median_ms'],sort_keys=True))
                for pair,s in data.items():
                    if pair!='median_ms':
                        print(pair,f"{s['paired']:.4f}x {s['wins']}/24 wins "
                              f"first {s['first']:.4f}x second {s['second']:.4f}x MAD {s['mad']:.4f}")
    print('PASS',r.sha(raw))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('preflight','check','time','audit'))
    cli.add_argument('--work',type=Path)
    cli.add_argument('--out',type=Path)
    cli.add_argument('--seal',required=True,help='Exact SHA-256 of seal.sha256 after linking')
    cli.add_argument('--proof',type=Path)
    args=cli.parse_args()
    if args.action=='preflight':
        need(args.work and not (args.out or args.proof),'Use only --work and --seal')
        build(args.work,args.seal)
        primary()
        print('Verified Qwen3 0.6B primary, four-arm driver and binary',args.seal)
    else:
        need(args.out and (args.work or args.action=='audit'),'Supply --out and --work')
        proof=args.proof.read_bytes() if args.proof else None
        if args.action!='audit':
            capture(args,proof)
        raw=args.out.read_bytes()
        doc=r.read(raw)
        verify(doc,proof,args.seal)
        show(doc,raw)
