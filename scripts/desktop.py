"""Check x86 support and benchmark a local desktop without replacing published results."""
import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from statistics import median
import subprocess
import sys

from decoding import draft_args
from hardware import hardware

ROOT = Path(__file__).resolve().parent.parent
BF = {'avx512f','avx512bw','avx512dq','avx512vl','avx512_bf16'}


def run(*cmd,env=None):
    print('+',' '.join(map(str,cmd)),flush=True)
    subprocess.run(list(map(str,cmd)),check=True,env=env)


def cpu_info():
    if sys.platform!='linux' or platform.machine()!='x86_64':
        raise SystemExit('Use x86-64 Linux. On Windows, run inside an x86-64 WSL2 Linux distribution.')
    info=hardware()
    flags=set(info['simd_flags'])
    available=len(info['affinity'])
    quota=(info['cpu.max'] or '').split()
    if len(quota)==2 and quota[0]!='max':
        available=min(available,max(1,(int(quota[0])+int(quota[1])-1)//int(quota[1])))
    physical=set()
    for i in info['affinity']:
        folder=Path(f'/sys/devices/system/cpu/cpu{i}/topology')
        entry=folder/'thread_siblings_list'
        physical.add(entry.read_text().strip() if entry.exists() else str(i))
    info['worker_limit']=available
    info['physical_cores']=len(physical)
    info['bf16']=BF.issubset(flags)
    info['vnni']='avx512_vnni' in flags
    info['avx2_fma']={'avx2','fma','f16c'}<=flags
    info['avx_vnni']='avx_vnni' in flags or 'avxvnni' in flags
    print(info['cpu'])
    print(f"{len(info['affinity'])} logical CPUs, {len(physical)} reported cores, {available} available workers")
    print('AVX2 + F16C + FMA', 'yes' if info['avx2_fma'] else 'no',
          ' | AVX-VNNI', 'yes' if info['avx_vnni'] else 'no',
          ' | AVX-512 BF16', 'yes' if info['bf16'] else 'no',
          ' | AVX-512 VNNI', 'yes' if info['vnni'] else 'no')
    if not info['bf16']:
        print('Missing for the optional AVX-512 path:', ', '.join(sorted(BF-flags)))
    return info


def run_decode(folder,name,exe,model,threads,args):
    cmd=[f'build/{exe}',f'models/{model}/bf16.gguf','--threads',str(threads),'--profile',*map(str,args)]
    proc=subprocess.run(cmd,capture_output=True,text=True)
    (folder/(name+'.log')).write_text(proc.stderr)
    if proc.returncode:
        raise SystemExit(proc.stderr or f'{exe} failed with status {proc.returncode}')
    (folder/(name+'.jsonl')).write_text(proc.stdout)
    return [json.loads(l) for l in proc.stdout.splitlines()]


def compare(folder,model,threads,methods):
    reference=None
    data={}
    for name,exe,extra in methods:
        rows=run_decode(folder,name,exe,model,threads,
                        ['--input','tests/qwen/prompts.ids','--steps',64,*extra])
        outputs=[r['outputs'] for r in rows]
        if reference is None:
            reference=outputs
        count=sum(r['generated'] for r in rows)
        if len(rows)!=8 or count!=512:
            raise RuntimeError('Incomplete benchmark')
        decode_s=sum(r['decode_s'] for r in rows)
        total_s=decode_s+sum(r['prefill_s'] for r in rows)
        same=sum(a==b for a,b in zip(outputs,reference))
        data[name]={'decode_tps':count/decode_s,'including_prefill_tps':count/total_s,
                    'complete_sequences_matching_direct':same,'threads':threads}
        print(f"{name:12s} {count/decode_s:8.2f} tokens/s, {count/total_s:8.2f} including prefill, "
              f"{same}/8 sequences identical to direct",flush=True)
        if same!=8 and name=='verified':
            raise AssertionError('Verification changed a generated token')
    (folder/'summary.json').write_text(json.dumps(data,indent=2)+'\n')


def main():
    os.chdir(ROOT)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model',nargs='?',choices=['q05','q15','q30','stories'],default=None)
    p.add_argument('--check',action='store_true',help='Only show CPU features and thread allowance')
    p.add_argument('--threads',type=int,help='Choose a team size and skip the tuning sweep')
    p.add_argument('--compare',action='store_true',help='Also build and run the pinned CPU llama.cpp reference')
    p.add_argument('--avx2', action='store_true', help='Use 256-bit instructions even when AVX-512 is available')
    p.add_argument('--offline',action='store_true',help='Use existing models and build dependencies')
    a=p.parse_args()
    info=cpu_info()
    if a.check:
        return
    if a.threads is not None and not 1<=a.threads<=256:
        p.error('Expected 1 to 256 threads')
    limit=min(256,info['worker_limit'])
    model=a.model or ('q05' if info['avx2_fma'] or info['bf16'] else 'stories')
    use_avx2=a.avx2 or not info['bf16']
    suffix='-avx2' if use_avx2 else ''
    engine='qwen'+suffix
    reference='llama-reference'+suffix
    draft=use_avx2 or info['vnni']
    jobs=f'-j{min(4,limit)}'
    if model!='stories' and use_avx2 and not info['avx2_fma']:
        p.error('Use stories for the AVX2 or portable INT8 runner on this CPU')
    if model=='stories' and a.compare:
        p.error('The desktop comparison uses the Qwen models')
    stamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    folder=Path('local-runs')/(model+'-'+stamp)
    folder.mkdir(parents=True)
    print('Local results in',folder,flush=True)
    (folder/'machine.json').write_text(json.dumps(info,indent=2)+'\n')
    if model=='stories':
        run('make',jobs,'all','check')
        if not a.offline:
            run('scripts/fetch.sh','stories15M')
        cmd=['build/llm','models/stories15M.bin','models/tokenizer.bin','bench','Once upon a time',
             '128',str(a.threads or 1),'5']
        out=subprocess.run(cmd,stderr=subprocess.STDOUT,stdout=subprocess.PIPE,text=True,check=True)
        (folder/'stories.txt').write_text(out.stdout)
        print(out.stdout)
        return
    run('make',jobs,engine,'check-avx2' if use_avx2 else 'check-bf')
    models=list(dict.fromkeys(['q05',model] if draft else [model]))
    if not a.offline:
        if sys.version_info<(3,11):
            p.error('Model setup needs Python 3.11 or newer')
        run('scripts/fetch_reference.sh')
        py=ROOT/'.venv/bin/python'
        if not py.exists():
            run(sys.executable,'-m','venv','.venv')
        deps=subprocess.run([py,'-c','import gguf,numpy,tokenizers'],stderr=subprocess.DEVNULL)
        if deps.returncode:
            run(py,'-m','pip','install','.deps/llama.cpp-v1.1.1/gguf-py','tokenizers==0.21.4')
        run(py,'scripts/fetch_qwen.py',*models)
    if a.compare:
        if a.offline:
            if not Path('build',reference).exists():
                p.error(f'--offline --compare requires an existing build/{reference}')
        else:
            run('scripts/build_reference.sh',env=dict(os.environ,REFERENCE_ISA='avx2' if use_avx2 else 'avx512'))
    n=a.threads
    if n is None:
        physical=min(limit,info['physical_cores'])
        candidates=sorted({1,physical,limit} | {i for i in (2,4,6,8,12,16,24,32,48,64) if i<physical})
        rates={}
        with (folder/'workers.csv').open('w') as f:
            writer=csv.writer(f)
            writer.writerow(['threads','median_tps'])
            for m in candidates:
                rows=run_decode(folder,f'threads-{m}',engine,model,m,['--steps',12,'--repeat',3])
                rates[m]=median(r['tps'] for r in rows)
                writer.writerow([m,rates[m]])
                print(f"{m:3d} workers {rates[m]:8.2f} tokens/s",flush=True)
        n=max(rates,key=rates.get)
    print(f'Using {n} threads on the same eight prompts for every method.',flush=True)
    methods=[('direct',engine,[])]
    if draft:
        methods.append(('verified',engine,draft_args(model)))
    if a.compare:
        methods.append(('llama.cpp',reference,[]))
    compare(folder,model,n,methods)


if __name__=='__main__':
    main()
