"""Single-tenant CPU comparisons with paired order and exact verifier checks."""
import argparse
import csv
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import shlex
import sys

from decoding import draft_args

OUT = Path('results/bf16')
OUT.mkdir(exist_ok=True, parents=True)
MODELS = ('q05','q15','q30','tiny')


def prompts(model):
    return Path('tests', 'tiny' if model=='tiny' else 'qwen', 'prompts.ids')


def run(model, tag, args, engine='qwen', threads=4, env=None):
    cmd = [f'build/{engine}', f'models/{model}/bf16.gguf', '--threads', str(threads),
           '--profile', *map(str, args)]
    print(' '.join(cmd), flush=True)
    result = subprocess.run(cmd, capture_output=True, text=True, env=env)
    stem = OUT / f'{model}-{tag}'
    Path(str(stem)+'.log').write_text(result.stderr + 'command=' + shlex.join(cmd) + '\n')
    if result.returncode:
        sys.exit(result.stderr or str(result.returncode))
    Path(str(stem)+'.jsonl').write_text(result.stdout)
    records = [json.loads(s) for s in result.stdout.splitlines()]
    if not records:
        raise ValueError('No measurements')
    for row in records:
        expected = row['generated']
        actual = row['passes']+row['accepted']+row['hits']
        if actual!=expected or any(len(ids)!=expected for ids in row['outputs']):
            raise AssertionError('Inconsistent token counts')
    return records


def rates(rows):
    count = sum(r['generated']*r['streams'] for r in rows)
    dt = sum(r['decode_s'] for r in rows)
    pt = sum(r['prefill_s'] for r in rows)
    return count/dt, count/(pt+dt)


def verify(a,b):
    if len(a)!=len(b):
        raise AssertionError('Different input counts')
    for i,(u,v) in enumerate(zip(a,b)):
        if u['outputs']!=v['outputs']:
            raise AssertionError(f'Greedy mismatch on input {i+1}')


def trials(model,kind,inputs,steps,reps,methods):
    times = {k:[] for k in methods}
    serial = None
    llama = None
    checked = []
    for i in range(reps):
        for name in (list(methods)[::-1] if i%2 else list(methods)):
            exe,opts = methods[name]
            rows = run(model,f'{kind}-{name}-{i+1}',['--input',inputs,'--steps',steps,*opts],exe)
            times[name].append(rates(rows))
            print(name,'decode and end-to-end',times[name][-1],flush=True)
            if llama is not None:
                verify(llama, rows)
            if name=='llama':
                llama = rows
            if name=='serial':
                serial = rows
            if exe=='qwen':
                checked.append(rows)
    if serial is not None:
        for rows in checked:
            verify(serial,rows)
    if llama and serial:
        # A fast batched prompt and single-token generation have different
        # reference reductions. The engine matches both in the native order.
        verify(llama,serial)
    with (OUT / f'{model}-{kind}.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['method','trials','decode_tps','including_prefill_tps','paired_gain_vs_llama'])
        for name,r in times.items():
            vs = [x[0]/l[0] for x,l in zip(r,times['llama'])]
            writer.writerow([name,len(r),*(round(median(x),4) for x in zip(*r)),round(median(vs),4)])
    print((OUT / f'{model}-{kind}.csv').read_text(),flush=True)


def sweep(model):
    table = []
    control = None
    for i,env in [('free',dict(os.environ)),('bound',dict(os.environ,OMP_PLACES='cores',OMP_PROC_BIND='close'))]:
        for n in (1,2,3,4,5):
            rows = run(model, f'scale-{i}-{n}', ['--steps',24,'--repeat',3],threads=n,env=env)
            if control is not None:
                verify(control,rows)
            control = rows
            table.append([i,n,median(r['tps'] for r in rows)])
    with (OUT / f'{model}-scale.csv').open('w') as f:
        writer = csv.writer(f)
        writer.writerow(['binding','threads','median_tps'])
        writer.writerows(table)
    print(table,flush=True)


def streams(model,reps,steps):
    table=[]
    ref=run(model,'streams-control',['--steps',steps,'--input',
          'tests/tiny/streams.ids' if model=='tiny' else 'tests/qwen/streams.ids'])
    for n in (2,4,6,12,24,48):
        args = ['--streams',n,'--steps',steps,'--repeat',reps]
        for exe in ('llama-reference','qwen'):
            rows = run(model, f'streams-{n}-{exe}', args, exe)
            if exe=='qwen':
                expected = [item['outputs'][0] for item in ref[:n]]
                for row in rows:
                    if row['outputs']!=expected:
                        raise AssertionError(f'{n} streams drifted from single-stream decoding')
            rate = median(r['tps'] for r in rows)
            table.append([n,exe,rate,rate/n])
            print(n,exe,rate,flush=True)
    with (OUT / f'{model}-streams.csv').open('w') as f:
        writer=csv.writer(f)
        writer.writerow(['streams','engine','aggregate_tps','per_stream_tps'])
        writer.writerows(table)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode', choices=['sweep','chat','long','bos','streams','lookup'])
    p.add_argument('model', choices=MODELS)
    p.add_argument('--reps',type=int)
    p.add_argument('--stream-steps',type=int,default=8)
    a=p.parse_args()
    model=a.model
    spec=draft_args(model)
    if a.mode=='sweep':
        sweep(model)
    elif a.mode=='chat':
        trials(model,'chat',prompts(model),64,a.reps or 3,{
            'llama':('llama-reference',[]),
            'serial':('qwen',[]),
            'verified':('qwen',spec)})
    elif a.mode in ('long','bos'):
        if model=='tiny':
            p.error('The Qwen long-run prompts require the Qwen vocabulary')
        ids='tests/qwen/the.ids' if a.mode=='long' else 'tests/qwen/bos.ids'
        trials(model,a.mode,ids,2048,a.reps or 1,{
            'llama':('llama-reference',[]),
            'serial':('qwen',[]),
            'verified':('qwen',spec),
            'with_lookup':('qwen',spec+['--lookup',5])})
    elif a.mode=='lookup':
        if model=='tiny':
            p.error('The Qwen long-run prompts require the Qwen vocabulary')
        # Native llama.cpp verifies an n-gram batch via GEMM. Its reduction
        # order can change this free-running sequence relative to one-token decode.
        ref = json.loads((OUT/f'{model}-long-llama-1.jsonl').read_text())
        rows = run(model,'lookup-llama',['--input','tests/qwen/the.ids','--steps',2048,
                                          '--lookup',5],'llama-reference')
        print('llama.cpp with the same lookup rule',rates(rows),
              'exact sequence agreement',ref['outputs']==rows[0]['outputs'])
    elif a.mode=='streams':
        streams(model,a.reps or 3,a.stream_steps)
