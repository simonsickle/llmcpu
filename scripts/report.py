"""Regenerate the README benchmark tracker from checked-in CPU test records."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

OUT=Path('results/bf16')
NAMES={'q05':'Qwen2.5 0.5B','q15':'Qwen2.5 1.5B','q30':'Qwen2.5 3B',
       'q70':'Qwen2.5 7B','tiny':'TinyLlama 1.1B'}
START='<!-- begin measurements -->'
END='<!-- end measurements -->'


def read(stem):
    return [json.loads(s) for s in (OUT/(stem+'.jsonl')).read_text().splitlines()]


def metrics(model,kind):
    path=OUT/f'{model}-{kind}.csv'
    with path.open() as f:
        rows=list(csv.DictReader(f))
    data={}
    expected=None
    for row in rows:
        key=row['method']
        samples=[]
        for rep in range(1,int(row['trials'])+1):
            batch=read(f'{model}-{kind}-{key}-{rep}')
            outputs=[x['outputs'] for x in batch]
            if expected is None:
                expected=outputs
            if outputs!=expected:
                raise ValueError(f'{model} {kind} {key} mismatched reference')
            tokens=sum(x['generated'] for x in batch)
            if kind=='chat' and (tokens!=512 or len(batch)!=8):
                raise ValueError('Incomplete chat trial')
            if kind=='long' and (tokens!=2048 or len(batch)!=1):
                raise ValueError('Incomplete 2048-token trial')
            decode=sum(x['decode_s'] for x in batch)
            elapsed=decode+sum(x['prefill_s'] for x in batch)
            samples.append((tokens/decode,tokens/elapsed))
        rate,all_in=(median(x) for x in zip(*samples))
        vs=median(a[0]/b[0] for a,b in zip(samples,data['llama'][3])) if key!='llama' else 1.
        for measured,col in zip((rate,all_in,vs),('decode_tps','including_prefill_tps','paired_gain_vs_llama')):
            if abs(measured-float(row[col]))>0.000051:
                raise ValueError(f'Stale {col} in {path}')
        data[key]=(rate,all_in,vs,samples)
    return data


def tracker():
    report=[
        'Warm single-stream CPU inference on an [AMD EPYC 9V74 VM](results/bf16/machine.json) with four workers, a four-CPU quota and 16 GiB RAM. '
        'All engines used the same BF16 GGUF, FP16 KV cache, input IDs and greedy selector. The baseline is [llama.cpp v1.1.1](https://github.com/ggml-org/llama.cpp/releases/tag/v1.1.1) in native Release mode with zero GPU layers.',
        '',
        '### Chat decode',
        '',
        'Each trial generates 64 tokens for each of [eight prompts](tests/qwen/prompts.txt). Rates are median generated tokens/s. '
        'Direct uses the assembly target alone. Verified adds Q4 draft proposals and full BF16 verification. Gain is the median of paired verified-to-llama.cpp ratios. '
        'The last column includes prompt processing for both engines. Setup and tokenization are excluded.',
        '',
        '| Model | Trials | llama.cpp | Direct | Verified | Gain | With prompt, llama.cpp → verified |',
        '|---|---:|---:|---:|---:|---:|---:|',
    ]
    for model,label in NAMES.items():
        path=OUT/f'{model}-chat.csv'
        if not path.exists():
            continue
        m=metrics(model,'chat')
        a,b,c=(m[k] for k in ('llama','serial','verified'))
        report.append(f'| [{label}]({path}) | {len(a[3])} | {a[0]:.2f} | {b[0]:.2f} | '
                      f'{c[0]:.2f} | {c[2]:.2f}× | {a[1]:.2f} → {c[1]:.2f} |')
    report.extend(['','All 512 generated IDs matched llama.cpp in every listed trial. Each run uses the same prompts. '
                   'The speed gain includes both the kernel and the verification algorithm. The VM is shared and timing varies. '
                   'See the [pilot runs](results/bf16/pilot/) for earlier measurements on different workloads.'])
    checks=[]
    for model,label in NAMES.items():
        p=OUT/f'{model}-quality.json'
        if not p.exists():
            continue
        d=json.loads(p.read_text())['summary']
        if d['packed']!=d['llama'] or d['llama']!=d['raw']:
            raise ValueError(f'Logits changed in {p}')
        a=d['packed']
        checks.append(f"| [{label}]({p}) | {a['n']} | {a['correct']} | {a['perplexity']:.4f} | {d['packed_vs_llama']['max_logit_error']} |")
    report+=['','### Accuracy checks','',
             'Each test compares every FP32 logit from the uncompressed target, the losslessly packed target and llama.cpp on identical [held-out passages](tests/qwen/validation.txt). '
             'The SHA-256 digests match within each model. These short, teacher-forced checks measure numerical agreement. They cannot establish general task accuracy.','',
             '| Model | Next-token positions | Correct top choices | Perplexity | Max logit error |','|---|---:|---:|---:|---:|',*checks]
    gpu=json.loads((OUT/'qwen-a100.json').read_text())['tokens_per_second']
    rows=[]
    for model,label in NAMES.items():
        path=OUT/f'{model}-long.csv'
        if not path.exists() or model=='tiny':
            continue
        m=metrics(model,'long')
        g=gpu[label.replace(' ','-')+'-Instruct']
        rows.append(f"| [{label}]({path}) | {m['llama'][0]:.2f} | {m['serial'][0]:.2f} | "
                    f"{m['verified'][0]:.2f} | {m['with_lookup'][0]:.2f} | {g['transformers']:.2f} | {g['vllm']:.2f} |")
    if rows:
        report+=['','### Long generation and GPU context','',
                 'One input token, 2,048 generated tokens, BF16 and batch size one. CPU tests start with `The` and use fixed-length greedy decoding. '
                 'Repeating passages make lookup particularly effective. [Qwen’s published figures](https://qwen.readthedocs.io/en/v2.5/benchmark/speed_benchmark.html) '
                 'use one NVIDIA A100 80 GB. The GPU prompt and decoding details can differ. No local GPU was tested.','',
                 '| Model | CPU llama.cpp | CPU direct | CPU verified | CPU verified + lookup | A100 Transformers | A100 vLLM |',
                 '|---|---:|---:|---:|---:|---:|---:|',*rows]
    return '\n'.join(report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true')
    a=p.parse_args()
    path=Path('README.md')
    original=path.read_text()
    prefix,body=original.split(START)
    _,suffix=body.split(END)
    result=prefix+START+'\n'+tracker()+'\n'+END+suffix
    if a.check:
        if result!=original:
            raise SystemExit('Benchmark tracker is out of date')
        print('Validated README, timing medians, paired ratios and output IDs.')
    else:
        path.write_text(result)
