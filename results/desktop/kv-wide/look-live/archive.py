"""Append complete AVX-512 key packing and prefetch observations and verify the original transcripts."""
import argparse
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path

import measure as m
from measure import r,need,eq

HERE=Path(__file__).resolve().parent
NAMES=('kvlook86-live-check','kvlook86-live-time')
SCRIPTS=(*m.DRIVERS,'archive.py','test_measure.py','README.md')


def console(doc,raw):
    stream=StringIO()
    with redirect_stdout(stream):
        m.show(doc,raw)
    return stream.getvalue().encode()


def render(index):
    lines=['# Qwen3 0.6B with AVX-512 key packing and prefetch','',
           '[Method](README.md) · [Record digests and ratios](manifest.json) · '
           '[Score comparison](raw/kvlook86-live-check.json.gz) · [Console](raw/kvlook86-live-check.log)','',
           'A uses the original two-head helper. B packs two keys in the score reduction. '
           'C combines packing with key and value prefetch eight positions ahead. '
           'D uses prefetch alone. All four use the same grouped loop and b13171 partial reducer.','',
           '| Prefix | Output positions | FP32 values per arm | Linked to b13171 | Worker chunks per continuation |',
           '| ---: | ---: | ---: | ---: | ---: |']
    for n in m.LENGTHS:
        lines.append(f'| {n:,} | {r.STEPS+1} | {(r.STEPS+1)*r.WIDTH:,} | {r.STEPS*r.WIDTH:,} | 84 |')
    lines+=['','Each prefix includes the last prompt score and 16 continuation scores. '
            'The [earlier check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies the independent '
            'continuation comparison at the same position and worker count.']
    if NAMES[1] in index['captures']:
        lines+=['','[Timing record](raw/kvlook86-live-time.json.gz) · [Console](raw/kvlook86-live-time.log)','',
                'Each arm ran 24 times at each prefix. The time columns show median milliseconds per token. '
                'Paired is the median of the first arm’s duration divided by the second arm’s duration '
                'in each rotation. A ratio above one means the second arm finished sooner. '
                'Combined divides total durations. MAD is the median absolute deviation of the ratios. '
                'The last two columns split the median by which arm ran earlier.']
        table=index['captures'][NAMES[1]]['summary']
        for clock,title in [('wall_ns','Elapsed time'),('cpu_ns','Process CPU time')]:
            lines+=['','## '+title,'',
                    '| Prefix | First | Second | First ms | Second ms | Paired | Combined | Wins | MAD | First earlier | Second earlier |',
                    '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
            for n,metrics in table.items():
                series=metrics[clock]
                for i,j in ((0,2),(0,3),(0,1),(1,2),(3,2),(1,3)):
                    x,y=m.ARMS[i],m.ARMS[j]
                    s=series[x+'_over_'+y]
                    a,b=(series['median_ms'][k] for k in (x,y))
                    lines.append(f"| {int(n):,} | {'ABCD'[i]} | {'ABCD'[j]} | {a:.3f} | {b:.3f} | "
                                 f"{s['paired']:.4f}× | {s['combined']:.4f}× | {s['wins']}/24 | "
                                 f"{s['mad']:.4f} | {s['first']:.4f}× | {s['second']:.4f}× |")
        lines+=['','These intervals cover synchronized single-token graphs in a shared model context. '
                'They exclude prompt processing and server overhead.']
    return ('\n'.join(lines)+'\n').encode()


def cross_check(doc):
    """Compare all paired statistics with the separate synthetic parser."""
    for n in m.LENGTHS:
        runs=[{} for _ in range(24)]
        for row in doc['rows']:
            if row['prefix']==n and row.get('pair',-1)>=0:
                runs[row['pair']][row['mode']]=(row['place'],sum(row['wall_ns']),sum(row['cpu_ns']))
        for col,clock in enumerate(('wall_ns','cpu_ns'),1):
            for i,j in m.PAIRS:
                result=m.gen.report.comparison(runs,col,i,j)
                result['combined']=result.pop('total')
                result['paired']=result.pop('median')
                k=m.ARMS[i]+'_over_'+m.ARMS[j]
                eq(result,doc['summary'][str(n)][clock][k],'Independent timing summary')


def inspect(captures,seal,build):
    need(set(captures) in ({NAMES[0]},set(NAMES)),'Need the original score capture')
    index=dict(seal=seal,primary_sha256=m.PRIMARY,captures={})
    for i,name in enumerate(NAMES):
        if name not in captures:
            continue
        raw,log,blob=captures[name]
        need(gzip.decompress(blob)==raw,'Corrupted archived body')
        doc=r.read(raw)
        eq(doc['settings'],m.config(i==0),'Wrong phase')
        prior=captures[NAMES[0]][0] if i else None
        m.verify(doc,prior,seal)
        if i:
            cross_check(doc)
        if build is not None:
            eq(doc['build'],build,'Different artifacts')
        need(console(doc,raw)==log,'Original console differs')
        index['captures'][name]=dict(sha256=r.sha(raw),compressed_sha256=r.sha(blob),bytes=len(raw),
            log_sha256=r.sha(log),proof_sha256=doc['proof_sha256'],summary=doc['summary'])
    return index


def layout(captures,index):
    files={name:(HERE/name).read_bytes() for name in SCRIPTS}
    for name,(_,log,blob) in captures.items():
        files['raw/'+name+'.json.gz']=blob
        files['raw/'+name+'.log']=log
    files['manifest.json']=(json.dumps(index,indent=2,allow_nan=False)+'\n').encode()
    files['summary.md']=render(index)
    files['SHA256SUMS']=''.join(f'{r.sha(files[k])}  {k}\n' for k in sorted(files)).encode()
    return files


def read(seal,build):
    index=r.read((HERE/'manifest.json').read_bytes())
    eq(index['seal'],seal,'Build seal differs')
    captures={}
    for name in index['captures']:
        need(name in NAMES,'Wrong name')
        blob=(HERE/'raw'/(name+'.json.gz')).read_bytes()
        log=(HERE/'raw'/(name+'.log')).read_bytes()
        captures[name]=(gzip.decompress(blob),log,blob)
    expected=layout(captures,inspect(captures,seal,build))
    present={str(p.relative_to(HERE)) for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    need(present==set(expected),'Unexpected inventory '+str(present^set(expected)))
    for k,data in expected.items():
        need((HERE/k).read_bytes()==data,'Changed file '+k)
    return captures


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--work',type=Path)
    cli.add_argument('--seal')
    cli.add_argument('--add',type=Path,nargs='+')
    cli.add_argument('--complete',action='store_true')
    args=cli.parse_args()
    old=HERE/'manifest.json'
    need(args.seal or (not args.add and old.is_file()),'Specify the measured --seal for ingestion')
    seal=args.seal or r.read(old.read_bytes())['seal']
    build=m.build(args.work,seal) if args.work else None
    captures=read(seal,build) if old.exists() else {}
    if args.add:
        need(build,'Use the measured --work for ingestion')
        if not captures:
            need(not any((HERE/n).exists() for n in ('SHA256SUMS','summary.md')),'Incomplete archive')
        for path in args.add:
            name=path.stem
            need(path.suffix=='.json' and name in NAMES and name not in captures,'Wrong or repeated capture')
            raw=path.read_bytes()
            captures[name]=(raw,path.with_suffix('.log').read_bytes(),gzip.compress(raw,mtime=0))
        files=layout(captures,inspect(captures,seal,build))
        (HERE/'raw').mkdir(exist_ok=True)
        for path in args.add:
            for ending in ('.json.gz','.log'):
                name='raw/'+path.stem+ending
                with (HERE/name).open('xb') as f:
                    f.write(files[name])
        for name in ('manifest.json','summary.md','SHA256SUMS'):
            (HERE/name).write_bytes(files[name])
        captures=read(seal,build)
    need(bool(captures) and (not args.complete or len(captures)==2),'Incomplete comparison')
    print('Verified',len(captures),'lookahead records against primary scores and build',seal)


if __name__=='__main__':
    main()
