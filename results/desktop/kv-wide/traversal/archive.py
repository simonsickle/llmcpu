"""Append complete AVX-512 traversal observations and verify the original transcripts."""
import argparse
from contextlib import redirect_stdout
import gzip
from io import StringIO
import json
from pathlib import Path

import measure as m
from measure import r,need,eq

HERE=Path(__file__).resolve().parent
NAMES=('kvstride84-check','kvstride84-time')
SCRIPTS=(*m.DRIVERS,'archive.py','test_measure.py','README.md')


def console(doc,raw):
    stream=StringIO()
    with redirect_stdout(stream):
        m.show(doc,raw)
    return stream.getvalue().encode()


def render(index):
    lines=['# Qwen3 0.6B cache traversal with AVX-512','',
           '[Method](README.md) · [Record digests and ratios](manifest.json) · '
           '[Score comparison](raw/kvstride84-check.json.gz) · [Console](raw/kvstride84-check.log)','',
           'Original uses production two-head AVX-512 attention. Heads checks the mask once. '
           'Blocks also interchanges the worker’s block and head-pair loops. All three run the same score and value kernels.','',
           '| Prefix | Output positions | FP32 per arm | Linked to b13171 | Worker chunks per continuation |',
           '| ---: | ---: | ---: | ---: | ---: |']
    for n in m.LENGTHS:
        lines.append(f'| {n:,} | {r.STEPS+1} | {(r.STEPS+1)*r.WIDTH:,} | {r.STEPS*r.WIDTH:,} | 84 |')
    lines+=['','Each prefix includes the last prompt score and 16 continuation scores. '
            'The [earlier check](../raw/kvbench65-check-qwen3-0.6b.json.gz) supplies the independent '
            'continuation comparison at the same position and worker count.']
    if NAMES[1] in index['captures']:
        lines+=['','[Timing record](raw/kvstride84-time.json.gz) · [Console](raw/kvstride84-time.log)','',
                'The first two time columns give the median milliseconds per token over 12 rotations. '
                'Each paired ratio divides the total for the first arm by the total for the second '
                'within the same rotation. A win means the second arm finished sooner. '
                'The last two columns split the median by which arm ran earlier.']
        table=index['captures'][NAMES[1]]['summary']
        for clock,title in [('wall_ns','Elapsed time'),('cpu_ns','Process CPU time')]:
            lines+=['','## '+title,'',
                    '| Prefix | First | Second | First ms | Second ms | Paired | Wins | MAD | First earlier | Second earlier |',
                    '| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
            for n,metrics in table.items():
                series=metrics[clock]
                for x,y in [('original','blocks'),('heads','blocks'),('original','heads')]:
                    s=series[x+'_over_'+y]
                    a,b=(series['median_ms'][k] for k in (x,y))
                    lines.append(f"| {int(n):,} | {x.title()} | {y.title()} | {a:.3f} | {b:.3f} | "
                                 f"{s['paired']:.4f}× | {s['wins']}/12 | {s['mad']:.4f} | "
                                 f"{s['first']:.4f}× | {s['second']:.4f}× |")
        lines+=['','These intervals cover synchronized single-token graphs in an existing model context. '
                'They exclude prompt processing and server overhead.']
    return ('\n'.join(lines)+'\n').encode()


def original():
    """Check the first run independently of the replacement driver and its seal."""
    stem='raw/kvstride80-check'
    blob=(HERE/(stem+'.json.gz')).read_bytes()
    log=(HERE/(stem+'.log')).read_bytes()
    eq(r.sha(blob),'891a32cf4f91cd8290734369dbebacc510ad1e26feae389683962b2571ba14ed','Original score bytes')
    raw=gzip.decompress(blob)
    eq(r.sha(raw),'6ebaa1c6c7ee15c786bc1dcc30850e4d701cba4d5211aacc26c8a1368194b8f7','Original score digest')
    doc=r.read(raw)
    eq(doc['settings'],m.config(True),'Original score parameters')
    eq(doc['summary'],m.stats(doc),'Original score totals')
    need(doc['proof_sha256'] is None and console(doc,raw)==log,'Original score transcript')
    eq(m.seal_for(doc['build']),'b6bb71e5e752e949a5130db808f55a8aa72819ffd137ba5d9361909e81a31aac','Original build')
    return {stem+'.json.gz':blob,stem+'.log':log},m.records(doc)


def inspect(captures,seal,build):
    need(set(captures) in ({NAMES[0]},set(NAMES)),'Need the original score capture')
    _,earlier=original()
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
        if not i:
            eq(m.records(doc),earlier,'Rechecked score histories differ from the original')
        if build is not None:
            eq(doc['build'],build,'Different artifacts')
        need(console(doc,raw)==log,'Original console differs')
        index['captures'][name]=dict(sha256=r.sha(raw),compressed_sha256=r.sha(blob),bytes=len(raw),
            log_sha256=r.sha(log),proof_sha256=doc['proof_sha256'],summary=doc['summary'])
    return index


def layout(captures,index):
    files,_=original()
    files.update({name:(HERE/name).read_bytes() for name in SCRIPTS})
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
    print('Verified',len(captures),'traversal records against primary scores and build',seal)


if __name__=='__main__':
    main()
