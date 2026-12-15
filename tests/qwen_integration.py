"""End-to-end invariants for the BF16 decoder. Uses the real Qwen 0.5B."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import tempfile

MODEL = 'models/q05/bf16.gguf'
DEV = 'tests/qwen/dev.ids'
PROGRAM = os.environ.get('BF16_PROGRAM', 'build/qwen')


def run(*args, model=MODEL, ok=True, env=None):
    p = subprocess.run([PROGRAM,model,*map(str,args)],capture_output=True,text=True,env=env)
    if p.returncode != (0 if ok else 1):
        raise AssertionError((p.args, p.returncode, p.stderr))
    if ok:
        return [json.loads(s) for s in p.stdout.splitlines()], p.stderr
    if 'error:' not in p.stderr:
        raise AssertionError(p.stderr)


def outputs(rows):
    return [r['outputs'] for r in rows]


def test(directory):
    inputs = directory/'prompts.ids'
    inputs.write_text(''.join(Path(DEV).read_text().splitlines(keepends=True)[:2]))
    base = ['--input', inputs, '--steps', 24]
    control, _ = run(*base,'--threads',4,'--group',1,'--raw')
    draft = ['--draft',MODEL,'--speculate',5,'--branches',2,'--margin',2]
    for threads,options in [(1,['--no-huge','--group',7]),(2,['--group',48,'--lookup',16]),
                            (3,[*draft,'--separate-draft-kv']),
                            (4,[*draft,'--confidence',0.35,'--shortlist',32768]),
                            (4,[*draft,'--lookup',5,'--confidence',0.2,'--repeat',2])]:
        rows, log = run(*base,'--threads',threads,'--profile',*options)
        assert 'initial_worker_cpus' in log and f'threads={threads} ' in log
        assert outputs(rows)==outputs(control)*(2 if '--repeat' in options else 1)
        for r in rows:
            assert r['passes']+r['accepted']+r['hits']==r['generated']==24
            assert r['accepted']<=r['drafts'] and r['hits']<=r['leaves']
        if '--draft' in options:
            mode='separate' if '--separate-draft-kv' in options else 'verified-prefix'
            assert f'draft_kv={mode}' in log
            assert sum(r['drafts']-r['accepted'] for r in rows)>0
            assert sum(r['leaves'] for r in rows)>0
            assert sum(r['accepted'] for r in rows)>0
    # A short prompt after a longer, unrelated request must not see
    # previous KV rows, either in proposals or the verified response.
    mixed=directory/'mixed.ids'
    context=' '.join(Path('tests/qwen/validation.ids').read_text().split()[:257])
    mixed.write_text('785\n'+context+'\n785\n')
    short=['--input',mixed,'--steps',8,'--threads',3,'--profile']
    direct,_=run(*short)
    shared,log=run(*short,*draft)
    assert 'draft_kv=verified-prefix' in log and outputs(shared)==outputs(direct)
    for field in ('passes','drafts','accepted','leaves','hits','outputs'):
        assert shared[0][field]==shared[2][field]
    # Only identical path strings can reuse a mapping. Even another
    # spelling of this same file must select the independent draft path.
    alias,log=run(*short,'--draft','./'+MODEL)
    assert 'draft_kv=separate' in log and outputs(alias)==outputs(direct)
    # An earlier leaf must never expose the later, rejected part of the path.
    rows,_ = run('--input',DEV,'--steps',48,*draft,'--confidence',0.25)
    assert sum(r['hits'] for r in rows)>0
    direct,_ = run('--input',DEV,'--steps',48)
    assert outputs(direct)==outputs(rows)
    # Score an uneven tail, with more than six inputs per tile.
    hashes = []
    for group in (1,6,17,48):
        path=directory/'logits.f32'
        rows,_ = run('--input',inputs,'--score','--dump',path,'--group',group)
        assert path.stat().st_size == 4*151936*sum(r['positions'] for r in rows)
        with path.open('rb') as f:
            hashes.append(hashlib.file_digest(f,'sha256').digest())
    assert len(set(hashes))==1
    # Check every position across key tiles and prompt-group boundaries.
    long_prompt=directory/'long.ids'
    long_prompt.write_text(' '.join(Path('tests/qwen/validation.ids').read_text().split()[:129])+'\n')
    for group in (64,128):
        path=directory/'long-logits.f32'
        run('--input',long_prompt,'--score','--batch-math','--dump',path,'--group',group)
        with path.open('rb') as f:
            hashes.append(hashlib.file_digest(f,'sha256').digest())
    assert hashes[-2]==hashes[-1]
    # Independent contexts, including odd sizes and the maximum input count.
    stream_file=directory/'batch.ids'
    ids = [151643]+list(range(1001,1048))
    stream_file.write_text(''.join(f'{x}\n' for x in ids))
    solo,_=run('--input',stream_file,'--steps',2)
    for n in (2,7,12,24,48):
        rows,_=run('--streams',n,'--steps',2,'--repeat',2)
        for row in rows:
            assert row['outputs']==[r['outputs'][0] for r in solo[:n]]
    # Environment-driven thread selection must also work without --threads.
    _,log = run('--steps',1,env=dict(os.environ,OMP_NUM_THREADS='1'))
    assert 'threads=1 ' in log
    for flags in [('--threads',0),('--steps',-1),('--streams',49),('--group',49),
                  ('--separate-draft-kv',),('--lookup',48),('--score','--lookup',2),('--branches',2),
                  ('--margin','nan'),('--draft',MODEL,'--speculate',6),
                  ('--streams',2,'--stop'),('--dump',directory/'x'),('--input',directory/'missing')]:
        run(*flags,ok=False)
    for text in ('', '151936\n', '-1\n', '10 a\n', '1 999999999999999999999999'):
        inputs.write_text(text)
        run('--input',inputs,ok=False)
    inputs.write_text('1 2\n3\n')
    run('--input',inputs,'--streams',2,ok=False)
    broken=directory/'broken.gguf'
    broken.write_bytes(bytes(64))
    run(model=broken,ok=False)
    with open(MODEL,'rb') as source:
        broken.write_bytes(source.read(512))
    run(model=broken,ok=False)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        test(Path(tmp))
    print("Verified greedy decoding, branch rollback, profiling, scores, batching, streams and errors.")
