"""Derive the replay and guard from the published single-process and native studies."""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'results/desktop/kv-wide/quad/generate.py').is_file())
WIDE=ROOT/'results/desktop/kv-wide'
BASE=WIDE/'probe'
NATIVE=WIDE/'stride/native'
REDUCER='289a2e3336cedd42144fa584a9995ce62320f6e9791d386b415cd6944ca1023f'
HELPERS='ce66905f81e32c4a5c13aeffd35ce6113eff452aeca0a6c3719f3ededd74a361'
INPUTS='380ae85dbc5fd9b2e0acb714460431391606b512aaaaec31970e5f105969c979'


def source(path,expected):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError('Different input '+str(path))
    return raw.decode()


pins={name:key for key,name in (line.split('  ',1) for line in
      source(HERE/'inputs.sha256',INPUTS).splitlines())}
generator=WIDE/'quad/generate.py'
source(generator,pins[str(generator.relative_to(ROOT))])
spec=spec_from_file_location('quad_generator',generator)
quad=module_from_spec(spec)
spec.loader.exec_module(quad)
ORDERS=quad.ORDERS


def program():
    data=quad.probe().decode()
    def edit(a,b):
        nonlocal data
        if data.count(a)!=1:
            raise ValueError('Unexpected driver fragment '+a[:64])
        data=data.replace(a,b)
    edit('Isolated Qwen3 4B three-arm replay.','Qwen3 0.6B cache traversal comparison.')
    edit('const bool small=false;','const bool small=true;')
    edit('flag("LLMCPU_GROUPED_KV","1")','flag("LLMCPU_GROUPED_KV",nullptr)')
    edit('LLMCPU_QUAD_TEST','LLMCPU_STRIDE_TEST')
    edit('quad model.gguf','stride model.gguf')
    edit('''                expected[mode]=uint64_t(36)*threads;
                const uint64_t rows=uint64_t(groups)*(prefix+i+1);
                if (mode==1) expected[7]=expected[8]=rows*2;
                if (mode==2) expected[3]=expected[4]=rows;''',
         '''                expected[mode]=uint64_t(28)*threads;
                expected[3+mode]=uint64_t(groups)*(prefix+i+1);
                expected[6+mode]=uint64_t(28)*threads*16*130;''')
    if data.count('qwen3-4b')!=2 or 'kvwide_' in data:
        raise ValueError('Unexpected inherited comparison')
    return data.replace('qwen3-4b','qwen3-0.6b').replace('quad_','stride_').encode()


def guard():
    bench=NATIVE/'bench.cpp'
    code=source(bench,pins[str(bench.relative_to(ROOT))])
    begin=code.index('namespace {\nconstexpr int H=')
    end=code.index('static long long stamp(',begin)
    return (code[begin:end].rstrip()+'\n} // namespace\n').encode()


def generated():
    return {'stride.cpp':sha256(program()).hexdigest(),'guard.inc':sha256(guard()).hexdigest(),
            'reducer.inc':REDUCER,'helpers.inc':HELPERS}


if __name__=='__main__':
    out=Path(sys.argv[1])
    for name,body in [('stride.cpp',program()),('guard.inc',guard()),('reducer.inc',quad.reducer())]:
        with (out/name).open('xb') as f:
            f.write(body)
    for name,h in generated().items():
        source(out/name,h)
        print(h,name)
