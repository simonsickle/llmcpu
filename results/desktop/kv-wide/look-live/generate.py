"""Replay the four pinned native arms in the original Qwen3 traversal harness."""
from hashlib import sha256
from importlib.util import module_from_spec,spec_from_file_location
from itertools import permutations
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/'results/desktop/kv-wide/traversal/generate.py').is_file())
WIDE=ROOT/'results/desktop/kv-wide'
BASE=WIDE/'probe'
NATIVE=WIDE/'look/native'
if not NATIVE.exists():
    NATIVE=ROOT/'local-runs/kvlook86'

INPUTS='c20a33ca3279e961676de791271d66283a40a6d18de6a872f2a99a1e415dee0e'
SOURCE='958c979f277c5f089a5756a19fe24fc71ecf572f8400acaa31250043e8471ef9'
STRIDE='17ffb64bb6455cd42860424da27e833afd0b8442ce172942477e59aac5fcdb75'
KERNELS={'bench.cpp':'104591703b57d75ee790ee6f73e752a9d85486444ae9599a9e40b841c1e189ee',
         'wide.inc':'6b85fba4d9eb4cecc20f6d225d0459a93fe21d57abe1d560bb70c38461545be0',
         'plain_hints.inc':'04a578675aa8839a6490ea03f9269afe7866c5b9d33415c303f247258b4c0a63',
         'helpers.inc':'7b9c11c68c3c4ca368e009bfa481c3f01b235554c7181bb0512eb07f7daebd87'}


def source(path,expected):
    raw=path.read_bytes()
    if sha256(raw).hexdigest()!=expected:
        raise ValueError('Different input '+str(path))
    return raw.decode()


def hashes(path,h):
    return {name:key for key,name in (line.split('  ',1) for line in source(path,h).splitlines())}


def load(path,h):
    source(path,h)
    spec=spec_from_file_location('look_live_'+path.stem,path)
    module=module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pins=hashes(HERE/'inputs.sha256',INPUTS)
native=hashes(HERE/'native.sha256',SOURCE)
for name,h in native.items():
    source(NATIVE/name,h)
traversal=load(WIDE/'traversal/generate.py',pins['results/desktop/kv-wide/traversal/generate.py'])
prepare=load(NATIVE/'prepare.py',native['prepare.py'])
prepare.STRIDE=WIDE/'stride/native'
report=load(NATIVE/'report.py',native['report.py'])
ORDERS=tuple(report.order(r) for r in range(24))
if sorted(ORDERS)!=list(permutations(range(4))):
    raise ValueError('Need all 24 arm orders')


def program():
    raw=traversal.program()
    if sha256(raw).hexdigest()!=STRIDE:
        raise ValueError('Unexpected traversal driver')
    code=raw.decode()

    def edit(a,b,n=1):
        nonlocal code
        if code.count(a)!=n:
            raise ValueError('Unexpected driver fragment '+a[:64])
        code=code.replace(a,b)

    edit('cache traversal comparison','key packing and prefetch comparison')
    edit('LLMCPU_STRIDE_TEST','LLMCPU_LOOK_TEST')
    edit('stride model.gguf','look model.gguf')
    cells=','.join('{'+','.join(map(str,row))+'}' for row in ORDERS)
    order=code[code.index('constexpr int order[]'):code.index('constexpr int lengths[]')]
    edit(order,'constexpr int order[][4]={'+cells+'};\n')
    edit('Counts=std::array<uint64_t,9>', 'Counts=std::array<uint64_t,12>')
    edit('expected[3+mode]', 'expected[4+mode]')
    edit('expected[6+mode]', 'expected[8+mode]')
    edit('mode<3;', 'mode<4;')
    edit('place<3;', 'place<4;',2)
    edit('trial(-2,place,2-place,', 'trial(-2,place,3-place,')
    edit('stride_mode(1,1) && stride_mode(2,1)',
         'stride_mode(0,1) && stride_mode(1,1) && stride_mode(2,1) && stride_mode(3,1)')
    return code.replace('stride_','look_').encode()


def layer():
    bench=prepare.benchmark()
    if sha256(bench.encode()).hexdigest()!=KERNELS['bench.cpp']:
        raise ValueError('Unexpected synthetic guard')
    begin=bench.index('namespace {\nconstexpr int H=')
    end=bench.index('static long long stamp(',begin)
    return (bench[begin:end].rstrip()+'\n} // namespace\n').encode()


def generated():
    return {'look.cpp':sha256(program()).hexdigest(),'layer.inc':sha256(layer()).hexdigest(),
            'reducer.inc':traversal.REDUCER,**KERNELS}


if __name__=='__main__':
    out=Path(sys.argv[1])
    for name,body in [('look.cpp',program()),('layer.inc',layer()),('reducer.inc',traversal.quad.reducer())]:
        with (out/name).open('xb') as f:
            f.write(body)
    for name,h in generated().items():
        source(out/name,h)
        print(h,name)
