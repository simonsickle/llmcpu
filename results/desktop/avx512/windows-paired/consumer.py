"""Verify a Windows Ninja graph and its compiled attention consumer."""
from pathlib import Path
import json,subprocess as sp,re,sys,shlex
from hashlib import sha256

src,build=map(lambda p:Path(p).resolve(),sys.argv[1:3])
restricted=sys.argv[3]=='ON'
if sys.argv[3] not in ('ON','OFF') or not __debug__:raise ValueError('Need ON or OFF')
units=json.loads((build/'compile_commands.json').read_text())
match,=[e for e in units if Path(e['file']).name=='desktop-ops.cpp']
defs=lambda entry: shlex.split(entry['command'])
actual=defs(match)
external='-DLLMCPU_KV512_EXTERNAL'
avx2='-DLLMCPU_TEST_AVX2_ONLY'
assert (avx2 in actual)==restricted
assert (external in actual)!=restricted
assert sum(external in defs(rec) for rec in units)==int(not restricted)
recipe=sp.check_output(['ninja','-C',build,'-t','commands','ggml-cpu'],text=True)
assert ('kv512_external.obj' in recipe)!=restricted
if not restricted:
    hits=[line for line in recipe.splitlines() if 'kv512_external.obj' in line]
    assert any('windows-msvc' in row and 'kv512_external.cpp' in row and '-ffp-contract=off' in row for row in hits)
    assert 'kv512_external.obj' in recipe.splitlines()[-1]
    assert (build/'kv512_external.obj').is_file()
assert Path(match['file']).resolve()==(build/'desktop-ops.cpp').resolve()
assert str(src/'src/desktop/grouped_attention.inc') in Path(match['file']).read_text()
print('PASS generated build graph restricted',restricted,'external',not restricted)
obj=build/'desktop-ops-consumer.obj'
assert not obj.exists()
opts=[opt for opt in actual if opt.startswith(('-D','-I','-m')) and not opt.startswith(('-D_GNU_SOURCE','-D_XOPEN_SOURCE','-march'))]
args=[sys.executable,'-m','ziglang','c++','-target','x86_64-windows-gnu','-std=c++17','-O1',
      '-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_WIN32_WINNT=0x0A00','-Wno-macro-redefined','-c',
      *opts,match['file'],'-o',str(obj)]
print(shlex.join(args),flush=True)
sp.run(args,check=True,cwd=build)
assert obj.read_bytes()[:2]==b'\x64\x86'
symbols=sp.check_output(['nm','-u',obj],text=True)
want={'llmcpu_kv512_'+n for n in ('scores','scores_hint','values','values_hint')} if not restricted else set()
got=set(re.findall(r'\bllmcpu_kv512_[a-z_]+',symbols))
assert got==want,(got,want)
asm=sp.check_output(['objdump','-w','-d','-Mintel',obj],text=True)
lines=[s for s in asm.splitlines() if re.match(r'^\s*[a-f0-9]+:',s)]
assert len(lines)>0
assert not any(re.match(r'^\s*[a-f0-9]+:\t62 ',row) or 'zmm' in row or re.search(r'\bvpdp',row) for row in lines)
print('PASS Windows x64 consumer',sha256(obj.read_bytes()).hexdigest(),len(lines),'instructions, zero EVEX and vpdp, external symbols',sorted(got))
