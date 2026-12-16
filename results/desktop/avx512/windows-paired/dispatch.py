"""Compile the same CMake-generated attention unit with three dispatch policies."""
from pathlib import Path
import subprocess as sp
import json,shlex,sys,hashlib,re
source,build,out,coff,base=map(lambda f:Path(f).resolve(),sys.argv[1:])
commands=json.loads((build/"compile_commands.json").read_text())
record,=[r for r in commands if Path(r["file"]).name=="desktop-ops.cpp"]
cmd=shlex.split(record["command"])
assert Path(record["directory"]).resolve()==build and cmd.count('-o')==1 and '-c' in cmd
assert 'LLMCPU_KV512_EXTERNAL' not in record["command"]
assert str(source/"src/desktop/grouped_attention.inc") in Path(record["file"]).read_text()
def pin(path):
    print(hashlib.sha256(path.read_bytes()).hexdigest(),path)
pin(Path(record["file"]))
pin(coff)
for name,opts in [('external',['-DLLMCPU_KV512_EXTERNAL=1','-DLLMCPU_KV512_MS_ABI=1']),
                  ('normal',[]),
                  ('restricted',['-DLLMCPU_TEST_AVX2_ONLY=1','-DLLMCPU_KV512_EXTERNAL=1','-DLLMCPU_KV512_MS_ABI=1'])]:
    dst=out/name/'llama/ggml/src'
    dst.mkdir(parents=True)
    obj=out/name/'desktop-ops.cpp.o'
    current=cmd[:]
    current[current.index('-o')+1]=str(obj)
    sp.run(current+opts,cwd=build,check=True)
    pin(obj)
    nm=sp.check_output(['nm','-u',obj],text=True)
    pending=set(re.findall(r'\bllmcpu_kv512_[a-z_]+',nm))
    expected={'llmcpu_kv512_'+s for s in ('scores','scores_hint','values','values_hint')} if name=='external' else set()
    assert pending==expected,(pending,expected)
    dis=sp.check_output(['objdump','-d','-w','-Mintel',obj],text=True)
    evex=sum(bool(re.match(r'^\s*[a-f0-9]+:\t62 ',row)) for row in dis.splitlines())
    assert (evex>0)==(name=='normal'),(name,evex)
    print('EVEX',evex,'external',sorted(pending))
    lib=dst/'libggml-cpu.a'
    flavour='desktop-avx2' if name=='restricted' else 'linux'
    original=base/'build'/flavour/'llama/ggml/src/libggml-cpu.a'
    assert not lib.exists()
    lib.write_bytes(original.read_bytes())
    for static in ('libggml.a','libggml-base.a'):
        (dst/static).write_bytes((original.parent/static).read_bytes())
    sp.run(['ar','rs',lib,obj,*([coff] if name=='external' else [])],check=True)
    members=sp.check_output(['ar','t',lib],text=True).splitlines()
    assert members.count(obj.name)==1 and members.count(coff.name)==int(name=='external')
    assert sp.check_output(['ar','p',lib,obj.name])==obj.read_bytes()
    pin(lib)
    if name=='external':
        assert sp.check_output(['ar','p',lib,coff.name])==coff.read_bytes()
    print("PASS",name,"archive",len(members))
