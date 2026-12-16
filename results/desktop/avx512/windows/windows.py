"""Check Windows COFF generation on the exact staged artifacts. No execution implied."""
from pathlib import Path
import os,sys,json,shlex,shutil,subprocess as sp
from hashlib import sha256
import tempfile
R=Path.cwd()
run=R/'local-runs'
root=run/'index-check'
stage=root/'raw17'
build=stage/'build/stage'
entries=json.loads((build/'compile_commands.json').read_text())

def sha(p):
    return sha256(p.read_bytes()).hexdigest()

def get(name):
    for e in entries:
        if e['file'].endswith('/'+name):return e
    for e in entries:
        src=Path(e['file'])
        if '/Unity/' in str(src) and src.is_file() and ('/'+name+'"') in src.read_text():return e
    raise ValueError(name)

def check(d,tag,name):
    post=root/tag
    from_build=name.startswith('desktop-')
    standalone=name in ('slot_windows.cpp','prefix_blocks.cpp')
    if tag=='bundle83':
        rels=('src/desktop/slots.hpp','src/desktop/slot_order.inc','src/desktop/slot_context.inc',
              'src/desktop/prefix_oss.inc','src/desktop/prefix_blocks.hpp','src/desktop/prefix_blocks.cmake',
              'src/desktop/slots.cmake','tests/slot_windows.cpp','tests/prefix_blocks.cpp')
        for rel in rels:
            assert sha(stage/rel)==sha(post/rel)==sha(root/'bundle76'/rel),rel
    if from_build:
        p=d/name
        src=build/name
        text=src.read_text()
        expected={'desktop-ops.cpp':'grouped_attention.inc','desktop-context.cpp':'prefix_oss.inc',
                  'desktop-server.cpp':'prefix_blocks.hpp'}
        assert str(stage/'src/desktop'/expected[name]) in text
        p.write_text(text.replace(str(stage/'src/desktop'),str(post/'src/desktop')))
    elif standalone or name=='kquants.cpp':p=post/'tests'/name
    else:p=post/'src/desktop'/name
    flags=['-I'+str(post/'src/desktop')]
    if not standalone:
        e=get(name)
        flags.extend(arg.replace(str(stage/'src/desktop'),str(post/'src/desktop')) for arg in shlex.split(e['command'])
                     if arg.startswith(('-I','-D','-m')) and not arg.startswith(('-D_GNU_SOURCE','-D_XOPEN_SOURCE','-march')))
    obj=d/(tag+'-'+name+'.obj')
    cmd=[sys.executable,'-m','ziglang','c++','-target','x86_64-windows-gnu',
         '-std=c++17','-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_WIN32_WINNT=0x0A00',
         '-Wno-macro-redefined','-c','-o',str(obj),'-O1',*flags,str(p)]
    print("Compiling",tag,name,sha(p),flush=True)
    sp.run(cmd,check=True)
    assert obj.read_bytes()[:2]==b'd\x86'
    if name=='desktop-ops.cpp':
        dis=sp.check_output(['objdump','-d','-M','intel',obj])
        assert b'vcvtph2ps zmm' in dis
    print('COFF',tag,name,obj.stat().st_size,sha(obj),flush=True)

targets={
    'bundle83':('slot_windows.cpp','prefix_blocks.cpp','desktop-context.cpp','desktop-server.cpp'),
    'kvspread80':('desktop-ops.cpp','kquants.cpp'),
    'column80':('suffix.cpp','kquants.cpp')
}
os.environ['TMPDIR']='/dev/shm'
sp.run([sys.executable,'-m','ziglang','c++','--version'],check=True)
with tempfile.TemporaryDirectory(dir='/dev/shm') as t:
    d=Path(t)
    for tag in sys.argv[1:]:
        for name in targets[tag]: check(d,tag,name)
