"""Check two unchanged links before replacing a single CPU archive in the long-context server."""
from pathlib import Path
import sys, subprocess as sp, shlex
import re

here=Path(__file__).resolve().parent
root=next(p for p in here.parents if (p/'results/desktop/kv-wide/long/link.py').is_file())
sys.path.insert(0,str(root/'results/desktop/kv-wide/long'))
from link import need, sha, link_command, SERVER, MARK, GGML, LIB

def main():
    original,prior,work,output=map(lambda p:Path(p).resolve(),sys.argv[1:])
    output.mkdir()
    args=link_command(original)
    need(args==link_command(prior),'Different long link')
    cpu=LIB+'libggml-cpu.a'
    paths={original/t for t in args if not t.startswith('-')} | {prior/t for t in GGML}
    paths.update((original/SERVER,prior/SERVER,work/'normal'/cpu,work/'external'/cpu))
    pins={f:sha(f) for f in sorted(paths)}
    for f,h in pins.items(): print(h,f)
    for variant in ('original','prior','external','normal'):
        dest=output/variant/SERVER
        dest.parent.mkdir(parents=True)
        cmd=['/usr/bin/c++','-O3','-DNDEBUG','-o',str(dest)]
        if variant=='external':
            cmd.append('-Wl,-z,noexecstack')
        for inp in args:
            base=prior if variant!='original' and inp in GGML else original
            if variant in ('external','normal') and inp==cpu:
                base=work/variant
            cmd.append(inp if inp.startswith('-') else str(base/inp))
        print(shlex.join(cmd))
        sp.run(cmd,check=True)
        if variant=='original':need(sha(dest)==pins[original/SERVER],'Original relink changed')
        if variant=='prior':need(sha(dest)==pins[prior/SERVER],'Long relink changed')
        need((MARK in dest.read_bytes())==(variant!='original'),'Long marker')
        symbols=sp.check_output(['nm',dest],text=True)
        count=len(re.findall(r'^[0-9a-f]+ [Tt] llmcpu_kv512_(scores|values)(_hint)?$',symbols,re.M))
        need(count==(4 if variant=='external' else 0),'External symbol mismatch')
        sp.run([dest,'--version'],check=True)
        print('PASS',variant,sha(dest),count,'external entry points')
    need(all(sha(f)==h for f,h in pins.items()),'Inputs changed')

if __name__=='__main__':
    main()
