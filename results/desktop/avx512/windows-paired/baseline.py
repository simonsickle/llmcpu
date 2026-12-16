"""Confirm that Windows callers with different ggml reductions cannot use the paired object."""
import json
from pathlib import Path
import shlex
import subprocess as sp
import sys

def check(build):
    units=json.loads((build/'compile_commands.json').read_bytes())
    unit,=[e for e in units if Path(e['file']).name=='desktop-ops.cpp']
    options=[o for o in shlex.split(unit['command']) if o.startswith(('-D','-I','-m')) and
             not o.startswith(('-D_GNU_SOURCE','-D_XOPEN_SOURCE','-march'))]
    if '-DLLMCPU_KV512_EXTERNAL' not in options:
        raise ValueError("Use the Windows build with external calls enabled")
    base=[sys.executable,'-m','ziglang','c++','-target','x86_64-windows-gnu','-std=c++17',
          '-DNOMINMAX','-DWIN32_LEAN_AND_MEAN','-D_WIN32_WINNT=0x0A00','-Wno-macro-redefined',
          '-E','-P', *options]
    for flag in ('','-mavx512f','-mno-avx2','-mno-fma','-mno-f16c','-DLLMCPU_TEST_AVX2_ONLY'):
        body=sp.check_output([*base,*([flag] if flag else []),unit['file']],cwd=build,text=True)
        # Omit the unconditional declarations preceding the kv512 namespace.
        if body.count('namespace kv512 {')!=1:
            raise ValueError('Missing attention namespace')
        body=body.split('namespace kv512 {')[1]
        calls={symbol for op in ['scores','values'] for ext in ['','_hint']
               if (symbol:='llmcpu_kv512_'+op+ext) in body}
        if len(calls)!=(0 if flag else 4) or ('"LLMCPU_KV512_LONG"' in body)!=bool(not flag):
            raise ValueError(f'{flag} unexpectedly selected {sorted(calls)}')
        print('PASS',flag or 'baseline',len(calls),'external references')

if __name__=='__main__':
    check(Path(sys.argv[1]).resolve())
