"""Inspect the two 512-bit products and restricted translation unit with a second compiler."""
import sys, subprocess as sp, shlex, json, re
from pathlib import Path
from hashlib import sha256

def pin(p):
    print(sha256(p.read_bytes()).hexdigest(),p,flush=True)

def loop(s,out,zig):
    out.mkdir()
    for name in ("linux","desktop-avx2"):
        build=s/"build"/name
        file=build/"desktop-ops.cpp"
        record,=[r for r in json.loads((build/"compile_commands.json").read_text()) if Path(r["file"]).name==file.name]
        assert file==Path(record["file"])
        pin(file)
        cmd=shlex.split(record["command"])
        obj=out/(name+".o")
        flags=cmd[1:cmd.index("-o")]
        args=[*zig,"-target","x86_64-linux-gnu","-mcpu=x86_64_v3",*flags,
              "-nostdinc","-nostdinc++","-isystem","/usr/include/c++/14","-isystem","/usr/include/x86_64-linux-gnu/c++/14",
              "-isystem",str(Path(zig[0]).parent/"lib/include"),"-isystem","/usr/include/x86_64-linux-gnu","-isystem","/usr/include","-c",str(file),"-o",str(obj)]
        print(shlex.join(args),flush=True)
        sp.run(args,check=True)
        pin(obj)
        text=sp.check_output(["objdump","-d","-w","-Mintel","-C",obj],text=True)
        evex=len(re.findall(r'^\s*[0-9a-f]+:\t62 ',text,re.M))
        wide=(name=="linux")
        expect={"128, 64","64, 128"} if wide else set()
        seen=set(re.findall(r'::fa512::gemm<(\d+, \d+)>',text))
        assert seen==expect and (evex>0)==wide,(evex,seen)
        assert (b"llmcpu tiled attention AVX-512" in obj.read_bytes())==wide
        print("PASS",name,"evex",evex,"functions",sorted(seen))
if __name__=="__main__":
    assert __debug__
    import ziglang
    zig=[str(Path(ziglang.__file__).with_name("zig")),"cc"]
    sp.run([*zig,"--version"],check=True)
    loop(*map(Path,sys.argv[1:]),zig)
