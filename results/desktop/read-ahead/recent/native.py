"""Compare a simple interval reconstruction to C++ synthetic residency runs."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib
import json
import os
import subprocess

HERE=Path(__file__).resolve().parent
DEFAULT=Path("results/desktop/mxfp4-tickets/routes/database.json")
MODEL="27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
STRIDE=2880*2880//32*17
WINDOW=2<<20
assert __debug__


def inputs(path):
    raw=path.read_bytes()
    report=json.loads(raw)
    assert report["model_sha256"]==MODEL
    assert report["layout"]=="mapped" and report["quant"]=="MXFP4"
    assert report["steps"]==64 and report["top_k"]==4 and report["layers"]==24
    masks=report["masks"]
    assert len(masks)==64 and all(len(row)==24 for row in masks)
    assert all(len(v)==8 and int(v,16).bit_count()==4 for row in masks for v in row)
    pairs=sum((int(a,16)&int(b,16)).bit_count()
              for j in range(1,64,2) for a,b in zip(masks[j-1],masks[j],strict=True))
    assert pairs==1366
    return masks,hashlib.sha256(raw).hexdigest()


def measure(masks,skew):
    previous=[0]*24
    total=covered=windows=candidates=overlap=0
    for row in masks:
        for layer,mask in enumerate(map(lambda s:int(s,16),row)):
            shared=mask&previous[layer]
            overlap+=shared.bit_count()
            previous[layer]=mask
            # Compute disjoint runs directly from the bit representation.
            while mask:
                start=(mask & -mask).bit_length()-1
                end=start
                while mask & (1<<end):
                    mask ^= 1<<end
                    end+=1
                block=(1<<end)-(1<<start)
                length=STRIDE*(end-start)
                for offset in (skew,skew+352,skew+704):
                    head=(offset+STRIDE*start)%4096
                    count=(head+length+WINDOW-1)//WINDOW
                    windows+=count
                    total+=length
                    if block&shared==block:
                        candidates+=count
                        covered+=length
    assert 0<covered<=overlap*STRIDE*3<total
    assert 0<candidates<windows and total==64*1269043200
    return total,covered,windows,candidates


def main():
    cli=ArgumentParser(description=__doc__)
    cli.add_argument("--source",type=Path,required=True)
    cli.add_argument("--routes",type=Path,default=DEFAULT)
    cli.add_argument("--sanitize",action="store_true")
    args=cli.parse_args()
    masks,digest=inputs(args.routes)
    print("Route report SHA-256",digest)
    data="\n".join(" ".join(row) for row in masks)+"\n"
    source=args.source/"src/desktop"
    assert (source/"raw_recent.hpp").read_bytes()==(HERE/"raw_recent.hpp").read_bytes()
    base={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    base.update(LLMCPU_RAW_DEMAND="1",LLMCPU_PREFETCH="gguf")
    with TemporaryDirectory(prefix="recent-",dir=os.environ.get("TMPDIR")) as tmp:
        exe=Path(tmp)/"recent"
        flags=["-O1","-fsanitize=undefined","-fno-sanitize-recover=all"] if args.sanitize else ["-O2"]
        subprocess.run(["c++","-std=c++17","-Wall","-Wextra","-Werror",*flags,
                        "-I",source,"-isystem",args.source/".deps/llama.cpp/ggml/include",
                        HERE/"fixture.cpp","-o",exe],check=True)
        configs=[
            {},dict(LLMCPU_RAW_RECENT="0"),dict(LLMCPU_RAW_RECENT="1x"),
            dict(LLMCPU_RAW_RECENT="1",LLMCPU_STOCK="1"),
            dict(LLMCPU_RAW_RECENT="1",LLMCPU_RAW_DEMAND="0"),
            dict(LLMCPU_RAW_RECENT="1",LLMCPU_PREFETCH="pipeline"),
        ]
        configs.extend(dict(LLMCPU_RAW_RECENT="1",**{key:value}) for key,value in (
            ("LLMCPU_RAW_NEXT","issue"),("LLMCPU_RAW_READY","observe"),("LLMCPU_RAW_META","1"),
            ("LLMCPU_PACK_DIR","x"),("LLMCPU_MX_STRIP","32"),("LLMCPU_RAW_TEAM","1")))
        for config in configs:
            subprocess.run([exe,"0","0"],env=base|config,check=True)
        print("Disabled combinations",len(configs))
        for skew in (0,32,2048,4095):
            expected=measure(masks,skew)
            total,covered,windows,candidates=expected
            for mode,flag in ((1,"observe"),(2,"1")):
                env=base|dict(LLMCPU_RAW_RECENT=flag)
                received=subprocess.check_output([exe,str(mode),str(skew)],input=data,env=env,text=True)
                skipped=candidates if mode==2 else 0
                assert tuple(map(int,received.split()))==(*expected,windows-skipped,skipped)
            print(f"skew {skew} synthetic hot payload {covered}/{total}, windows {candidates}/{windows}")
        print("PASS", "UBSan" if args.sanitize else "optimized", "historical masks with simulated residency")


if __name__=="__main__":
    main()
