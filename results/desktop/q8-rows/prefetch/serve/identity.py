"""Match ELF x8 decode functions to the pinned Q8_0 screen, including constants."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import pack, unpack_from
import subprocess as sp
from tempfile import TemporaryDirectory

SCREEN=Path("results/desktop/q8-rows/prefetch")
BASE="llmcpu_rows8_1"
WINNERS=(BASE+"_t0_8",BASE+"_t1_16")
CONTROL=BASE+"_unroll"


def need(ok,where):
    if not ok:
        raise ValueError(where)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def published():
    for p in (*Path(__file__).resolve().parents,Path.cwd()):
        folder=p/SCREEN
        if (folder/"receipt.json").is_file():
            need(digest(folder/"receipt.json")=="68925a0a892802e8db2c786381b9313c24b685df297b45c8d8a34166a327ea5d",
                 "screen receipt")
            return folder,json.loads((folder/"receipt.json").read_bytes())["products"]
    raise ValueError("Missing "+str(SCREEN))


def cmd(*args):
    return sp.check_output(args,text=True)


def control(path,name,start,body):
    # Delete the eight hints from the screened function and adjust the
    # single loop back edge to keep its target at the first block.
    listing=cmd("objdump","-dw","-Mintel","--disassemble="+name,path)
    hints=[]
    branches=[]
    for line in listing.splitlines():
        fields=line.split("\t")
        if len(fields)!=3 or not fields[0].strip().endswith(":"):
            continue
        offset=int(fields[0].strip()[:-1],16)-start
        if fields[2].startswith("prefetcht"):
            hints.append((offset,len(bytes.fromhex(fields[1]))))
        if fields[2].startswith("jne "):
            branches.append(offset)
    need(len(hints)==8 and len(branches)==1,"paired loop shape")
    branch=branches[0]
    delta=unpack_from("<i",body,branch+2)[0]
    need(body[branch:branch+2]==b"\x0f\x85" and branch+6+delta==hints[0][0] and
         hints[-1][0]<branch,"loop target")
    out=bytearray(body)
    out[branch+2:branch+6]=pack("<i",delta+sum(size for _,size in hints))
    for offset,size in reversed(hints):
        del out[offset:offset+size]
    return bytes(out)


def extract(path,*,linked=False,screen=False):
    sections=cmd("readelf","-WS",path)
    def section(name):
        rows=re.findall(r"\]\s+\."+name+r"\s+PROGBITS\s+(\w+)\s+(\w+)\s+(\w+)",sections)
        need(len(rows)==1,"ELF section "+name)
        return tuple(int(x,16) for x in rows[0])
    va,offset,size=section("text")
    rva,roff,rsize=section("rodata")
    symbols=cmd("nm","-S","--defined-only",path)
    reloc=[] if linked else [line.split() for line in cmd("objdump","-r","-j",".text",path).splitlines()
                             if re.match(r"^[0-9a-f]+\s+R_",line)]
    result={}
    for name in (BASE,*WINNERS)+(() if screen else (CONTROL,)):
        match=re.findall(r"^([0-9a-f]+) ([0-9a-f]+) T "+name+r"$",symbols,re.M)
        need(len(match)==1,"missing or duplicate "+name)
        start,length=(int(n,16) for n in match[0])
        need(va<=start<start+length<=va+size,"function bounds")
        # Each RIP displacement is the last four bytes of its load.
        # Verify its exact target before normalizing a linked address.
        expected={0x2c:pack("<I",0x4b400000),0x36:b"\x80"*4,
                  length-0x73:pack("<8Q",0,2,4,6,1,3,5,7)}
        refs={}
        for addr,kind,value in reloc:
            pos=int(addr,16)-start
            if 0<=pos<length:
                need(kind=="R_X86_64_PC32" and value.startswith(".rodata") and pos not in refs,
                     "unexpected relocation")
                refs[pos]=int(value[7:],16)+4
        need(linked or refs.keys()==expected.keys(),"constant positions")
        with path.open("rb") as inp:
            inp.seek(offset+start-va)
            body=bytearray(inp.read(length))
            need(len(body)==length,"truncated function")
            for pos,data in expected.items():
                if linked:
                    source=start+pos+4+unpack_from("<i",body,pos)[0]-rva
                    body[pos:pos+4]=bytes(4)
                else:
                    source=refs[pos]
                    need(body[pos:pos+4]==bytes(4),"relocation placeholder")
                need(0<=source<=rsize-len(data),"constant bounds")
                inp.seek(roff+source)
                need(inp.read(len(data))==data,"wrong Q8_0 constant")
        result[name]=bytes(body)
        if screen and name in WINNERS:
            unrolled=control(path,name,start,body)
            need(result.setdefault(CONTROL,unrolled)==unrolled,"different hint-free loops")
    return result


def expected(object_sha,linked_sha):
    """Reconstruct the report without a compiler using recorded binary hashes."""
    _,pins=published()
    entries={
        BASE:(598,"8ce5e5a2e16b8d96fa51b541f47a2431c19e52a838612010e4d47e70e5be95d0"),
        WINNERS[0]:(1044,"f42905afdcbdcbad260433b276d74d9e14aa019bdd7fe166aa33d91e0ed3740a"),
        WINNERS[1]:(1044,"aa11fd9c9cd39bdb0253cceb20c045ac3f3b4c03eb5850be26946b6abe58e080"),
        CONTROL:(979,"979327d2809b60a419f46704073539c22ae505aa88518b61237e0915ceb0b0d7"),
    }
    return dict(reference=pins["variants.o"],object=object_sha,linked=list(linked_sha),
                functions={name:dict(size=size,sha256=h) for name,(size,h) in entries.items()})


def compare(reference,product,binaries):
    _,pins=published()
    need(digest(reference)==pins["variants.o"],"screen object digest")
    screened=extract(reference,screen=True)
    need(extract(product)==screened,"integrated kernel mismatch")
    for path in binaries:
        need(extract(path,linked=True)==screened,"linked kernel mismatch "+path.name)
    report=expected(digest(product),map(digest,binaries))
    for name,raw in screened.items():
        need(report["functions"][name]==dict(size=len(raw),sha256=sha256(raw).hexdigest()),"screened digest")
    return report


def verify(tree,object_path,*binaries):
    folder,pins=published()
    helper=folder/"generate.py"
    need(digest(helper)=="0de09dfe43e7fc4ba6e112b9740b1017ff91c61eacb48a0780630256b10bc9c9","screen generator")
    with TemporaryDirectory() as tmp:
        source=Path(tmp)/"variants.S"
        obj=Path(tmp)/"variants.o"
        sp.run(["python3","-BS",helper,"--root",tree,"--out",source],check=True)
        need(digest(source)==pins["variants.S"],"screen assembly")
        sp.run(["cc","-c",source,"-o",obj],check=True)
        return compare(obj,object_path,binaries)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    choice=parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--root",type=Path,help="unpatched source tree for the original screen")
    choice.add_argument("--reference",type=Path,help="already built screen variants.o")
    parser.add_argument("--object",type=Path,required=True,help="integrated kquants_vl.S.o")
    parser.add_argument("--binary",type=Path,action="append",default=[],help="unstripped ELF executable")
    args=parser.parse_args()
    result=compare(args.reference,args.object,args.binary) if args.reference else verify(args.root,args.object,*args.binary)
    print(json.dumps(result,indent=2,sort_keys=True))
