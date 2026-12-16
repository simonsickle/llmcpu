"""Match linked Q4_K AVX2, AVX-VNNI and AVX-512VL code, constants and dispatch edges."""
from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import re
from struct import pack
import subprocess as sp

PREFIX="llmcpu_q4m_"
# Byte counts and SHA-256 of the Linux assembly with PC-relative fields
# zeroed. The independent checks below resolve each field before masking.
CODE={
    "prepare":(202,"26c4e568eca4957d8cc2011bee2d39d4f7522647a3ce549e9be9aeaeb88c4a37"),
    "avx2_2":(823,"bcffa0c002d035cb9944c63eeb06d074fc2d1288022a5eab549bc42c41aa5455"),
    "avx2_3":(1125,"d343d6e357aaed884329216320ca92c0f25e2f7f9e6fc9a1a393950d866a75c2"),
    "avx2_4":(1311,"600d1bc73dfe65db1ef571071f8784874ad2c6514006bfbffe2c28ec46566d23"),
    "vnni_2":(795,"f0fe0f646facde5867a2aab98d985988cd2944996871ae66291811159852da41"),
    "vnni_3":(1020,"9e41c9432ac161e4d7f56dd3d2d1a2f170a6e2fe6840c39fbebe93e72e3b3c69"),
    "vnni_4":(1171,"f994fe065ce63dbf914187e498b618d2dfd0b86fbcdfd0f75ea6556016eae5e7"),
    "vnni_2_vl":(775,"f2f88daa40ae73315ca0bdf63b3dba21075f2ae2b72c40804bbbb60196d1d162"),
    "vnni_3_vl":(1041,"200fedf69636e07d4a2617c988b1e81044a0bfcd75459ad4fb123ac4f4e4f916"),
    "vnni_4_vl":(1199,"a41645b3be74567bd7ba68912e55ddff61acb87a8f9a581093423a0a53ed8c2a"),
}
NAMES=tuple(PREFIX+k for k in CODE)
MAIN=tuple(k for k in NAMES if not k.endswith("_vl"))
VL=tuple(k for k in NAMES if k.endswith("_vl"))


def need(value,message):
    if not value:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def constants(columns):
    if not columns:
        return []
    # In instruction order: nibbles, header shifts, masks, eight
    # scale shuffles, minimum indices and one sign mask per pair.
    neg=pack("<I",0x80000000)*8
    tables=[bytes([15])*32,pack("<4I",0,2,0,2),pack("<4I",32,0,32,4),
            pack("<4I",0x3f3f3f3f,0x30303030,0x3f3f3f3f,0x30303030)]
    tables.extend(pack("<H",0x8000+i)*16 for i in range(8))
    tables.extend([b"".join(bytes([i,255]) for i in range(8,16))*2,neg])
    if columns>2:
        tables.append(neg[:16] if columns==3 else neg)
    return tables


def expected(objects,linked):
    result={}
    for suffix,(size,sha) in CODE.items():
        n=0 if suffix=="prepare" else int(suffix.split("_")[1])
        data=constants(n)
        dots={2:12,3:21,4:28}[n] if suffix.startswith("vnni") else 0
        result[PREFIX+suffix]=dict(size=size,sha256=sha,table_reads=len(data),
                                    tables_sha256=digest(b"".join(data)),dots=dots)
    return dict(objects=list(objects),linked=list(linked),functions=result)


def functions(path,names,linked):
    def dump(*args):
        return sp.check_output(["objdump",*args,path],text=True).splitlines()
    raw=path.read_bytes()
    need(raw[:6]==b"\x7fELF\x02\x01" and raw[18:20]==b"\x3e\0" and
         int.from_bytes(raw[16:18],"little") in ((2,3) if linked else (1,)),"ELF type")
    row,=[s.split() for s in dump("-h") if " .rodata " in s]
    size,vma,_,offset=(int(x,16) for x in row[2:6])
    data=raw[offset:offset+size]
    relocs={}
    if not linked:
        for line in dump("-r","-j",".text"):
            if re.match("^[a-f0-9]+ ",line):
                pos,kind,target=line.split()
                relocs[int(pos,16)]=(kind,re.sub("-0x0+","-0x",target))
    syms={}
    for line in sp.check_output(["nm","-S","--defined-only",path],text=True).splitlines():
        fields=line.split()
        if len(fields)==4 and (fields[3].startswith(PREFIX) or fields[3]=="llmcpu_use_vl"):
            addr,length,_,symbol=fields
            need(symbol not in syms,"Duplicate symbol")
            syms[symbol]=(int(addr,16),int(length,16))
    need({k for k in syms if k.startswith(PREFIX)}==set(names),"Missing or unexpected Q4_K batch entries")
    if linked:
        need(syms["llmcpu_use_vl"][1]==1,"VL selector")
    reference=expected([],[])["functions"]
    for name in names:
        start,length=syms[name]
        code=bytearray()
        tables=[]
        used=set()
        dots=0
        thunk=name.startswith(PREFIX+"vnni_") and not name.endswith("_vl")
        for line in dump("-dw","-Mintel","--disassemble="+name):
            if not re.match(r"\s*[a-f0-9]+:\t",line):
                continue
            loc,hexes,op=line.split("\t")
            address=int(loc[:-1],16)
            need(address==start+len(code),"Discontinuous code")
            chunk=bytearray.fromhex(hexes)
            if "vpdpwssd" in op:
                dots+=1
                need(chunk[0]==(0x62 if name.endswith("_vl") else 0xc4),"Unexpected VNNI encoding")
            if thunk and len(code) in (0,7):
                # cmp byte ptr [rip+llmcpu_use_vl],0; jne <matching VL entry>
                guard=not code
                target="llmcpu_use_vl" if guard else name+"_vl"
                pos=address+2
                if linked:
                    dest=address+len(chunk)+int.from_bytes(chunk[2:6],"little",signed=True)
                    need(dest==syms[target][0],"Wrong VNNI target")
                else:
                    record=("R_X86_64_PC32",target+"-0x5") if guard else ("R_X86_64_PLT32",target+"-0x4")
                    need(relocs.get(pos)==record and chunk[2:6]==bytes(4),"Unexpected VL relocation")
                chunk[2:6]=bytes(4)
                used.add(pos)
            elif "[rip" in op:
                count=32 if "YMMWORD PTR" in op else 16 if "XMMWORD PTR" in op else 0
                pos=address+len(chunk)-4
                if linked:
                    target=pos+4+int.from_bytes(chunk[-4:],"little",signed=True)-vma
                else:
                    kind,ref=relocs.get(pos,("",""))
                    need(kind=="R_X86_64_PC32" and re.fullmatch(r"\.rodata[+-]0x[0-9a-f]+",ref) and chunk[-4:]==bytes(4),
                         "Unknown table reference")
                    target=int(ref[7:],16)+4
                need(count and 0<=target<=len(data)-count,"Table bounds")
                tables.append(data[target:target+count])
                chunk[-4:]=bytes(4)
                used.add(pos)
            code.extend(chunk)
        if not linked:
            need(used=={p for p in relocs if start<=p<start+length},"Unchecked relocation")
        record=dict(size=len(code),sha256=digest(code),table_reads=len(tables),
                    tables_sha256=digest(b"".join(tables)),dots=dots)
        need(length==len(code) and record==reference[name],"Kernel or table mismatch "+name)
    return digest(raw)


def verify(main,vl,checker,server):
    objects=[functions(main,MAIN,False),functions(vl,VL,False)]
    linked=[functions(p,NAMES,True) for p in (checker,server)]
    return expected(objects,linked)


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    for key in ("main","vl","checker","server"):
        parser.add_argument("--"+key,type=Path,required=True)
    print(json.dumps(verify(**vars(parser.parse_args())),sort_keys=True,indent=2))
