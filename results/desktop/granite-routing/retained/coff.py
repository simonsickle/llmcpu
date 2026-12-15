"""Inspect the K=512 Windows object and its x64 unwind records. Never execute the object."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from struct import unpack_from


def need(condition,why):
    if not condition:
        raise ValueError(why)


def unwind(xdata,pdata,size):
    # One runtime entry spanning the only function, before COFF relocation.
    need(len(pdata)==12 and unpack_from("<III",pdata)==(0,size,0),"RUNTIME_FUNCTION")
    need(len(xdata)==48 and xdata[0]==1 and xdata[2:4]==bytes((22,0)),"UNWIND_INFO")
    prologue=xdata[1]
    previous=prologue+1
    saves={}
    for pos in range(4,44,4):
        at,op,slot=unpack_from("<BBH",xdata,pos)
        # UWOP_SAVE_XMM128. Slot offset is in 16-byte units.
        reg=op>>4
        need(0<at<previous and op&15==8 and 6<=reg<=15 and slot==reg-6,"XMM spill record")
        previous=at
        saves[f"xmm{reg}"]=slot*16
    # UWOP_ALLOC_LARGE with a scaled 16-bit allocation.
    at,op,units=unpack_from("<BBH",xdata,44)
    need(0<at<previous and op==1 and units*8==168 and len(saves)==10,"Stack or saved registers")
    return dict(prologue=prologue,frame_bytes=units*8,save_offsets=saves)


def inspect(data):
    arch,count,_,table,symbols,optional,_=unpack_from("<HHIIIHH",data)
    need(arch==0x8664 and count==6 and not optional and table+symbols*18+4<=len(data),"AMD64 COFF")
    sections={}
    for i in range(count):
        raw,_,_,size,offset,_,_,relocs,_,_=unpack_from("<8sIIIIIIHHI",data,20+i*40)
        name=raw.rstrip(b"\0").decode()
        need(name not in sections and offset+size<=table,"Section table")
        sections[name]=dict(index=i+1,bytes=size,offset=offset,relocations=relocs)
    need(set(sections)=={".text",".bss",".data",".rdata",".xdata",".pdata"},"Section set")
    public=[]
    index=0
    while index<symbols:
        name,value,section,_,storage,aux=unpack_from("<8sIhHBB",data,table+index*18)
        if storage==2:
            if name[:4]==bytes(4):
                start=table+symbols*18+int.from_bytes(name[4:],"little")
                name=data[start:data.index(b"\0",start)]
            need(section==sections[".text"]["index"] and value==0,"Expected code symbol")
            public.append(name.rstrip(b"\0").decode())
        index+=1+aux
    need(index==symbols and public==["llmcpu_q6_fixed512"],"Exported kernel")
    def payload(name):
        s=sections[name]
        return data[s["offset"]:s["offset"]+s["bytes"]]
    x,p=payload(".xdata"),payload(".pdata")
    need(sections[".pdata"]["relocations"]==3,"Procedure relocation count")
    return dict(sha256=sha256(data).hexdigest(),object_bytes=len(data),machine="AMD64",
                sections=sections,symbol_table=table,symbol_count=symbols,public=public,
                xdata=x.hex(),pdata=p.hex(),unwind=unwind(x,p,len(payload(".text"))))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("object",type=Path)
    args=parser.parse_args()
    print(json.dumps(inspect(args.object.read_bytes()),indent=2))


if __name__=="__main__":
    main()
