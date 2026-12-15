"""Extract and validate the two MXFP4 entry points in the Zig x86-64 COFF objects."""
from pathlib import Path
import argparse
import json
import struct
from patches import digest, require

TARGETS = ("llmcpu_mxvbmi_1","llmcpu_mxvbmi_2")
BASE = "kquants.obj"
WIDE = "kquants_vl.obj"


def inspect(data):
    machine,n,_,sym,ns,opt,_=struct.unpack_from("<HHIIIHH",data)
    require(machine==0x8664 and opt==0 and 4<=n<=64,"AMD64 COFF header")
    strings=sym+ns*18
    require(20+40*n<=sym<strings<len(data)-3,"Invalid symbol table")
    sections={}
    for i in range(n):
        label,_,_,size,start,rel,_,count,_,_=struct.unpack_from("<8sIIIIIIHHI",data,20+i*40)
        name=label.rstrip(b"\0").decode("ascii")
        require(start+size<=len(data) and rel+10*count<=len(data) and name not in sections,"Section bounds")
        sections[name]=(i+1,data[start:start+size],rel,count)
    text_id,code,_,_=sections[".text"]
    symbols={}
    found={}
    i=0
    while i<ns:
        label,value,section,_,kind,aux=struct.unpack_from("<8sIhHBB",data,sym+i*18)
        if label[:4]==bytes(4):
            pos=strings+int.from_bytes(label[4:],"little")
            require(strings+4<=pos<len(data),"String table bounds")
            label=data[pos:data.index(b"\0",pos)]
        name=symbols[i]=label.rstrip(b"\0").decode("ascii")
        if section==text_id and kind==2 and name in TARGETS:
            require(value not in found,"Duplicate entry address")
            found[value]=name
        i+=1+aux
    require(i==ns,"Auxiliary symbol count")
    _,pdata,rel,count=sections[".pdata"]
    xdata=sections[".xdata"][1]
    require(len(pdata)%12==0 and count==len(pdata)//4,"COFF runtime functions")
    targets={}
    for i in range(0,len(pdata),12):
        a,b,u=struct.unpack_from("<III",pdata,i)
        if a not in found:
            continue
        name=found[a]
        require(name not in targets and a<b<=len(code) and u+4<=len(xdata),"Function record")
        end=u+4+2*xdata[u+2]
        require(end<=len(xdata),"Truncated unwind record")
        row=xdata[u:end]
        relocations=[]
        for j in range(3):
            addr,target,typ=struct.unpack_from("<IIH",data,rel+10*(i//4+j))
            relocations.append([addr-i,symbols[target],typ])
        targets[name]=dict(code_sha256=digest(code[a:b]),start=a,end=b,unwind_offset=u,
                           pdata=pdata[i:i+12].hex(),relocations=relocations,unwind=row.hex(),
                           prologue=code[a:a+row[1]].hex(),epilogue=code[b-(4 if name==TARGETS[0] else 11):b].hex())
    require(sorted(found.values())==sorted(targets),"Missing Win64 function table entry")
    return dict(machine=machine,sections=n,object_sha256=digest(data),object_bytes=len(data),
                code_bytes=len(code),function_count=len(pdata)//12,targets=targets)


def validate(records):
    require(set(records)=={BASE,WIDE},"Expected two Windows assembly objects")
    for rec in records.values():
        require(rec["machine"]==0x8664 and rec["sections"]>=4 and rec["function_count"]>0
                and rec["object_bytes"]>rec["code_bytes"]>0,"Windows object metadata")
        require(len(bytes.fromhex(rec["object_sha256"]))==32,"Missing object hash")
    require(not records[BASE]["targets"] and set(records[WIDE]["targets"])==set(TARGETS),"ISA object placement")
    previous_end=0
    for i,name in enumerate(TARGETS):
        entry=records[WIDE]["targets"][name]
        a,b,u=struct.unpack("<III",bytes.fromhex(entry["pdata"]))
        require((a,b,u)==(entry["start"],entry["end"],entry["unwind_offset"]) and
                previous_end<=a<b<=records[WIDE]["code_bytes"] and u%4==0,"Wrong .pdata range")
        previous_end=b
        require(entry["relocations"]==[[0,".text",3],[4,".text",3],[8,".xdata",3]],"Wrong .pdata relocations")
        require(len(bytes.fromhex(entry["code_sha256"]))==32,"Missing function hash")
        prologue=bytes.fromhex(entry["prologue"])
        # mov r10,[rsp+40] takes the 64-bit fifth argument before any stack allocation.
        require(prologue[:5]==bytes.fromhex("4c8b542428"),"Row stride argument")
        row=bytes.fromhex(entry["unwind"])
        require(row[0]==1 and row[1]==len(prologue) and row[3]==0 and len(row)==4+2*row[2],"Win64 prologue")
        if i==0:
            require(len(prologue)==5 and len(row)==4 and entry["epilogue"]=="c5f877c3","Single input stack")
        else:
            require(prologue[5:12]==bytes.fromhex("4881eca8000000") and
                    entry["epilogue"]=="c5f8774881c4a8000000c3","Paired stack allocation or release")
            require(len(row)==48 and row[-4:]==bytes.fromhex("0c011500"),"Expected 168 stack bytes")
            # UWOP_SAVE_XMM128 occupies two unwind slots. The displacement is in 16-byte units.
            for j,pc in enumerate((77,68,59,53,47,41,35,29,23,17)):
                reg=15-j
                require(struct.unpack_from("<BBH",row,4+4*j)==(pc,reg*16+8,reg-6),
                        f"Unwind save for XMM{reg}")


def scan(folder):
    result={name:inspect((folder/name).read_bytes()) for name in (BASE,WIDE)}
    validate(result)
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    args=p.parse_args()
    print(json.dumps(scan(args.folder),indent=2,sort_keys=True))
