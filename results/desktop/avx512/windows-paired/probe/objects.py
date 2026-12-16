"""Read-only audit of the freestanding Windows object and optional GNU objcopy result."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

NAMES = {"llmcpu_kv512_"+op+hint for op in ("scores","values") for hint in ("","_hint")}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def part(data, at, size):
    need(0 <= at <= len(data)-size, "Truncated section or table")
    return data[at:at+size]


def string(table, at):
    end = table.index(b"\0",at)
    return table[at:end].decode("ascii")


def coff(data):
    machine,nsect,_,offset,count,optional,flags = struct.unpack_from("<HHIIIHH",data)
    need(machine==0x8664 and not optional and not flags&2 and count>0,"Expected AMD64 COFF object")
    table = part(data,offset,18*count)
    start = offset+len(table)
    strings = part(data,start,struct.unpack_from("<I",data,start)[0])
    code, section, referenced = None,None,set()
    for i in range(nsect):
        name,_,_,size,at,rel,_,nrel,_,attr = struct.unpack_from("<8sIIIIIIHHI",data,20+40*i)
        name = name.rstrip(b"\0")
        need(nrel<0xffff,"Unsupported relocation overflow")
        if name==b".text":
            need(code is None and size and attr&0x20000000 and not nrel,"Need one relocation-free .text")
            code,section = part(data,at,size),i+1
        else:
            need(not (size and attr&0x20000000),"Additional executable section")
        for j in range(nrel):
            _,symbol,_ = struct.unpack_from("<IIH",data,rel+10*j)
            need(symbol<count,"Malformed COFF relocation")
            referenced.add(symbol)
    need(code is not None,"Missing .text")
    symbols, markers, i = {},[],0
    while i<count:
        raw,value,idx,_,kind,aux = struct.unpack_from("<8sIhHBB",table,i*18)
        if kind in (2,105):
            name = (string(strings,struct.unpack_from("<I",raw,4)[0]) if raw[:4]==bytes(4)
                    else raw.rstrip(b"\0").decode("ascii"))
            if idx==0:
                need(name=="_fltused" and not value and i not in referenced and kind==2,
                     "External reference "+name)
                markers.append(name)
            elif idx==section:
                need(kind==2 and name in NAMES and name not in symbols and value<len(code),
                     "Unexpected code symbol "+name)
                symbols[name] = value
            else:
                need(name=="_fltused" and i not in referenced,"Unexpected exported datum "+name)
        i += 1+aux
    need(i==count and symbols.keys()==NAMES and len(set(symbols.values()))==4,"Wrong Windows entry points")
    return code,symbols,markers


def elf(data):
    need(data[:7]==b"\x7fELF\x02\x01\x01" and struct.unpack_from("<HH",data,16)==(1,62),
         "Expected relocatable little-endian ELF64 x86-64")
    offset = struct.unpack_from("<Q",data,40)[0]
    size,count,strings = struct.unpack_from("<HHH",data,58)
    need(size==64 and 0<strings<count,"Unexpected ELF section header")
    sections = [struct.unpack_from("<IIQQQQIIQQ",data,offset+size*i) for i in range(count)]
    def read(header):
        return part(data,header[4],header[5])
    names = read(sections[strings])
    executable = [i for i,h in enumerate(sections) if h[2]&4 and h[5]]
    need(len(executable)==1,"Expected one executable section")
    section = executable[0]
    body = sections[section]
    need(string(names,body[0])==".text" and body[1]==1 and body[3]==0,"Unexpected ELF text")
    code = read(body)
    symbols = {}
    for h in sections:
        need(not (h[1] in (4,9) and h[5]),"Unexpected ELF relocations")
        if h[1]!=2:
            continue
        need(h[9]==24,"Invalid symbol table")
        strings = read(sections[h[6]])
        for name,info,_,idx,value,_ in struct.iter_unpack("<IBBHQQ",read(h)):
            if info>>4:
                label = string(strings,name)
                need(info>>4==1 and idx==section and label in NAMES and label not in symbols,
                     "External or unexpected ELF symbol "+label)
                symbols[label] = value
    return code,symbols


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("windows",type=Path)
    cli.add_argument("linux",nargs="?",type=Path)
    args = cli.parse_args()
    obj = args.windows.read_bytes()
    code, entries, metadata = coff(obj)
    report = dict(coff_sha256=sha256(obj).hexdigest(),bytes=len(code),text_sha256=sha256(code).hexdigest(),
                  offsets=entries,metadata=metadata,imports=[],text_relocations=0)
    if args.linux:
        linked = args.linux.read_bytes()
        need(elf(linked)==(code,entries),"Changed instructions or entry points")
        report["elf_sha256"] = sha256(linked).hexdigest()
    print(json.dumps(report,sort_keys=True))


if __name__=="__main__":
    main()
