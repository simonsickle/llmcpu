"""Verify this study's GGUF v3 directory. Access no tensor payloads or tokenizer content."""
from collections import Counter
from io import BytesIO
from math import prod
from pathlib import Path
import argparse
import json
import os
import stat
import struct

from protocol import HERE,PINNED,need,same,sha

# This range is specific to the archived ggml-org file. The header precedes
# 36 metadata entries. The descriptor table ends before alignment padding.
HEADER = struct.pack("<4sIQQ",b"GGUF",3,459,36)
START,SIZE = 12_980_357,27_906
DIGEST = "b58be75682846388be9ae970118514ae0a7962218f453a3efc91b0eb5f1d51db"
# ggml type ID, bytes per block of 32 weights.
TYPES = {"F32":(0,128),"Q8_0":(8,34),"MXFP4":(39,17)}


def read_directory(path,expected_bytes):
    with path.open("rb",buffering=0) as f:
        before = os.fstat(f.fileno())
        need(stat.S_ISREG(before.st_mode) and before.st_size==expected_bytes,"GGUF file size")
        need(f.read(len(HEADER))==HEADER,"GGUF header")
        f.seek(START)
        data = f.read(SIZE)
        after = os.fstat(f.fileno())
        need(before.st_mtime_ns==after.st_mtime_ns and before.st_ctime_ns==after.st_ctime_ns,"file changed")
    need(sha(data)==DIGEST,"GGUF tensor directory")
    return data


def unpack(data):
    need(len(data)==SIZE and sha(data)==DIGEST,"unexpected descriptor bytes")
    f = BytesIO(data)
    types = {v[0]:k for k,v in TYPES.items()}
    def num(n):
        return int.from_bytes(f.read(n),"little")
    rows = []
    for i in range(459):
        name = f.read(num(8)).decode("ascii")
        shape = [num(8) for _ in range(num(4))]
        dtype,offset = types[num(4)],num(8)
        if i<3:
            rows.append([name,dtype,shape,1])
        else:
            layer,index = divmod(i-3,19)
            need(name.startswith(f"blk.{layer}."),"unexpected layer order")
            row = ["blk.{layer}."+name.split(".",2)[2],dtype,shape,24]
            if not layer:
                rows.append(row)
            need(rows[3+index]==row,"nonuniform layer descriptors")
    need(f.tell()==SIZE,"trailing metadata")
    return rows


def reconstruct(rows):
    """Expand the 22 classes in GGUF order, restoring every name and byte offset."""
    need(len(rows)==22,"tensor class count")
    data, offset, routers = bytearray(),0,[]
    types,classes = Counter(),Counter()
    for i in range(459):
        layer,index = divmod(i-3,19)
        template,dtype,shape,n = rows[i if i<3 else 3+index]
        need(n==(1 if i<3 else 24) and dtype in TYPES and 1<=len(shape)<=3 and
             all(type(d) is int and 0<d<=201088 for d in shape),"tensor class")
        name = template.replace("{layer}",str(layer))
        b = name.encode("ascii")
        data += struct.pack("<Q",len(b))+b+struct.pack("<I",len(shape))
        data += struct.pack("<"+"Q"*len(shape),*shape)+struct.pack("<IQ",TYPES[dtype][0],offset)
        need(prod(shape)%32==0,"partial quantization block")
        offset += prod(shape)//32*TYPES[dtype][1]
        types[dtype] += 1
        if dtype=="F32" and len(shape)==2 and name.endswith(".weight"):
            need(shape==[2880,32] and name==f"blk.{layer}.ffn_gate_inp.weight","other FP32 projection")
            routers.append(name)
            classes["router_weights"] += 1
        elif dtype=="F32" and len(shape)==2:
            need(shape==[2880,32] and name.endswith("_exps.bias"),"other FP32 table")
            classes["expert_bias_tables"] += 1
        elif dtype=="F32":
            need(len(shape)==1,"other FP32 rank")
            classes["fp32_vectors"] += 1
        elif dtype=="Q8_0":
            classes["q8_matrices"] += 1
        else:
            classes["mxfp4_expert_weights"] += 1
    need(len(data)==SIZE and sha(data)==DIGEST,"directory recovery")
    return dict(classes=rows,routers=routers,by_type=dict(types),by_role=dict(classes),
                file_bytes=((START+SIZE+31)&-32)+offset)


def report(rows,routes):
    src = (routes/"database.json").read_bytes()
    need(sha(src)==PINNED["database.json"],"singleton control")
    control = json.loads(src)
    result = reconstruct(rows)
    need(result["file_bytes"]==control["model_bytes"],"reconstructed file extent")
    return dict(control_sha256=sha(src),model_sha256_from_control=control["model_sha256"],
                header_hex=HEADER.hex(),directory_start=START,directory_bytes=SIZE,
                directory_sha256=DIGEST,**result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--routes",type=Path,default=HERE.parent/"routes")
    p.add_argument("--model",type=Path)
    p.add_argument("--write",type=Path)
    p.add_argument("--record",type=Path,default=HERE/"inventory.json")
    args = p.parse_args()
    if args.model:
        model_bytes = json.loads((args.routes/"database.json").read_bytes())["model_bytes"]
        new = report(unpack(read_directory(args.model,model_bytes)),args.routes)
        if args.write:
            with args.write.open("x",encoding="utf-8") as out:
                for i,(k,v) in enumerate(new.items()):
                    out.write("{\n  " if not i else ",\n  ")
                    out.write(json.dumps(k)+": ")
                    if k in ("classes","routers"):
                        out.write("[\n    "+",\n    ".join(json.dumps(x) for x in v)+"\n  ]")
                    else:
                        out.write(json.dumps(v))
                out.write("\n}\n")
            args.record = args.write
    else:
        need(args.write is None,"recording requires the measured GGUF")
    old = json.loads(args.record.read_bytes())
    need(same(old,report(old["classes"],args.routes)) and (not args.model or same(old,new)),
         "inventory mismatch")
    print("PASS 459 descriptors, 27906 directory bytes,",old["by_role"])


if __name__=="__main__":
    main()
