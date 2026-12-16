"""Make count-only fixtures from the public GPT-OSS route trace. No weight file."""
import hashlib
import json
import sys
from pathlib import Path

KEY="5dc326fd0eae39c67e59acdfbc8c1516b076d5332b51b5dcf285ab14b2732ad4"


def need(ok):
    if not ok:raise ValueError("Unexpected route history")


def main():
    need(len(sys.argv)==2)
    data=Path(sys.argv[1]).read_bytes()
    need(hashlib.sha256(data).hexdigest()==KEY)
    d=json.loads(data)
    need([d[k] for k in ("layers","experts","top_k","steps","quant","verify_width")]==[24,32,4,64,"MXFP4",1])
    need(len(d["prefill"])==24 and len(d["masks"])==64)
    for i,row in enumerate(d["prefill"]):
        tokens=32 if i<23 else 1
        need(len(row)==32 and sum(row)==4*tokens and all(type(v) is int and 0<=v<=tokens for v in row))
        print(*row)
    for step in d["masks"]:
        need(len(step)==24)
        for bits in step:
            mask=int(bits,16)
            need(len(bits)==8 and mask.bit_count()==4)
            print(*[(mask>>i)&1 for i in range(32)])


if __name__=="__main__":main()
