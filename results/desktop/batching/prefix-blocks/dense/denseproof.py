"""Use the existing independent one-slot auditor for dense prefix score and timing records."""
from hashlib import sha256
from pathlib import Path
import argparse
import json
import runpy

D = Path(__file__).resolve().parent
DENSE = ("qwen2.5-1.5b", "qwen3-4b")


def auditor():
    pins=json.loads((D/"proof.json").read_text())
    for name,wanted in pins.items():
        if sha256((D/name).read_bytes()).hexdigest()!=wanted:
            raise ValueError("Changed replay input "+name)
    return runpy.run_path(str(D/"proof.py"))


def records(paths,server):
    a=auditor()
    rows=a["read_all"](paths,server=server)
    for d in rows.values():
        a["need"](d["meta"]["weights"]=="mapped","Wrong layout for isolated trial")
    return rows


def bind(v, path, name, server):
    bind_bytes(v,path.read_bytes(),name,server)


def bind_bytes(v, raw, name, server):
    pair,=auditor()["from_bytes"]([raw],server=server).items()
    cert, doc=pair
    m=doc["meta"]
    v.need(m["weights"]=="mapped" and name in DENSE and name==m["model"] and doc["scores"] and m["scenario"]=="directory" and
           m["steps"]==8 and not m["avx2"] and m["documents_sha256"]==v.DOCS,"Wrong dense raw certificate")
    rows=doc["rounds"][0]["fresh"]["rows"]
    v.need([r["name"] for r in rows]==v.PEOPLE,"Wrong directory")
    v.RAW_COUNTS[name]=[len(r["ids"]) for r in rows]
    v.RAW_CERTS[name]=cert


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-sha",required=True)
    p.add_argument("reports",type=Path,nargs="+")
    a=p.parse_args()
    for key,d in records(a.reports,a.server_sha).items():
        m=d["meta"]
        shape=m["model"],m["scenario"],"AVX2" if m["avx2"] else "AVX-512 VNNI"
        if d["scores"]:
            g=d["rounds"][0]
            reused=g["blocks"]["rows"]
            auto=g["automatic"]["rows"]
            changed=sum(x["scores"]!=y["scores"] for x,y in zip(reused,auto,strict=True))
            scores=len(reused)*m["steps"]*(49155 if m["model"]=="granite-moe" else 151936)
            print(key,*shape,scores,"FP32 scores per arm,",sum(x["cache_n"] for x in reused),
                  "reused tokens,",changed,"automatic rows with different scores")
        else:
            from statistics import median
            ratios=[g["fresh"]["wall_s"]/g["blocks"]["wall_s"] for g in d["rounds"]]
            print(key,*shape,len(ratios),"paired rounds,",median(ratios),"median queue ratio,",
                  sum(r>1 for r in ratios),"wins")


if __name__=="__main__":
    main()
