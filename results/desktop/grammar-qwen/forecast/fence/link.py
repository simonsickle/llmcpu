"""Link the fenced JSON proposal using the already checked four-file schema variant recipe."""
from pathlib import Path
from argparse import ArgumentParser
import json, sys

HERE=Path(__file__).resolve().parent
D=next(root/"results/desktop" for root in HERE.parents if (root/"results/desktop/grammar-qwen/forecast").is_dir())
sys.path.insert(0,str(D/"avx512/prompt-attention/variants"))
import variants as v


def verify(p):
    old=json.loads((D/"avx512/prompt-attention/variants/schema108.json").read_bytes())
    v.verify(old)
    record=json.loads(p.read_bytes())
    v.need(record["candidate"]=="schema111" and p.read_bytes()==v.encode(record),"Manifest")
    v.verify(record)
    altered=record["changed"]
    first=old["changed"]
    v.need(set(altered)==set(first) and {k for k,h in first.items() if altered[k]!=h}=={"src/desktop/row_forecast.hpp"},
           "Only the source prefix matcher may differ")
    for k in v.CHANGES["schema111"][v.COMMON]:
        a,b=old["objects"][k],record["objects"][k]
        v.need(a["command"]==[s.replace("/schema111/","/schema108/") for s in b["command"]],"Compiler options")
    v.need(record["products"][v.SERVER]!=old["products"][v.SERVER],"Same binary")
    print("PASS isolated JSON prefix matcher",record["products"][v.SERVER])


if __name__=="__main__":
    cli=ArgumentParser()
    cli.add_argument("manifest",type=Path)
    cli.add_argument("--create",action="store_true")
    args=cli.parse_args()
    for table in (v.CHANGES,v.GENERATED,v.MARKERS):
        table["schema111"]=table["schema108"]
    if args.create:
        v.create("schema111",Path("/dev/shm/schema111/src"),args.manifest)
    verify(args.manifest)
