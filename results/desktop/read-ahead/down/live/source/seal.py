"""Check the exact baseline sources and small sample records. Never opens weights."""
from pathlib import Path
from hashlib import sha256
import argparse,json,subprocess as sp

HERE=Path(__file__).resolve().parent
SCRIPTS=("bench_gguf_reads","bench_reads","bench_desktop","check_desktop","local","weight_cache",
         "cpu_cache","prefix_cache","fetch_desktop","prepare_dense","prepare_palette","prepare_projection",
         "prepare_screen")
SAMPLES=("oss-full","oss-active","oss-repeat-tiny","oss-repeat-short","oss-repeat-code")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    base=json.loads((HERE/"candidate.json").read_bytes())["base"]
    names=sorted([f"scripts/{name}.py" for name in SCRIPTS]+
                 [f"results/desktop/read-ahead/{name}.json" for name in SAMPLES]+
                 ["tests/desktop_logits.cpp","src/desktop/raw_lookahead.hpp"])
    tags="".join(base+":"+p+"\n" for p in names)
    data=sp.check_output(["git","cat-file","--batch"],input=tags.encode())
    pins={}
    for p in names:
        head,data=data.split(b"\n",1)
        _,kind,n=head.split()
        body=data[:int(n)]
        if kind!=b"blob" or data[int(n):int(n)+1]!=b"\n":raise ValueError(head)
        pins[p]=sha256(body).hexdigest()
        data=data[int(n)+1:]
    if data:raise ValueError("Unexpected git output")
    path=HERE/"sources.json"
    if args.write:path.write_text(json.dumps(pins,indent=2)+"\n")
    if json.loads(path.read_bytes())!=pins:raise ValueError("Historical inputs drifted")
    print("Verified",len(pins),"baseline inputs against",base)


if __name__=="__main__":main()
