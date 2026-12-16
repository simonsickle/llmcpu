"""Compare Qwen3 long document chat through the preset, manual switches and AVX2 fallback."""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import json
import os
import sys
import subprocess as sp

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"results/desktop/kv-wide/four/build.json").is_file())
BASE=ROOT/"results/desktop/kv-wide"
CHAT=BASE/"long/chat"
if not (CHAT/"live.py").is_file():
    CHAT=ROOT/"local-runs/slot94/chat"
sys.path.insert(0,str(CHAT))
import live
from live import need,digest

need(digest(CHAT/"live.py")=="2256a524570933bbb00c8d59e7df205c3678fced1f145d8ad7af7db994d56c75","Chat controller")
SERVER="8383f25f9b47b1ded691b721e4ecd07ca05c06e80f20e6ab80dad12417f7a90b"
TUNED={"scripts/local.py":"6f3d93c1c261ee2f0290b93dffcd8e114e495d982a2bdabf5333aea9e42e53f1",
       "scripts/batch_prompts.py":"ac0f9da6433589d0b0834e92e742fb64d113d6a10d15cf05692f2e4326a25db1"}
MESSAGE="qwen3-0.6b Paired attention used AVX-512, prefetch, extended range."
FALLBACK="qwen3-0.6b Paired attention stayed off. It needs AVX-512 VNNI, a compatible FP16 cache, one to four workers and more than 2,048 visible keys."
RESTRICT=dict(LLMCPU_AVX512="0",LLMCPU_VNNI="0")


def identity():
    record=live.pins()
    need(json.loads((BASE/"four/build.json").read_bytes())["binary"]==SERVER,"Different parent")
    return dict(scripts=record["scripts"]|TUNED,document=live.DOCUMENT_SHA,server=SERVER,
                driver=digest(Path(__file__)),model=live.MODEL_SHA,chat=record["driver"])


def inspect(source,model):
    pins=identity()
    for k,h in (pins["scripts"]|{live.DOCUMENT:live.DOCUMENT_SHA,live.SERVER:SERVER}).items():
        need(digest(source/k)==h,k)
    need(not (source/"build/desktop/bin/llama-server").exists(),"Ambiguous launcher")
    if model:
        need(digest(source/live.MODEL)==live.MODEL_SHA,"Model bytes")
    return pins


def run(source,avx2,tuned):
    env=dict(PATH=os.environ["PATH"],TMPDIR=os.environ["TMPDIR"],LC_ALL="C.UTF-8",
             OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",LLMCPU_REPORT_COMMAND="1")
    switches=RESTRICT if avx2 else {}
    args=live.ARGS+(["--tuned-ops"] if tuned else [])
    call=sp.run([sys.executable,"-B",*args],env=env|switches,cwd=source,
                capture_output=True,timeout=480)
    need(call.returncode==0,"Launcher error "+call.stderr.decode(errors="replace")[-1200:])
    lines=call.stderr.decode().splitlines()
    row,=[json.loads(x.removeprefix("LLMCPU_RESULT ")) for x in lines if x.startswith("LLMCPU_RESULT ")]
    status=[x for x in lines if x.startswith("qwen3-0.6b Paired attention ")]
    chat=row["chat"]
    need(call.stdout==(chat["text"]+"\n").encode(),"Visible bytes")
    t=chat["timings"]
    if avx2:
        need(not any("AVX-512" in x or "VNNI" in x for x in row["evidence"]),"Unexpected SIMD path")
    return dict(argv=args,switches=switches,status=status,batch=row["batch"],weights=row["weights"],
                markers=[x for x in row["evidence"] if x.startswith("llmcpu paired KV")],
                prompt=t["prompt_n"],cached=t.get("cache_n",0),predicted=t["predicted_n"],
                answer=chat["text"],finish=chat["finish"],stdout_sha256=sha256(call.stdout).hexdigest())


def answer(item):
    return {k:v for k,v in item.items() if k not in ("status","argv","switches","markers")}


def audit(doc,ref):
    need(doc["inputs"]==identity(),"Input pins")
    avx2=doc["avx2"]
    need(type(avx2) is bool,"AVX2 state")
    a,b=doc["requests"]
    need(a["argv"]==live.ARGS and b["argv"]==live.ARGS+["--tuned-ops"],"Command")
    need(a["switches"]==b["switches"]==(RESTRICT if avx2 else {}),"Runtime environment")
    need(a["status"]==a["markers"]==[] and b["markers"]==([] if avx2 else live.MARKERS),"Dispatch")
    need(b["status"]==[FALLBACK if avx2 else MESSAGE],"Status")
    need(a["weights"]=="mapped" and a["cached"]==0 and 4096<a["prompt"]<=8160 and
         1<a["predicted"]<=32 and a["finish"] in ("stop","length"),"Context")
    need(a["answer"].strip() and a["stdout_sha256"]==sha256((a["answer"]+"\n").encode()).hexdigest(),
         "Answer checksum")
    need(answer(a)==answer(b),"Changed answer")
    if ref:
        original=json.loads(ref)
        live.audit(original)
        need(sha256(ref).hexdigest()==doc["reference"] and not avx2 and
             answer(original["turns"][1])==answer(b),"Different manual result")
    else:
        need(avx2 and doc["reference"] is None,"Missing automatic comparison")


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("run","audit","preflight"))
    p.add_argument("--source",type=Path)
    p.add_argument("--reference",type=Path)
    p.add_argument("--avx2",action="store_true")
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.action=="preflight":
        print("PASS launcher",inspect(args.source,False)["server"])
        return
    ref=args.reference.read_bytes() if args.reference else None
    need(bool(ref)!=args.avx2,"Automatic check requires the original reference")
    if ref:
        live.audit(json.loads(ref))
    if args.action=="audit":
        doc=json.loads(args.out.read_bytes())
        need(doc["avx2"]==args.avx2,"Mode")
        audit(doc,ref)
    else:
        need(os.sched_getaffinity(0)=={0,2,4},"CPU affinity")
        rejected=args.out.with_suffix(".rejected.json")
        need(not any(p.exists() or p.is_symlink() for p in [args.out,rejected]),"Fresh output required")
        source=args.source.resolve()
        doc=dict(inputs=inspect(source,True),avx2=args.avx2,requests=[],
                 reference=sha256(ref).hexdigest() if ref else None)
        try:
            for tuned in (False,True):
                doc["requests"].append(run(source,args.avx2,tuned))
            audit(doc,ref)
            need(inspect(source,False)==doc["inputs"],"Changed source")
        except Exception:
            with rejected.open("x") as f:
                json.dump(doc,f,indent=2)
            raise
        with args.out.open("x") as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write("\n")
    for row in doc["requests"]:
        print(row["prompt"],row["predicted"],row["markers"],repr(row["answer"]))
    print("PASS",digest(args.out))


if __name__=="__main__":
    main()
