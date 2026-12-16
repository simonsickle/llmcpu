"""Check GPT-OSS expert reads, fixed-length token IDs and the CPU preset using two fresh CLIs."""
from argparse import ArgumentParser
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys

HERE = Path(__file__).resolve().parent
NAME = "gpt-oss-20b"
MODEL = "gpt-oss-20b-MXFP4.gguf"
MODEL_BYTES = 12_109_566_624
MODEL_SHA = "27cd6c432c7672cb812a92f611cf3ba7bbc35928262bb1e1253ff4ee6ae35901"
SERVER = "build/linux/bin/llama-server"
CPUS = [0,2,4]
PROMPT = "The capital of France is"
BASE = ["-BS","-X","utf8","scripts/local.py",NAME,PROMPT,"--bench","1","--steps","16",
        "--threads","3","--mask","0x15","--batch-threads","3","--batch-mask","0x15",
        "--ctx","1024","--ubatch-size","256"]
ENV = dict(LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",LLMCPU_REPORT_COMMAND="1")
DEMAND = dict(LLMCPU_RAW_DEMAND="1")
PROFILE = DEMAND | dict(LLMCPU_RAW_META="0",LLMCPU_RAW_NEXT="0")
MESSAGE = "gpt-oss-20b Expert reads used the current layer's selected projections."
ARMS = [(BASE+["--weights","stream-gguf"],ENV|DEMAND,[]),
        (BASE+["--tuned-ops"],ENV,[MESSAGE])]
EXPERT = 2880*2880//32*17*3
SINGLE = 24*4*EXPERT
EVENT = re.compile(r"llmcpu raw GGUF demand routes (\d+) projections (\d+) selected_bytes (\d+) "
                   r"hint_bytes (\d+) fallback (\d+)")
OPS = {"llmcpu Q8_0 rows AVX-512 VNNI","llmcpu MXFP4 rows AVX-512 VNNI",
       "llmcpu enabled GGUF expert streaming"}


def need(ok,msg):
    if not ok:
        raise ValueError(msg)


def digest(raw):
    return sha256(raw).hexdigest()


def hash_file(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def ledger(files):
    return "".join(h+"  "+k+"\n" for k,h in sorted(files.items())).encode()


def snapshot(src):
    need(not (src/"build/desktop/bin/llama-server").is_file(),"Ambiguous CPU server")
    need(os.access(src/SERVER,os.X_OK),"Missing Linux CPU server")
    files = [src/SERVER,src/"tests/test_desktop.py",*(src/"scripts").glob("*.py"),
             *(src/"src/desktop").glob("*")]
    return ledger({str(p.relative_to(src)):hash_file(p) for p in files if p.is_file()})


def identity(pins,server):
    entries = {}
    for line in pins.decode().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ([a-zA-Z0-9._/-]+)",line)
        need(m and m[2] not in entries and not Path(m[2]).is_absolute() and
             ".." not in Path(m[2]).parts and str(Path(m[2]))==m[2],"Source manifest")
        entries[m[2]]=m[1]
    need(ledger(entries)==pins and entries[SERVER]==server,"Wrong server or manifest")
    need({"scripts/local.py","scripts/weight_cache.py","scripts/fetch_desktop.py",
          "tests/test_desktop.py","src/desktop/CMakeLists.txt","src/desktop/raw_demand.hpp"}<=entries.keys(),
         "Missing source")
    return dict(manifest=digest(pins),server=server,launcher=entries["scripts/local.py"],
                driver=hash_file(HERE/"check.py"),model=MODEL,model_bytes=MODEL_BYTES,
                model_sha256=MODEL_SHA,cpus=CPUS)


def demand(trace,width):
    need(OPS<=set(trace),"Missing expert streaming or CPU kernels")
    need(not any(s.startswith(("llmcpu route metadata","llmcpu next ","using device CUDA"))
                 for s in trace),"Unexpected prediction, early router or CUDA")
    rows=[s for s in trace if s.startswith("llmcpu raw GGUF demand")]
    # Each CLI warms up with four tokens, then generates exactly sixteen.
    need(len(rows)==20,"Missing routing event")
    selected=[]
    for i,line in enumerate(rows):
        m=EVENT.fullmatch(line)
        need(m,"Unknown routing event")
        routes,projections,size,hints,fallback=map(int,m.groups())
        count=width if i in (0,4) else 1
        need((routes,projections,fallback)==(24,72,0) and size%EXPERT==0 and
             SINGLE<=size<=min(count,8)*SINGLE and hints<=size,"Wrong expert coverage")
        selected.append(size)
    need(selected[:4]==selected[4:8],"Different selected expert volume on replay")
    return selected


def token_ids(ids):
    return isinstance(ids,list) and all(type(i) is int and 0<=i<201088 for i in ids)


def validate(doc,pins,server):
    need(doc["inputs"]==identity(pins,server) and len(doc["runs"])==2,"Run identity")
    compared=[]
    for i,(run,(argv,env,status)) in enumerate(zip(doc["runs"],ARMS,strict=True)):
        need(run["argv"]==argv and run["env"]==env and run["exit"]==0,"Wrong invocation")
        lines=run["stderr"].splitlines()
        need([s for s in lines if s.startswith(NAME+" ")]==status,"Wrong operator status")
        line,=[s for s in lines if s.startswith("LLMCPU_RESULT ")]
        record=json.loads(line.removeprefix("LLMCPU_RESULT "))
        result=json.loads(run["stdout"])
        need(result["backend"]=="cpu" and result["model"]==MODEL and result["threads"]==3
             and result["mask"]=="0x15" and result["ctx"]==1024 and result["ubatch_size"]==256
             and result["operators"]==(PROFILE if i else None) and not result["draft"]
             and not result["low_latency"] and not result["fast_prefill"],"Wrong CPU settings")
        need(result["weights"]==record["weights"]=="stream-gguf" and result["batch"]==record["batch"]
             and result["batch"]["threads"]==3 and result["batch"]["mask"]=="0x15","Wrong loading or workers")
        ids=result["prompt_ids"]
        trial,=result["trials"]
        t=trial["timings"]
        need(token_ids(ids) and 1<=len(ids)<=256 and t["prompt_n"]==len(ids) and
             not t.get("cache_n",0) and token_ids(trial["tokens"]) and
             len(trial["tokens"])==t["predicted_n"]==16 and trial["text"].strip(),"Unexpected work")
        choices=demand(record["evidence"],len(ids))
        compared.append(dict(prompt=ids,tokens=trial["tokens"],text=trial["text"],
                             selected=choices,batch=result["batch"]))
    need(compared[0]==compared[1],"Preset changed input, output, selected volume or batch")
    return compared[0]


def show(doc,pins,server):
    data=validate(doc,pins,server)
    print("PASS manual and tuned stream-gguf,",len(data["prompt"]),"input IDs and 16 output IDs")
    print("PASS 20 graphs per command, 24 layers and 72 projections per graph, zero fallbacks")
    print("PASS generated IDs",digest(json.dumps(data["tokens"],separators=(",",":")).encode()))
    print("PASS answer",digest(data["text"].encode()))


def model_file(src):
    found={f.resolve(strict=True) for root in (src/"models",Path.home()/".lmstudio/models")
           for f in root.rglob(MODEL) if f.is_file()}
    need(len(found)==1,"Need one "+MODEL)
    path=found.pop()
    need(path.name==MODEL and path.stat().st_size==MODEL_BYTES,"Model name or size")
    return path


def execute(src,pins,server):
    import fcntl
    need(sorted(os.sched_getaffinity(0))==CPUS,"Use taskset -c 0,2,4")
    need(snapshot(src)==pins,"Source changed")
    doc=dict(inputs=identity(pins,server),runs=[])
    path=model_file(src)
    def stamp():
        s=path.stat()
        return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns
    before=stamp()
    with path.open("rb") as f:
        fcntl.flock(f,fcntl.LOCK_SH|fcntl.LOCK_NB)
        need(file_digest(f,"sha256").hexdigest()==MODEL_SHA,"Unexpected GPT-OSS bytes")
        for argv,env,_ in ARMS:
            need(stamp()==before and model_file(src)==path and snapshot(src)==pins,"Input changed")
            p=sp.run([sys.executable,*argv],cwd=src,env={"PATH":os.environ["PATH"],**env},capture_output=True)
            need(p.returncode==0,"CLI exit "+str(p.returncode)+" "+p.stderr.decode(errors="replace")[-800:])
            doc["runs"].append(dict(argv=argv,env=env,exit=p.returncode,stdout=p.stdout.decode(),
                                    stderr=p.stderr.decode()))
        need(stamp()==before and model_file(src)==path and snapshot(src)==pins,"Input changed")
    return doc


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("prepare","run","audit"))
    p.add_argument("--pins",type=Path,required=True)
    p.add_argument("--server-sha",required=True)
    p.add_argument("--source",type=Path)
    p.add_argument("--out",type=Path)
    args=p.parse_args()
    if args.action=="prepare":
        raw=snapshot(args.source.resolve())
        print("PASS launcher inputs",identity(raw,args.server_sha)["manifest"])
        with args.pins.open("xb") as f:
            f.write(raw)
        return
    pins=args.pins.read_bytes()
    if args.action=="run":
        rejected=args.out.with_suffix(".rejected.json")
        need(not args.out.exists() and not rejected.exists(),"Fresh report paths required")
        doc=execute(args.source.resolve(),pins,args.server_sha)
        raw=(json.dumps(doc,sort_keys=True,indent=2,allow_nan=False)+"\n").encode()
        try:
            validate(doc,pins,args.server_sha)
        except Exception:
            with rejected.open("xb") as f:
                f.write(raw)
            raise
        with args.out.open("xb") as f:
            f.write(raw)
    raw=args.out.read_bytes()
    show(json.loads(raw),pins,args.server_sha)
    print("PASS report",digest(raw))


if __name__=="__main__":
    main()
