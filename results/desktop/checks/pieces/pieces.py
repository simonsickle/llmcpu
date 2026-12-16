"""Check and time GGUF vocabulary loading on three Linux CPUs."""
from argparse import ArgumentParser
from contextlib import ExitStack
import fcntl
from hashlib import file_digest, sha256
import json
import os
from pathlib import Path
import re
import runpy
from statistics import median
from struct import Struct
import subprocess as sp
import sys
from time import monotonic_ns


BINARY = "build/linux/bin/check-desktop-logits"
DRIVER = "driver/pieces.py"
BASE = "62164a3630fcc47a04802927015d05cfdcbf57fbd14194893714b6a753729903"
FETCH = "scripts/fetch_desktop.py"
CHANGES = {"src/desktop/CMakeLists.txt","src/desktop/vocab.hpp"}
CPUS = [0,2,4]
MODELS = {"qwen3-0.6b":151936,"qwen2.5-1.5b":151936,"qwen3-4b":151936,
          "granite-moe":49155,"smollm2-135m":49152}
FILES = {
    "qwen3-0.6b":dict(path="models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf",size=639446688,
        sha256="9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    "qwen2.5-1.5b":dict(path="models/qwen2.5-1.5b/qwen2.5-1.5b-instruct-q4_k_m.gguf",size=1117320736,
        sha256="6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e"),
    "qwen3-4b":dict(path="models/qwen3-4b/Qwen3-4B-Instruct-2507-Q4_K_M.gguf",size=2497281120,
        sha256="3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"),
    "granite-moe":dict(path="models/granite-moe/granite-3.0-1b-a400m-instruct-Q4_K_M.gguf",size=821845024,
        sha256="074f09e13484e54e73c93830d34e9fa9917a6319fb8bae762a22594b9b4da0dc"),
    "smollm2-135m":dict(path="models/smollm2-135m/SmolLM2-135M-Instruct-Q4_K_M.gguf",size=105454432,
        sha256="2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d"),
}
ORDER = ("AB","BA","BA","AB")*4
ARMS = {"stock":{"LLMCPU_STOCK":"1"},
        "disabled":{"LLMCPU_NO_VOCAB":"1","LLMCPU_BYTE_PIECES":"1"},
        "plain":{"LLMCPU_BYTE_PIECES":"0"},"direct":{"LLMCPU_BYTE_PIECES":"1"},"auto":{}}
DIRECT = "llmcpu direct BPE pieces"
PARALLEL = "llmcpu parallel BPE vocabulary"
HEADER = Struct("<3iq")
LENGTH = Struct("<I")
HEX = r"[0-9a-f]{64}"


def need(ok,message):
    if not ok:
        raise ValueError(message)


def encode(data):
    return (json.dumps(data,sort_keys=True,allow_nan=False,separators=(",",":"))+"\n").encode()


def same(a,b,message):
    need(encode(a)==encode(b),message)


def digest(data):
    return sha256(data).hexdigest()


def ledger(entries):
    return "".join(h+"  "+k+"\n" for k,h in sorted(entries.items())).encode()


def table(raw):
    entries = {k:h for h,k in (line.split("  ",1) for line in raw.decode().splitlines())}
    need(raw==ledger(entries) and all(re.fullmatch(HEX,h) and str(Path(k))==k and
         not Path(k).is_absolute() and ".." not in Path(k).parts for k,h in entries.items()),"Manifest")
    return entries


def identity(pins):
    src = table(pins)
    need({DRIVER,BINARY,FETCH,"tests/desktop_logits.cpp",*CHANGES}<=src.keys(),"Launch files")
    driver,binary = src.pop(DRIVER),src.pop(BINARY)
    need(driver==digest(Path(__file__).read_bytes()) and len(src)==357 and
         src[FETCH]=="92872b9b06cd8556046de4f1c460f2d6c325c421e41387b6bb5664cf1b0d3034","Source or driver")
    return dict(server_sha256=binary,driver_sha256=driver,pins_sha256=digest(pins),
                source_sha256=digest(ledger(src)))


def snapshot(root,pins):
    ids = identity(pins)
    for name,h in table(pins).items():
        if name!=DRIVER:
            data = (root/name).read_bytes()
            need(digest(data)==h,"Changed "+name)
            if name==BINARY:
                need(os.access(root/name,os.X_OK) and all(t.encode() in data for t in (DIRECT,PARALLEL))
                     and b"llmcpu checker upstream" not in data,"Wrong checker")
    return ids


def prepare(root,folder,server):
    base,source,edits = [table((folder/(k+".sha256")).read_bytes()) for k in ("parent","source","after")]
    need(digest(ledger(base))==BASE and base.keys()==source.keys() and set(edits)==CHANGES and
         base|edits==source and all(base[k]!=edits[k] for k in edits),"Unexpected patch")
    pins = ledger(source|{DRIVER:digest(Path(__file__).read_bytes()),BINARY:server})
    snapshot(root,pins)
    packages = runpy.run_path(str(root/FETCH))
    for model,f in FILES.items():
        need(packages["PACKAGES"][model][2]=={Path(f["path"]).name:f["sha256"]} and
             packages["SINGLE_FILE_BYTES"][model]==f["size"]==(root/f["path"]).stat().st_size,
             "GGUF package "+model)
    return pins


def config(phase,pins):
    need(phase in ("check","time"),"Phase")
    return dict(**identity(pins),cpus=CPUS,files=FILES,tokens=MODELS,binary=BINARY)


def schedule(phase):
    for model in MODELS:
        if phase=="check":
            for arm in ARMS:
                yield model,0,arm
        else:
            for i,order in enumerate(ORDER,1):
                for side in order:
                    yield model,i,("plain" if side=="A" else "auto")


def command(model,pair,arm):
    env = dict(LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",LLMCPU_STOCK="0")|ARMS[arm]
    if not pair:
        env["LLMCPU_TRACE"] = "1"
    return dict(model=model,pair=pair,arm=arm,env=env,argv=[BINARY,FILES[model]["path"],"--vocab"])


def markers(model,pair,arm):
    if pair or MODELS[model]<65536 or arm in ("stock","disabled"):
        return []
    return [PARALLEL] if arm=="plain" else [DIRECT,PARALLEL]


def stream(raw,validate_records=True):
    """Only the load clock varies. Hash all token and merge records in original order."""
    need(len(raw)>=HEADER.size,"Short header")
    magic,n,m,us = HEADER.unpack_from(raw)
    body = memoryview(raw)[HEADER.size:]
    need(magic==0x4c43564f and n>0 and m>0 and us>0 and len(body)>=16*n+4*m,"Vocabulary header")
    if validate_records:
        def string(pos):
            need(pos+4<=len(body),"Missing length")
            end = pos+4+LENGTH.unpack_from(body,pos)[0]
            need(end<=len(body),"Short string")
            return end
        pos = 0
        for _ in range(n):
            pos = string(string(pos))+8  # token text, decoded piece, attribute and FP32 score
        for _ in range(m):
            pos = string(pos)
        need(pos==len(body),"Unexpected trailing bytes")
    return us,dict(tokens=n,merges=m,bytes=len(body),sha256=digest(body))


def metric(arms,divisor):
    a,b = arms["plain"],arms["auto"]
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    def split(order):
        return median(x for x,o in zip(ratios,ORDER,strict=True) if o==order)
    return dict(plain=median(a)/divisor,auto=median(b)/divisor,paired=median(ratios),combined=sum(a)/sum(b),
                ratios=ratios,plain_first=split("AB"),auto_first=split("BA"),wins=sum(x>1 for x in ratios))


def check_row(row,expected,end):
    same({k:row[k] for k in expected},expected,"Command or launch order")
    need(set(row)==set(expected)|{"clock_ns","load_us","stream","exit","trace"} and
         type(row["exit"]) is int and row["exit"]==0,"Checker status")
    same(row["trace"],markers(row["model"],row["pair"],row["arm"]),"Dispatch")
    s = row["stream"]
    need(set(s)=={"tokens","merges","bytes","sha256"} and re.fullmatch(HEX,s["sha256"]) and
         all(type(s[k]) is int for k in ("tokens","merges","bytes")) and s["tokens"]==MODELS[row["model"]]
         and s["merges"]>0 and s["bytes"]>=16*s["tokens"]+4*s["merges"],"Vocabulary metadata")
    start,stop = row["clock_ns"]
    us = row["load_us"]
    need(all(type(v) is int for v in (start,stop,us)) and end<start<stop and 0<us*1000<stop-start,"Clocks")
    return stop


def binding(proof,pins):
    ref = validate(proof,pins)
    need(ref["phase"]=="check","Missing diagnostic")
    return ref["summary"]


def analyze(doc,pins,proof=None):
    phase = doc["phase"]
    same(doc["config"],config(phase,pins),"Configuration")
    timed = phase=="time"
    need(set(doc)=={"phase","config","launches","summary"}|({"proof_sha256"} if timed else set()),"Fields")
    need(timed==(proof is not None) and (not timed or doc["proof_sha256"]==digest(proof)),"Proof binding")
    summary = binding(proof,pins) if timed else {}
    samples = {m:{k:{"plain":[],"auto":[]} for k in ("load_us","whole_ms")} for m in MODELS}
    end = 0
    for row,(model,pair,arm) in zip(doc["launches"],schedule(phase),strict=True):
        end = check_row(row,command(model,pair,arm),end)
        ref = summary.setdefault(model,dict(stream=row["stream"],direct=MODELS[model]>=65536))
        same(row["stream"],ref["stream"],"Vocabulary changed")
        if pair:
            samples[model]["load_us"][arm].append(row["load_us"])
            samples[model]["whole_ms"][arm].append(end-row["clock_ns"][0])
    if timed:
        for model,s in samples.items():
            summary[model].update(load_us=metric(s["load_us"],1),whole_ms=metric(s["whole_ms"],1e6))
    return summary


def validate(raw,pins,proof=None):
    doc = json.loads(raw)
    need(encode(doc)==raw,"Record encoding")
    same(doc["summary"],analyze(doc,pins,proof),"Statistics")
    return doc


def line(row):
    return f"{row['model']} {row['pair']} {row['arm']} {row['load_us']} us {row['stream']['sha256']}"


def console(doc):
    return ("\n".join([*map(line,doc["launches"]),"PASS "+digest(encode(doc))])+"\n").encode()


def live(root,pins,doc,proof):
    snapshot(root,pins)
    phase = doc["phase"]
    ref = {}
    if phase=="time":
        ref = {k:s["stream"] for k,s in binding(proof,pins).items()}
        doc["proof_sha256"] = digest(proof)
    files = [Path(__file__),*(root/k for k in table(pins) if k!=DRIVER)]
    with ExitStack() as stack:
        models = {k:stack.enter_context((root/f["path"]).open("rb")) for k,f in FILES.items()}
        for f in models.values():
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)

        def state():
            need(sorted(os.sched_getaffinity(0))==CPUS,"Unexpected CPU set")
            paths = [(root/f["path"]).stat() for f in FILES.values()]
            opened = [os.fstat(f.fileno()) for f in models.values()]
            def sig(st):
                return st.st_dev,st.st_ino,st.st_size,st.st_mtime_ns,st.st_ctime_ns
            need(list(map(sig,paths))==list(map(sig,opened)),"Replaced model")
            return list(map(sig,opened))+[sig(f.stat()) for f in files]

        before = state()
        for model,f in models.items():
            need(os.fstat(f.fileno()).st_size==FILES[model]["size"] and
                 file_digest(f,"sha256").hexdigest()==FILES[model]["sha256"],"Wrong GGUF "+model)
        end = 0
        for model,pair,arm in schedule(phase):
            expected = command(model,pair,arm)
            row = dict(expected)
            doc["launches"].append(row)
            need(state()==before,"Changed input before launch")
            start = monotonic_ns()
            proc = sp.run(row["argv"],env=row["env"],cwd=root,stdin=sp.DEVNULL,capture_output=True,timeout=120)
            stop = monotonic_ns()
            need(state()==before,"Changed input during launch")
            trace = [s for s in proc.stderr.decode(errors="replace").splitlines() if "llmcpu " in s and "BPE" in s]
            row.update(clock_ns=[start,stop],exit=proc.returncode,trace=trace)
            need(not proc.returncode,"Checker failed")
            # Parse one full stock stream per model, then compare every other payload by hash.
            row["load_us"],row["stream"] = stream(proc.stdout,arm=="stock")
            end = check_row(row,expected,end)
            same(ref.setdefault(model,row["stream"]),row["stream"],"Vocabulary changed")
            print(line(row),flush=True)
    snapshot(root,pins)
    doc["summary"] = analyze(doc,pins,proof)


def main():
    parser = ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action",required=True)
    for action in ("prepare","preflight","check","time","audit"):
        p = actions.add_parser(action)
        p.add_argument("--pins",type=Path,required=True)
        if action!="audit":
            p.add_argument("--source",type=Path,required=True)
        if action in ("prepare","preflight"):
            p.add_argument("--server-sha",required=True)
            continue
        p.add_argument("--out",type=Path,required=True)
        if action!="check":
            p.add_argument("--proof",type=Path,required=action=="time")
    a = parser.parse_args()
    root = a.source.resolve(strict=True) if a.action!="audit" else None
    if a.action in ("prepare","preflight"):
        pins = prepare(root,a.pins.parent,a.server_sha)
        if a.action=="prepare":
            with a.pins.open("xb") as f:
                f.write(pins)
        else:
            need(a.pins.read_bytes()==pins,"Different manifest")
        print("PASS",a.action,digest(pins))
        return
    pins = a.pins.read_bytes()
    proof = a.proof.read_bytes() if getattr(a,"proof",None) else None
    if a.action=="audit":
        sys.stdout.buffer.write(console(validate(a.out.read_bytes(),pins,proof)))
        return
    rejected = a.out.with_suffix(".rejected.json")
    need(not any(os.path.lexists(k) for k in (a.out,rejected)),"Need fresh outputs")
    doc = dict(phase=a.action,config=config(a.action,pins),launches=[],summary={})
    try:
        live(root,pins,doc,proof)
        raw = encode(doc)
        validate(raw,pins,proof)
    except BaseException:
        with rejected.open("xb") as f:
            f.write(encode(doc))
        raise
    with a.out.open("xb") as f:
        f.write(raw)
    print("PASS",digest(raw))


if __name__=="__main__":
    main()
