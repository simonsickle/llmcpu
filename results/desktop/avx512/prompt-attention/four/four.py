"""Verify uncached Qwen3 4B prompts using the published Linux attention operator."""
from argparse import ArgumentParser
from contextlib import contextmanager
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
BASE = next(p/"results/desktop" for p in HERE.parents if (p/"results/desktop/kv-wide/server/protocol.py").is_file())
WINDOWS = BASE/"avx512/prompt-attention/windows"
PINFILE = WINDOWS/"after.sha256"
WDRIVER = WINDOWS/"serve/windows.py"
WPIN = "a87f60e4ff4779e98a91f0ebd5933e07fdf8ff004799cdbde98373ddb3a0941c"
GRAPH = "490ce12a351fa7f524113a7bfa7104f1a9aef33b879cab97c2257de7c9044fd3"
PRIOR = BASE/"kv-wide/four/serve/raw"
CONTROLS = {
    False:("four95-mapped-check.json.gz","641489cb38454e4fcf29b38dd6f9bfb588c6ef0b9e3f3a56b874bee18b7f5fa7"),
    True:("four95-mapped-avx2-check.json.gz","91b12410f1af1fc66e202c307f38950e41fe1286093dcfbcfe0d603d1effda84"),
}
REPLAY = BASE/"kv-wide/raw/kvbench65-check-qwen3-4b.json.gz"
PRIMARY = "af00be734c94c97e8406dcca0f3fb98239733af369d2ae787907da455fb520e6"
LENGTHS = (512,2048,3584)
OUTPUTS = 4
MODEL = "qwen3-4b"
FILENAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
SIZE = 2497281120
GGUF = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"


def pinned(path, wanted):
    raw = path.read_bytes()
    if sha256(raw).hexdigest()!=wanted:
        raise ValueError("Different control "+path.name)
    return raw


spec = spec_from_file_location("prompt_server",WDRIVER)
windows = module_from_spec(spec)
exec(compile(pinned(WDRIVER,WPIN),str(WDRIVER),"exec"),windows.__dict__)
rows,need = windows.rows,windows.need
MARK,PACK,MASK,ARMS = rows.MARK,rows.PACK,rows.MASK,rows.ARMS
SERVER = windows.SERVERS["normal"]


def controls(p):
    replay = p.read(gzip.decompress(pinned(REPLAY,PRIMARY)))
    cfg = replay["settings"]
    need(cfg["model_sha256"]==GGUF and cfg["heads"]==32 and cfg["kv_heads"]==8 and
         cfg["steps"]==16 and cfg["vocab"]==p.WIDTH and cfg["check"],"Plain reference geometry")
    plain = replay["phases"]["plain"]
    ids = plain["header"]["tokens"]
    need(len(ids)==max(LENGTHS) and all(type(x) is int and 0<=x<p.WIDTH for x in ids),"Directory")
    bank = {"directory":ids}
    refs = {}
    for restricted,(name,pin) in CONTROLS.items():
        old = p.read(gzip.decompress(pinned(PRIOR/name,pin)))
        p.eq(old["bank"],bank,"Earlier tokenized directory")
        need(old["settings"]["avx2"] is restricted and old["settings"]["model_sha256"]==GGUF,
             "Wrong dispatch control")
        refs[restricted] = {}
        for n in LENGTHS[1:]:
            row, = (r for r in old["rows"] if r["case"]["length"]==n and r["case"]["arm"]=="plain")
            p.eq(row["input_sha256"],p.ids_hash(ids[:n]),"Earlier 4B prefix")
            tokens = row["tokens"][:OUTPUTS]
            scores = old["summary"]["scores"][str(n)][:OUTPUTS]
            if not restricted:
                for key,values in (("top",tokens),("scores",scores)):
                    full, = (r[key] for r in plain["rows"] if r["prefix"]==n and key in r)
                    p.eq(full[:OUTPUTS],values,"Earlier plain 4B "+key)
            refs[restricted][n] = (tokens,scores)
    return bank,refs


def adapter():
    # Keep the original 4,096-position launch, process observer and slot checks.
    base = rows.base
    raw = pinned(base.ADAPTER,base.ADAPTER_PIN)
    body = raw.decode().split("@contextmanager\ndef driver(")[0]
    body = base.edit(body,'''    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    if arm=="wide":
        switches.update(LLMCPU_FA512="1", LLMCPU_FA512_PACK="1", LLMCPU_FA512_MASK="1")''')
    live = ModuleType("four_prompt_launcher")
    live.__file__ = str(base.ADAPTER)
    exec(compile(body,str(base.ADAPTER),"exec"),live.__dict__)
    return live


def scores(cfg,arm,events,entries):
    need(all(type(e) is str for e in events),"Invalid trace")
    kernel = "AVX2" if cfg["avx2"] else "AVX-512 VNNI"
    need("llmcpu Q4_K raw GEMV "+kernel in events,"Wrong mapped Q4_K path")
    need(not any("llmcpu grouped KV" in e or "llmcpu paired KV" in e or "using device CUDA" in e
                 for e in events),"Unexpected operator or device")
    if cfg["avx2"]:
        need(not any("VNNI" in e or "AVX-512" in e for e in events),"Wide dispatch in AVX2 control")
    lines = iter(e for e in events if e.startswith(("llmcpu slots ","llmcpu delivered ")))
    result = {}
    for row in entries:
        n = row["case"]["length"]
        vectors = result[row["case"]["uid"]] = []
        for i,tok in enumerate(row["tokens"]):
            pos = n+i-1
            count,start,first = (1,pos,0) if i else (n,0,1)
            view = f"llmcpu slots view 0 {count} 0 {start} {first} 1 {count*first}"
            need(next(lines,None)==view,"Wrong prompt or continuation view")
            head = f"llmcpu slots scores 0 {pos} {first} 151936 "
            score = next(lines,"")
            need(score.startswith(head) and len(score)==len(head)+64 and
                 set(score[len(head):])<=set("0123456789abcdef"),"Missing vocabulary digest")
            vectors.append(score[len(head):])
            need(next(lines,None)=="llmcpu delivered "+str(tok),"Different delivered ID")
    need(next(lines,None) is None,"Extra score trace")
    return result


@contextmanager
def driver():
    graph = json.loads(pinned(WINDOWS/"graphs/build.json",GRAPH))
    need(graph["servers"]["normal"]==SERVER,"Unexpected GCC server")
    with patch.object(rows.base,"adapter",adapter),patch.object(rows.base,"LENGTHS",LENGTHS),\
            windows.driver(windows.read_pins(PINFILE)) as (p,serve,_,_):
        bank,refs = controls(p)
        p.MODEL,p.FILENAME,p.SIZE,p.GGUF = MODEL,FILENAME,SIZE,GGUF
        texts,config,tools = p.texts,p.config,p.tools
        p.texts = lambda: {"directory":texts()["directory"]}
        def prompts(tokenized):
            p.eq(tokenized,bank,"Different mapped 4B tokenization")
            return {n:bank["directory"][:n] for n in LENGTHS}
        def settings(kind,weights,avx2):
            need(kind=="check" and weights=="mapped","Scores only on the original mapped file")
            return config(kind,weights,avx2) | dict(ctx=4096,batch=4096,query_heads=32,kv_heads=8,head_width=128)
        p.prompts,p.config = prompts,settings
        p.check_trace = lambda *args: rows.trace(scores,*args)
        p.tools = lambda: tools() | {"four.py":p.digest(Path(__file__)),"windows/graphs/build.json":GRAPH,
                                     REPLAY.name:PRIMARY,**dict(CONTROLS.values())}
        yield p,serve,bank,refs


def check(p,doc,refs,avx2):
    p.eq(doc["settings"],p.config("check","mapped",avx2),"Wrong CPU or model settings")
    p.eq(doc["server_sha256"],SERVER,"Different Linux binary")
    p.verify(doc)
    summary = doc["summary"]
    need(len(doc["rows"])==6 and summary["vectors_per_arm"]==12 and
         summary["compared_fp32"]==1_823_232,"Wrong coverage")
    for arm in ARMS:
        p.eq(doc["launches"][arm]["counts"],dict(n_decode_total=12,tokens_predicted_total=12,
             prompt_tokens_total=sum(LENGTHS),prompt_tokens_cached_total=0),"Wrong uncached work")
    for n,(tokens,hashes) in refs[avx2].items():
        p.eq(summary["scores"][str(n)],hashes,"Different earlier 4B score vectors")
        for row in doc["rows"]:
            if row["case"]["length"]==n:
                p.eq(row["tokens"],tokens,"Different earlier 4B winner")


def verify(doc,avx2=False):
    with driver() as (p,_,_,refs):
        check(p,doc,refs,avx2)


def show(doc,raw):
    print("Qwen3 4B Q4_K_M","avx2" if doc["settings"]["avx2"] else "auto",doc["server_sha256"])
    for arm in ARMS:
        row = doc["launches"][arm]
        events = row["events"]
        print(arm,"status",row["exit_status"],"products",events.count(MARK),"pack",events.count(PACK),
              "mask",events.count(MASK),json.dumps(row["counts"],sort_keys=True))
    print("PASS 1823232 FP32 values per path and both earlier 4B trajectories at 2048 and 3584 IDs")
    print("PASS",sha256(raw).hexdigest())


if __name__=="__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","audit"))
    cli.add_argument("--repo",type=Path)
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--pins",type=Path,default=PINFILE)
    cli.add_argument("--avx2",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    windows.read_pins(args.pins)
    args.server_sha,args.weights = SERVER,"mapped"
    with driver() as (p,serve,_,anchors):
        if args.action=="check":
            rejected = args.out.with_suffix(".rejected.json")
            need(args.repo and args.binary and args.out.parent.is_dir() and
                 not any(f.exists() or f.is_symlink() for f in (args.out,rejected)),
                 "Supply --repo, --binary and a fresh report path")
            doc = serve.capture(args,None)
            try:
                doc["summary"] = p.evaluate(doc)
                check(p,doc,anchors,args.avx2)
            except Exception:
                with rejected.open("xb") as f:
                    f.write((json.dumps(doc,indent=2,allow_nan=False)+"\n").encode())
                raise
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        else:
            raw = args.out.read_bytes()
        doc = p.read(raw)
        check(p,doc,anchors,args.avx2)
        if args.action=="check":
            with args.out.open("xb") as f:
                f.write(raw)
        show(doc,raw)
