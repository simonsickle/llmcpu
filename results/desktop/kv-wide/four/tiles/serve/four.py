"""Compare both Qwen3 4B pair traversal orders with and without bounded prefetch."""
import argparse
from contextlib import contextmanager
import gzip
from hashlib import sha256
import itertools
import json
from pathlib import Path
import re
from statistics import median
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/server/serve.py").is_file())
STUDY = ROOT/"results/desktop/kv-wide"
LAUNCH = STUDY/"hint/integrated/live.py"
ORIGINAL = STUDY/"raw/kvbench65-check-qwen3-4b.json.gz"
PRIMARY = "af00be734c94c97e8406dcca0f3fb98239733af369d2ae787907da455fb520e6"
ADAPTER = "24e90be3a8b6b6114e3796d3388600ea1779dc8858beb1ea780fc1a9e597236f"
HINT = "3b0f3d3e4d555ad7a65b78fa252868409e8dca979427193936880bc508f410f0"
if sha256((STUDY/"hint/serve/hint.py").read_bytes()).hexdigest()!=HINT:
    raise ValueError("Unexpected prefetch protocol")
sys.path.insert(0,str(STUDY/"hint/serve"))
import hint as h
from hint import need,edit

MODEL = "qwen3-4b"
FILENAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
GGUF = "3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597"
SIZE = 2497281120
FOUR = "llmcpu paired KV four queries AVX-512"
INTERLEAVE = "llmcpu paired KV interleaved AVX-512"
TIMED = ("wide","hint","tile","both")
ARMS = ("plain",*TIMED)
# Two balanced Latin squares. Every arm occupies every position twice.
# Every directed in-round adjacency occurs twice and each relative order four times.
ORDERS = ("whbt","htwb","tbhw","bwth","wthb","tbwh","bhtw","hwbt")
PAIRS = tuple(itertools.combinations(TIMED,2))
BASES = (2048,3584)
TOTALS = {"check":(4,3586,7680),"time":(20,3602,52736)}


def read_pins(path):
    pins = {}
    for line in path.read_text().splitlines():
        m = re.fullmatch(r"([a-f0-9]{64})  ((?:src/desktop|tests|scripts)/[A-Za-z0-9._/-]+)",line)
        need(m and m[2] not in pins and ".." not in Path(m[2]).parts and str(Path(m[2]))==m[2],
             "Malformed or duplicate source pin")
        pins[m[2]]=m[1]
    required = {"src/desktop/"+k for k in ("CMakeLists.txt","kv512.inc","grouped_attention.inc",
                                           "kv512_external.cpp","kv512_external.h","kv512_math.inc")}
    required.update(("tests/paired_attention.inc","tests/prefetch_attention.inc"))
    need(required<=pins.keys(),"Source manifest missing "+str(sorted(required-pins.keys())))
    return pins


def launcher():
    # Retain the original launcher and strict child observer. Disable slot hashing during clocks.
    body=LAUNCH.read_bytes()
    need(sha256(body).hexdigest()==ADAPTER,"Different launcher")
    raw=body.decode().split("@contextmanager\ndef driver(")[0]
    raw=edit(raw,'LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")',
             'LC_ALL="C")\n    if cfg["kind"]=="check":\n        switches["LLMCPU_TEST_SLOT_LOGITS"]="1"')
    raw=edit(raw,'''    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"''',
        '''    if arm in ("hint","both"):
        switches["LLMCPU_KV512_PREFETCH"] = "1"
    if arm in ("tile","both"):
        switches["LLMCPU_KV512_INTERLEAVE"] = "1"''')
    live=ModuleType("four_launcher")
    live.__file__=str(LAUNCH)
    exec(compile(raw,str(LAUNCH),"exec"),live.__dict__)
    return live


def scripts(group,changes):
    files=h.extend(group)
    p=files["protocol.py"].decode()
    p=edit(p,"SOURCES=tuple(PINS)",f"PINS.update({json.dumps(changes,sort_keys=True)})\nSOURCES=tuple(PINS)")
    p=edit(p,"OUTPUTS=16","OUTPUTS=17")
    p=edit(p,'TIMED=("wide","hint")',f"TIMED={TIMED!r}")
    p=edit(p,'''    if arm=="hint":
        env["LLMCPU_KV512_PREFETCH"]="1"''',
        '''    if arm in ("hint","both"):
        env["LLMCPU_KV512_PREFETCH"]="1"
    if arm in ("tile","both"):
        env["LLMCPU_KV512_INTERLEAVE"]="1"''')
    p=edit(p,'hinted=active and arm=="hint"',
           'hinted=active and arm in ("hint","both")')
    p=edit(p,'kind in ("smoke","check","time") and weights in ("mapped","repack")',
           'kind in ("check","time") and weights=="mapped"')
    p=edit(p,'"AVX2-FMA" if cfg["avx2"]','"AVX2" if cfg["avx2"]')
    p=edit(p,'"llmcpu Q8_0 GEMV "+kernel in events,"No expected Q8_0 dispatch"',
           '"llmcpu Q4_K raw GEMV "+kernel in events,"No mapped Q4_K dispatch"')
    # Verify each marker at the first eligible singleton following the 2,048-token prompt.
    p=edit(p,'trace=[x for x in events if x!=HINT and x.startswith(',
           'trace=[x for x in events if x.startswith(')
    for old,new in [('if active and n==2034 and pos==2048:', 'if active and n==2048 and pos==2048:'),
                    ('elif active and n==2049 and row["case"]["pair"]==-2 and i==0:',
                     'elif active and n==2048 and i==1:')]:
        indent=' '*(16 if old.startswith("if ") else 12)
        cont='\n'+indent+'    '
        p=edit(p,indent+old+cont+'match(MARK)',
               indent+new+cont+'match(MARK)'+cont+'if hinted: match(HINT)'+cont+f'match({FOUR!r})'
               +cont+f'if arm in ("tile","both"): match({INTERLEAVE!r})')
    # Keep an end-of-run RSS measurement from each still-running process. Mapped pages can be shared.
    p=edit(p,'"flags env events masks counts exit_status".split()',
           '"flags env events masks counts exit_status rss_kib".split()')
    p=edit(p,'        masks=launch["masks"]',
           '''        need(type(launch["rss_kib"]) is int and launch["rss_kib"]>0,"Missing resident server")
        masks=launch["masks"]''')
    s=files["serve.py"].decode()
    s=edit(s,'            launch["masks"]=cpu_masks(processes[arm].pid)',
           '''            launch["masks"]=cpu_masks(processes[arm].pid)
            status=Path(f"/proc/{processes[arm].pid}/status").read_text().splitlines()
            rss,=[line.split() for line in status if line.startswith("VmRSS:")]
            need(rss[2]=="kB","Unexpected VmRSS unit")
            launch["rss_kib"]=int(rss[1])''')
    return {"protocol.py":p.encode(),"serve.py":s.encode()}


def reference():
    raw=ORIGINAL.read_bytes()
    need(sha256(raw).hexdigest()==PRIMARY,"Changed Qwen3 4B reference")
    doc=json.loads(gzip.decompress(raw))
    cfg=doc["settings"]
    need(cfg["model_sha256"]==GGUF and cfg["vocab"]==151936 and cfg["steps"]==16 and
         cfg["heads"]==32 and cfg["kv_heads"]==8 and cfg["check"],"Reference settings")
    data=doc["phases"]["plain"]
    rows=data["rows"]
    ids=data["header"]["tokens"]
    need(len(ids)==3584,"Directory length")
    anchors={}
    for n in BASES:
        top,=[row["top"] for row in rows if row["prefix"]==n and "top" in row]
        scores,=[row["scores"] for row in rows if row["prefix"]==n and "scores" in row]
        need(len(top)==len(scores)==17,"Reference trajectory")
        anchors[n]=(top,scores)
    return ids,anchors


def prompts(ids,anchors):
    # Rewind to each 256-aligned prefix and append a different, already tokenized directory ID.
    # Keep this branch distinct from both the generated continuation and the next extension.
    cases={}
    for n in BASES:
        cases[n]=ids[:n]
        forbidden={anchors[n][0][0],*ids[n:n+1]}
        next_id=next(x for x in ids[1:] if x not in forbidden)
        cases[n+1]=ids[:n]+[next_id]
    return cases


def order(index):
    return tuple(next(a for a in TIMED if a.startswith(ch)) for ch in ORDERS[index])


def schedule(kind):
    control=("plain",) if kind=="check" else ()
    for i,n in enumerate(BASES):
        for place,arm in enumerate(control+order(i)):
            yield n,0 if i==0 else BASES[0],-2,place,arm
        for place,arm in enumerate(control+order(i+4)):
            yield n+1,n,-1,place,arm
        if kind=="time":
            for trial in range(len(ORDERS)):
                for place,arm in enumerate(order(trial)):
                    yield n+1,n,trial,place,arm


def timings(p,rows):
    results={}
    for n in p.TARGETS:
        trials={(r["case"]["pair"],r["case"]["arm"]):p.elapsed(r) for r in rows
                if r["case"]["length"]==n and r["case"]["pair"]>=0}
        pairs={}
        for a,b in PAIRS:
            first=[order(i).index(a)<order(i).index(b) for i in range(len(ORDERS))]
            metrics={}
            for key in ("decode","server","first","overall","prompt"):
                x,y=([trials[i,arm][key] for i in range(len(ORDERS))] for arm in (a,b))
                ratios=[u/v for u,v in zip(x,y,strict=True)]
                metrics[key]=dict(base_ms=median(x),candidate_ms=median(y),ratios=ratios,
                                  median=median(ratios),combined=sum(x)/sum(y),wins=sum(r>1 for r in ratios),
                                  base_first=median(r for r,f in zip(ratios,first) if f),
                                  candidate_first=median(r for r,f in zip(ratios,first) if not f))
            pairs[a+"_over_"+b]=metrics
        results[str(n)]=pairs
    return results


@contextmanager
def driver(pins):
    live=launcher()
    ids,anchors=reference()
    with h.archive("spread") as archive:
        meta,groups=archive.b.check()
        changes=live.PINS | pins
        files=scripts(groups[3],changes)
        with archive.b.runtime({3:files},meta["sources"] | h.CHANGES | changes) as runtime:
            p,serve=runtime[3]
            p.MODEL,p.FILENAME,p.GGUF,p.SIZE=MODEL,FILENAME,GGUF,SIZE
            controls,tools,texts,point,config=p.controls,p.tools,p.texts,p.point,p.config
            p.texts=lambda:{"directory":texts()["directory"]}
            def bank(tokenized):
                p.eq(tokenized,{"directory":ids},"Different 4B directory tokenization")
                return prompts(ids,anchors)
            def case(*step):
                row=point(*step)
                if row["pair"]==-2 and row["cached"]:
                    row["uid"]=row["uid"].replace("-full","-extend")
                return row
            p.config=lambda *args:config(*args) | dict(query_heads=32,kv_heads=8,head_width=128,
                check_arms=list(ARMS),timed_arms=list(TIMED),orders=list(ORDERS))
            p.prompts=bank
            p.point=case
            p.schedule=schedule
            p.summary=lambda rows:timings(p,rows)
            p.flags=lambda weights:live.FLAGS.copy()
            p.controls=lambda cfg,arm:controls(cfg,arm) | live.DEFAULTS
            p.tools=lambda:tools() | {"four.py":p.digest(Path(__file__)),"hint.py":HINT,
                                      "integrated/live.py":ADAPTER,"kvbench65-check-qwen3-4b.json.gz":PRIMARY}
            serve.start=lambda *args:live.launch(p,*args)
            yield p,serve,ids,anchors


def verify(p,doc,server,kind,anchors,proof=None,avx2=False):
    need(p.valid(server),"Expected server SHA-256")
    p.eq(doc["settings"],p.config(kind,"mapped",avx2),"Wrong execution settings")
    p.eq(doc["server_sha256"],server,"Wrong server")
    p.verify(doc,proof)
    count,submitted,cached=TOTALS[kind]
    arms=TIMED if kind=="time" else ARMS
    need(len(doc["rows"])==len(arms)*count,"Incomplete sample")
    for arm in arms:
        p.eq(doc["launches"][arm]["counts"],
             dict(n_decode_total=count*17,tokens_predicted_total=count*17,
                  prompt_tokens_total=submitted,prompt_tokens_cached_total=cached),"Unexpected work")
    if kind=="time":
        verify(p,p.read(proof),server,"check",anchors)
    elif not avx2:
        for n,(tokens,scores) in anchors.items():
            p.eq(doc["summary"]["scores"][str(n)],scores,f"Different earlier 4B score vectors at {n}")
            for row in doc["rows"]:
                if row["case"]["length"]==n:
                    p.eq(row["tokens"],tokens,f"Different earlier 4B winners at {n}")


def show(p,serve,doc,raw):
    print("Qwen3 4B",doc["server_sha256"],"CPUs",p.CPUS,"16 singleton steps per request")
    for arm,entry in doc["launches"].items():
        events=entry["events"]
        print(arm,"status",entry["exit_status"],"RSS KiB",entry["rss_kib"],
              "paired",events.count(p.MARK),"prefetch",events.count(h.HINT),"four",events.count(FOUR),
              "interleave",events.count(INTERLEAVE))
    if doc["settings"]["kind"]=="check" and not doc["settings"]["avx2"]:
        print("34 score vectors per path also matched the earlier Qwen3 4B plain replay")
    serve.show(doc,raw)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("check","time","audit"))
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--pins",type=Path,required=True,help="sha256sum list of the native changes")
    parser.add_argument("--server-sha",required=True)
    parser.add_argument("--proof",type=Path)
    parser.add_argument("--avx2",action="store_true")
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    audit=args.action=="audit"
    if audit:
        args.action="time" if args.proof else "check"
    need((args.action=="time")==bool(args.proof),"Only timing takes a proof")
    need(not args.avx2 or args.action=="check","AVX2 is a score control only")
    with driver(read_pins(args.pins)) as (p,serve,_,anchors):
        proof=args.proof.read_bytes() if args.proof else None
        if proof:
            verify(p,p.read(proof),args.server_sha,"check",anchors)
        if audit:
            raw=args.out.read_bytes()
            doc=p.read(raw)
        else:
            fail=args.out.with_suffix(".rejected.json")
            need(args.repo and args.out.parent.is_dir() and
                 not any(f.exists() or f.is_symlink() for f in (args.out,fail)),"Supply --repo and a fresh report path")
            args.weights="mapped"
            args.binary=args.repo/"build/linux/bin/llama-server"
            doc=serve.capture(args,proof)
            try:
                doc["summary"]=p.evaluate(doc,proof)
                verify(p,doc,args.server_sha,args.action,anchors,proof,args.avx2)
            except Exception:
                with fail.open("xb") as f:
                    f.write(json.dumps(doc,indent=2,allow_nan=False).encode()+b"\n")
                raise
            raw=(json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        verify(p,doc,args.server_sha,args.action,anchors,proof,args.avx2)
        if not audit:
            with args.out.open("xb") as f:
                f.write(raw)
        show(p,serve,doc,raw)


if __name__=="__main__":
    main()
