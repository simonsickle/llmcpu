"""Check and time Qwen3 paired KV past 4,096 visible positions using the bundled launcher."""
import argparse
from contextlib import contextmanager
from hashlib import sha256
import json
from pathlib import Path
from types import ModuleType
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/hint/serve/hint.py").is_file())
STUDY = ROOT/"results/desktop/kv-wide/hint"
INTEGRATED = STUDY/"integrated/live.py"
if not INTEGRATED.is_file():
    INTEGRATED = ROOT/"local-runs/slot90/live/live.py"
ADAPTER = "24e90be3a8b6b6114e3796d3388600ea1779dc8858beb1ea780fc1a9e597236f"
CONTROLLER = "3b0f3d3e4d555ad7a65b78fa252868409e8dca979427193936880bc508f410f0"
PINS = {
    "src/desktop/kv512.inc":"ab2a7660c17786c127c718b454eba2cc4a00df4deb2c6d8989a7d5dc25d49c2b",
    "src/desktop/grouped_attention.inc":"0b2d0df2f8d0fe56677f585d3d2aaf1f130c4b00d64ab829b9c20bc33d8b3c4a",
    "tests/paired_attention.inc":"c49804873443580a1849018ee24cdff404256d5cc2336f776de4cc271298973b",
}
if sha256((STUDY/"serve/hint.py").read_bytes()).hexdigest()!=CONTROLLER:
    raise ValueError("Unknown prefetch controller")
sys.path.insert(0,str(STUDY/"serve"))
import hint as h
from hint import edit, need

LONG = "llmcpu paired KV long AVX-512"
ARMS = ("paired","long")
TOTALS = {"check":(5,7427,19200),"time":(21,7443,109312)}


def adapter():
    # Keep the production runtime, Popen observer, anonymous log and slot checks.
    data = INTEGRATED.read_bytes()
    need(sha256(data).hexdigest()==ADAPTER,"Changed release launcher")
    text = data.decode().split("@contextmanager\ndef driver(")[0]
    need(text.count("4096")==5,"Unexpected launcher dimensions")
    text = text.replace("4096","8192")
    text = edit(text,'''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"
    if cfg["avx2"]:
        switches.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")''',
        '''    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_KV512="1", LLMCPU_KV512_PREFETCH="1")
    if arm=="long":
        switches["LLMCPU_KV512_LONG"] = "1"
    if cfg["kind"]=="check":
        switches["LLMCPU_TEST_SLOT_LOGITS"] = "1"''')
    module = ModuleType("long_launcher")
    module.__file__ = str(INTEGRATED)
    exec(compile(text,str(INTEGRATED),"exec"),module.__dict__)
    return module


def scripts(group, changes):
    files = h.extend(group)
    p = files["protocol.py"].decode()
    p = edit(p,"SOURCES=tuple(PINS)",f"PINS.update({json.dumps(changes,sort_keys=True)})\nSOURCES=tuple(PINS)")
    p = edit(p,'TIMED=("wide","hint")\nCHECK=("plain",*TIMED)',f"TIMED=CHECK={ARMS!r}\nLONG={LONG!r}")
    p = edit(p,"OUTPUTS=16","OUTPUTS=17")
    p = edit(p,"TARGETS=(2049,3585)","TARGETS=(4097,7169)")
    p = edit(p,"ctx=4096,batch=4096","ctx=8192,batch=8192")
    p = edit(p,'kind in ("smoke","check","time") and weights in ("mapped","repack") and type(avx2) is bool',
             'kind in ("check","time") and weights=="mapped" and avx2 is False')
    p = edit(p,'''    if arm=="hint":
        env["LLMCPU_KV512_PREFETCH"]="1"''',
             '''    env["LLMCPU_KV512_PREFETCH"]="1"
    if arm=="long":
        env["LLMCPU_KV512_LONG"]="1"''')
    p = edit(p,'    hinted=active and arm=="hint"','''    hinted=active
    need(events.count(LONG)==int(arm=="long"),"Unexpected long dispatch")''')
    # The initial 4,095-token request ends its prefill on a 255-ID microbatch.
    # Its first two singleton operations see exactly 4,096 and 4,097 keys.
    p = edit(p,'''                if active and n==2034 and pos==2048:
                    match(MARK)''',
             '''                if active and n==4095 and pos==4095:
                    match(MARK)
                if arm=="long" and n==4095 and pos==4096:
                    match(LONG)''')
    p = edit(p,'''            elif active and n==2049 and row["case"]["pair"]==-2 and i==0:
                match(MARK)''',
             '''            elif active and n==4095 and i==1:
                match(MARK)
            elif arm=="long" and n==4095 and i==2:
                match(LONG)''')
    p = edit(p,"wide_ms=median(a),hint_ms=median(b)","paired_ms=median(a),long_ms=median(b)")
    p = edit(p,"wide_first=median","paired_first=median")
    p = edit(p,"hint_first=median","long_first=median")
    files["protocol.py"] = p.encode()
    return files


def prompts(bank):
    # Reuse only the initial BOS. The two branch tokens force precise rollbacks.
    doc = bank["directory"]
    head = doc + doc[1:257]
    def fill(prefix, n, question):
        suffix = bank[str(question)]
        left = n-len(prefix)-len(suffix)
        need(0<left<len(doc),"Directory fill size")
        return prefix+doc[1:1+left]+suffix

    guard = fill(head+bank["A"],4095,2033)
    first = fill(head+bank["B"],4096,2048)+bank["newline"]
    second = fill(first[:4096]+bank["A"],7168,3584)+bank["newline"]
    for a,b,n in ((guard,first,3840),(first,second,4096)):
        need(a[:n]==b[:n] and a[n]!=b[n],"Ambiguous cached prefix")
    need(list(map(len,(guard,first,second)))==[4095,4097,7169],"Prompt geometry")
    return {4095:guard,4097:first,7169:second}


def schedule(p, kind):
    for place in (0,1):
        yield 4095,0,-2,place,ARMS[place]
    repeats = p.FIRST if kind=="time" else ()
    for n,common in ((4097,3840),(7169,4096)):
        for pair,first in enumerate((1,0,*repeats),-2):
            for place in (0,1):
                yield n,common if pair==-2 else n-1,pair,place,ARMS[first^place]


@contextmanager
def driver():
    live = adapter()
    with h.archive("spread") as a:
        meta, groups = a.b.check()
        reference, key, item = h.control(3,"mapped",False,a,meta,groups)
        changes = live.PINS | PINS
        files = scripts(groups[3],changes)
        with a.b.runtime({3:files},meta["sources"] | h.CHANGES | changes) as runtime:
            p, serve = runtime[3]
            base_tools, base_controls, base_point = p.tools,p.controls,p.point
            def bank(ids):
                p.eq(ids,reference["bank"],"Changed published input IDs")
                return prompts(ids)
            def point(*step):
                case = base_point(*step)
                if case["pair"]==-2 and case["cached"]:
                    case["uid"] = case["uid"].replace("-full","-extend")
                return case
            p.prompts = bank
            p.point = point
            p.schedule = lambda kind:schedule(p,kind)
            p.flags = lambda layout:live.FLAGS.copy()
            p.controls = lambda cfg,arm:base_controls(cfg,arm) | live.DEFAULTS
            p.tools = lambda:base_tools() | {
                "long.py":p.digest(Path(__file__)),"integrated/live.py":p.digest(INTEGRATED),
                "hint.py":p.digest(Path(h.__file__)),"bank/"+key+".json":item["json"]["sha256"],
            }
            serve.start = lambda *args:live.launch(p,*args)
            yield p,serve,reference["bank"]


def verify(p, doc, server_sha, kind, proof=None):
    need(p.valid(server_sha),"Expected binary SHA-256")
    p.eq(doc["server_sha256"],server_sha,"Wrong server")
    p.eq(doc["settings"],p.config(kind,"mapped",False),"Unexpected phase or dispatch")
    p.verify(doc,proof)
    size,submitted,cached = TOTALS[kind]
    need(len(doc["rows"])==size*2,"Wrong request count")
    for arm in ARMS:
        p.eq(doc["launches"][arm]["counts"],dict(n_decode_total=size*17,tokens_predicted_total=size*17,
             prompt_tokens_total=submitted,prompt_tokens_cached_total=cached),"Wrong server work")
    if kind=="time":
        verify(p,p.read(proof),server_sha,"check")
    return doc


def show(p, serve, doc, raw):
    print("Server",doc["server_sha256"],"CPUs",p.CPUS,"16 singleton steps per request")
    for arm in ARMS:
        launch = doc["launches"][arm]
        print(arm,"status",launch["exit_status"],"paired",launch["events"].count(p.MARK),
              "prefetch",launch["events"].count(h.HINT),"long",launch["events"].count(LONG),
              json.dumps(launch["counts"],sort_keys=True))
    serve.show(doc,raw)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit"))
    cli.add_argument("--repo",type=Path,default=ROOT/"local-runs/index-check/long91")
    cli.add_argument("--binary",type=Path)
    cli.add_argument("--server-sha",required=True)
    cli.add_argument("--proof",type=Path)
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    audit = args.action=="audit"
    if audit:
        args.action = "time" if args.proof else "check"
    need((args.action=="time")==bool(args.proof),"Only timing takes a score proof")
    with driver() as (p,serve,_):
        proof = args.proof.read_bytes() if args.proof else None
        if args.proof:
            verify(p,p.read(proof),args.server_sha,"check")
        if audit:
            raw = args.out.read_bytes()
            doc = p.read(raw)
        else:
            need(args.out.parent.is_dir() and not args.out.exists() and not args.out.is_symlink(),"Fresh report path")
            args.binary = args.binary or args.repo/"build/linux/bin/llama-server"
            args.weights, args.avx2 = "mapped",False
            doc = serve.capture(args,proof)
            doc["summary"] = p.evaluate(doc,proof)
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        verify(p,doc,args.server_sha,args.action,proof)
        if not audit:
            with args.out.open("xb") as stream:
                stream.write(raw)
        show(p,serve,doc,raw)


if __name__=="__main__":
    main()
