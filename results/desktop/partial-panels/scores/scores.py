"""Bit-for-bit mapped Qwen checker. Each arm starts a fresh, unwrapped process."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import struct
import subprocess

Q8, Q4 = "qwen3-0.6b", "qwen2.5-1.5b-q4-0"
MODELS = {
    Q8: ("Qwen3-0.6B-Q8_0.gguf", 639446688, "9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"),
    Q4: ("qwen2.5-1.5b-instruct-q4_0.gguf", 1066227232, "dcd819ff094852c38faba6873d8ff0c9d51eadb2844539e52042ae5d647bbfdb"),
}
SOURCE = dict(
    base="16acdd0e92cbfbad84db082af128b3660edfa7e621400ada35d5638a1afe9517",
    tree="8dc3c2c0694f3b1153e13cfaf9aafc981748e9a6db19be63e45b2e0081c8994c",
    patch_sha256="5ed52abc5173e2c8df6bcfb4a860d5d740a9fcdb5d13ae0f1c2881d00dc43664",
    prior="522acd69fb19095d27988436a9ba377ac66cd4097f841fdd26bf48eebe56a384",
    upstream="88405c1afe4557e6e90e078650d94d61a3a568aa",
    files={
        "src/desktop/CMakeLists.txt": "1ad4363e634258774d6735380e9116a8a40a66987a0a412b4eea4d26e5b9732f",
        "src/desktop/cpu.hpp": "840451227fec438ff08632b46d42b70ef449ac3eef2b1ca29e60422e166b6b20",
        "src/desktop/dispatch.cpp": "3313023a85644cc0df91eb89dd06847c1a815bbdf5932d30a831cec399ef0b66",
        "src/desktop/matrix.cpp": "ec9fe096463848b5c5ac361a6e283d52c9fecafb55dbf213b1ab23ea5049edb9",
        "src/desktop/matrix.inc": "a3c696c4c856149af9ad5d6485dd9edba34622bb093b319ca71784eafb97c97c",
        "src/desktop/q40raw.inc": "59e924ac0378096a5cb4a4f6d9115f3a6c26363fda48c1e3c3f6377f8369828c",
        "src/desktop/q8tile_512.hpp": "fc683fb6c9c932e6f0a6444a2deb8dbab0bf3e38d3738886247db4f2c3dbaf66",
        "src/desktop/rows.h": "55951e9fd47bcd6e6611d103253fc0775bf7f48bd525f1e275d016c9217e795b",
        "src/desktop/rows_512.hpp": "8697fdca99c0953805faed4a728458951a65dbdc960e357e82323d4aefa74a75",
        "tests/desktop_logits.cpp": "984dd7a9c6d24a654925cbc5788c2ee58e712fe6777448bbe2b35a05bfd7735e",
        "tests/kquants.cpp": "3cff158cfeea7084937c1d17cb5c46aae82622ebe0b04c76b100573dbc5ea29b",
        "tests/q40raw.inc": "716568c7ad20ccd276eb5aa26fd7eddea64cd761eb39150c4c307e2729d2888a",
        "tests/rows_512.inc": "9f538ef3aa3ef7a5057d2d55d197b30926af01691c6d896262531555a017770b",
    })
KNOWN = {
    "reference": "c55f4edd203907fb8c3a310a4764e480faac8a2702c26674c517305adb9162c5",
    "prior": "1126cb2ed0d3ed72443207d9b6865b94b953e48921d2ef81f3f724cf9655e653",
}
ARMS = ("reference", "prior", "off", "on")
WIDTH = 151936
WIDE = (11,12,13,14,15,16,27,28,29,30,31,32,44,47,60,63)
SUITES = {"pilot": (("all",28), ("all",31)),
          "expanded": tuple(("all",n) for n in WIDE) + tuple(("prefix",n) for n in (15,27,28,29,30,31,32,47))}
ENV = dict(LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="512",
           LLMCPU_REPLAY_MASK="0x15", LLMCPU_REPLAY_BATCH_MASK="0x15", LLMCPU_REPLAY_STRICT="1")
# Suffix of the published Q4_0 128-token database prompt, shared by the two Qwen vocabularies.
BASIS = (220,17,20,24,9829,624,2859,220,16,22,1349,220,17,24,23,6978,504,52069,220,21,
         304,220,17,24,17,9829,624,2859,220,16,23,1349,220,18,16,20,6978,504,52069,220,
         22,304,220,18,17,22,9829,624,7985,264,14976,8474,311,23890,74468,6301,
         19556,304,264,4625,13,81917,1817,3019,323,2924,14175,10295,382,32,14976,8474)
# Q8_0's earlier workload generated a different query number at 27–31 and 32.
SHORT = (220,20,304,220,17,23,9829,624) + BASIS[-24:]
FULL = (52069,220,21,304,220,18,24,9829,624) + BASIS[-24:]
Q8_EVENT = "llmcpu Q8_0 partial prompt AVX-512 VNNI"
Q4_EVENT = "llmcpu Q4_0 padded prompt AVX-512 VNNI"
SPLIT_EVENT = "llmcpu Q4_0 padded x2 AVX-512 VNNI"
UPSTREAM = "llmcpu checker upstream b13171"
MAPPED = "llmcpu checker repack disabled"


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1<<20), b""):
            h.update(block)
    return h.hexdigest()


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def valid_hash(x):
    return isinstance(x,str) and re.fullmatch("[0-9a-f]{64}",x)


def encode(tokens):
    return struct.pack(f"<{len(tokens)}i",*tokens)


def workload(model,kind,n):
    # One leading token precedes an N-wide graph with every logit row requested.
    # A normal prefix instead uses N tokens and eight fixed one-token continuations.
    if kind=="prefix":
        return 1,n,8,encode(BASIS[-n-8:])
    ids = SHORT if model==Q8 and n<=31 else FULL if model==Q8 and n==32 else BASIS
    return n,1,n,encode(ids[-n-1:])


def settings(model,mode):
    flag = "LLMCPU_Q8_TAIL" if model==Q8 else "LLMCPU_Q40_TAIL"
    return dict(threads=3,batch_threads=3,cpus=[0,2,4],gpu_layers=0,repack=False,
                common=ENV,overrides={"reference":{},"prior":{},"off":{flag:"0"},"on":{flag:str(mode)}})


def expected(model,mode,n,arm):
    if arm!="on" or not 28<=n<=31:
        return set()
    if model==Q8:
        return {Q8_EVENT}
    return {tag for bit,tag in ((1,Q4_EVENT),(2,SPLIT_EVENT)) if mode & bit}


def traces(model,mode,n,arm,replay,lines):
    need(isinstance(lines,list) and all(isinstance(x,str) and x.startswith("llmcpu ") for x in lines)
         and lines==sorted(set(lines)), "Unexpected trace format")
    found = set(lines)
    need({MAPPED,replay}<=found, "Missing mapped replay")
    if arm=="reference":
        need(found=={UPSTREAM,MAPPED,replay}, "Wrong b13171 reference")
        return
    need(UPSTREAM not in found and not any(x.endswith(" stock") for x in found), "Unexpected stock path")
    target = expected(model,mode,n,arm)
    active = {x for x in found if " padded " in x or " partial prompt " in x}
    need(active==target, f"PP{n} {arm} expected {target}, observed {active}")
    if model==Q4:
        for group,want in ((1,n%32>=16 and SPLIT_EVENT not in target),(2,n>=32)):
            marker = f"llmcpu Q4_0 split prompt x{group} AVX-512 VNNI"
            need((marker in found)==want, f"PP{n} {arm} regular split x{group}")
    if not target or (model==Q4 and Q4_EVENT not in target):
        product = "Q8_0 " if model==Q8 else "Q4_0 raw "
        suffix = "rows" if n<16 else ("16-token prompt" if model==Q8 else "prompt")
        need("llmcpu "+product+suffix+" AVX-512 VNNI" in found, f"PP{n} {arm} missing ordinary product")


def parse(raw,prefix,positions,ids):
    stride = 8+4*WIDTH
    first = 4*prefix+12
    need(len(raw)==first+positions*stride and raw[:4*prefix]==ids[:4*prefix], "Stream size or replay prefix")
    need(struct.unpack_from("<3i",raw,4*prefix)==(0x4c435055,WIDTH,positions), "Checker header")
    scores = sha256()
    tops = []
    for i in range(positions):
        off = first+i*stride
        token,top = struct.unpack_from("<ii",raw,off)
        need(0<=top<WIDTH and token==struct.unpack_from("<i",ids,4*(prefix+i))[0], "Input ID or winner")
        tops.append(top)
        scores.update(memoryview(raw)[off+8:off+stride])
    return dict(top=tops, top_sha256=sha256(encode(tops)).hexdigest(), logits_sha256=scores.hexdigest(),
                stream_sha256=sha256(raw).hexdigest())


def fixed(model,kind,n):
    verify,prefix,count,ids = workload(model,kind,n)
    return dict(kind=kind,n=n,verify=verify,prefix=prefix,positions=count,width=WIDTH,logits=WIDTH*count,
                prefix_sha256=sha256(ids[:4*prefix]).hexdigest(),input_sha256=sha256(ids[4*prefix:]).hexdigest())


def compare(model,mode,tools,gguf,kind,n):
    verify,prefix,count,ids = workload(model,kind,n)
    config = settings(model,mode)
    reference,events = None,{}
    record = fixed(model,kind,n)
    for arm in ARMS:
        binary = tools[arm if arm in ("reference","prior") else "candidate"]
        cmd = [binary,gguf,"3","3",str(verify),str(prefix),str(count),"--replay"]
        env = dict(PATH=os.environ["PATH"],LC_ALL="C",**ENV,**config["overrides"][arm])
        run = subprocess.run(cmd,env=env,input=ids,capture_output=True,timeout=240)
        log = run.stderr.decode(errors="replace")
        need(run.returncode==0,f"{arm} {kind} N={n} exited {run.returncode}\n"+log[-1800:])
        lines = [s for s in log.splitlines() if s.startswith("llmcpu ")]
        need(lines.count(MAPPED)==lines.count(f"llmcpu replay {prefix} {count}")==1, "Wrong number of replays")
        events[arm] = sorted(set(lines))
        try:
            traces(model,mode,n,arm,f"llmcpu replay {prefix} {count}",events[arm])
        except ValueError as e:
            raise ValueError(f"{e}\n{events[arm]}") from e
        if reference is None:
            reference = run.stdout
            record.update(parse(reference,prefix,count,ids))
        else:
            need(reference==run.stdout,f"{arm} {kind} N={n} differs from upstream")
        del run
    print(f"{model} mode {mode} {kind} N={n} matched {WIDTH*count:,} scores per comparison")
    return dict(record,evidence=events)


def check_build(hashes):
    need(isinstance(hashes,dict) and set(hashes)=={"reference","prior","candidate"} and
         all(valid_hash(h) for h in hashes.values()) and len(set(hashes.values()))==3 and
         all(hashes[k]==v for k,v in KNOWN.items()),"Checker identity mismatch")


def metadata(model,mode,suite,hashes):
    need(model in MODELS and suite in SUITES and type(mode) is int and
         mode in ((1,) if model==Q8 else (1,2,3)), "Unexpected model, suite or mode")
    check_build(hashes)
    return dict(version=1,driver_sha256=digest(Path(__file__)),source=SOURCE,model=model,mode=mode,suite=suite,
                model_sha256=MODELS[model][2],checker_sha256=hashes,settings=settings(model,mode))


def canonical(obj):
    return json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False)


def fingerprint(doc):
    return sha256(canonical({k:v for k,v in doc.items() if k!="payload_sha256"}).encode()).hexdigest()


def validate(doc):
    model,mode,suite = doc["model"],doc["mode"],doc["suite"]
    meta = metadata(model,mode,suite,doc["checker_sha256"])
    need(doc.get("payload_sha256")==fingerprint(doc),"Damaged payload")
    need(canonical({k:v for k,v in doc.items() if k not in ("results","payload_sha256")})==canonical(meta),
         "Changed settings or identity")
    rows = doc["results"]
    need(type(rows) is list and len(rows)==len(SUITES[suite]), "Incomplete suite")
    for record,(kind,n) in zip(rows,SUITES[suite]):
        fields = fixed(model,kind,n)
        need(set(record)==set(fields)|{"top","top_sha256","logits_sha256","stream_sha256","evidence"} and
             canonical({k:record[k] for k in fields})==canonical(fields),"Wrong case or replay IDs")
        top = record["top"]
        need(type(top) is list and len(top)==record["positions"] and
             all(type(x) is int and 0<=x<WIDTH for x in top) and
             record["top_sha256"]==sha256(encode(top)).hexdigest(),"Argmax identity")
        need(valid_hash(record["logits_sha256"]) and valid_hash(record["stream_sha256"]),"Invalid digest")
        events = record["evidence"]
        need(set(events)==set(ARMS),"Missing comparison")
        for arm in ARMS:
            traces(model,mode,n,arm,f"llmcpu replay {record['prefix']} {record['positions']}",events[arm])
        need(events["off"]==events["prior"],"Disabled candidate changed dispatch")
        if not expected(model,mode,n,"on"):
            need(events["on"]==events["off"],"Control changed dispatch")
    return doc


def unique(pairs):
    obj = dict(pairs)
    need(len(obj)==len(pairs),"Repeated field")
    return obj


def audit(path):
    return validate(json.loads(Path(path).read_text(),object_pairs_hook=unique))


def collect(args):
    need(not args.out.exists(),"Use a fresh output file")
    need(sorted(os.sched_getaffinity(0))==[0,2,4],"Use taskset -c 0,2,4")
    files = {name:args.repo/name for name in SOURCE["files"]}
    tools = {key:path/"check-desktop-logits" for key,path in
             (("reference",args.reference_dir),("prior",args.prior_dir),("candidate",args.bin_dir))}
    name,size,h = MODELS[args.model]
    gguf = Path("models")/args.model/name
    paths = [Path(__file__),gguf,*files.values(),*tools.values()]
    before = [identity(p) for p in paths]
    need({k:digest(p) for k,p in files.items()}==SOURCE["files"],"Wrong candidate source")
    hashes = {k:digest(p) for k,p in tools.items()}
    mode = args.mode if args.mode is not None else (1 if args.model==Q8 else 3)
    report = metadata(args.model,mode,args.suite,hashes)
    need(gguf.stat().st_size==size and digest(gguf)==h,"Wrong mapped GGUF")
    report["results"] = [compare(args.model,mode,tools,gguf,*case) for case in SUITES[args.suite]]
    need(before==[identity(p) for p in paths],"A source, binary or model changed during replay")
    report["payload_sha256"] = fingerprint(report)
    validate(report)
    with args.out.open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    return audit(args.out)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("repo","bin-dir","prior-dir","reference-dir","out","audit"):
        p.add_argument("--"+name,type=Path)
    p.add_argument("--model",choices=MODELS)
    p.add_argument("--mode",type=int,choices=(1,2,3))
    p.add_argument("--suite",choices=SUITES)
    a = p.parse_args()
    if a.audit:
        need(sum(x is not None for x in vars(a).values())==1,"--audit takes only a receipt")
        result = audit(a.audit)
    else:
        if not all((a.repo,a.bin_dir,a.prior_dir,a.reference_dir,a.out,a.model,a.suite)):
            p.error("Supply all four source/binary directories, --model, --suite and --out")
        result = collect(a)
    cases = result["results"]
    total = sum(r["logits"] for r in cases)
    print(f"PASS {result['model']} mode {result['mode']} {result['suite']} "
          f"{len(cases)} cases, {len(cases)*4} launches, {total:,} FP32 values per arm")


if __name__=="__main__":
    main()
