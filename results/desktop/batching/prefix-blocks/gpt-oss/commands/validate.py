"""Verify the actual GPT-OSS batch_prompts.py output and paired command clocks offline."""
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/document-alignment/staff.csv").is_file())
SUITE = HERE.parent
if not (SUITE/"integrated/cases.py").is_file():
    SUITE = ROOT/"local-runs/oss-prefix57"
PINS = {
    "integrated/cases.py":"700037f09e2af6e9d0d629339cb26357b94f93e00e80417c3a08fdb6ff3154ec",
    "integrated/source.json":"5e75b7232458412f4ebfa304660078a856dc9e32b23fbb648001521f427e0edc",
    "integrated/gate.py":"18a30ca59623d4967d4d25bcaf5bac8fe9c7319aea9dafdb3ef90227022a9c9b",
    "pilot/audit.py":"9470d7941f9d85c41c39a86ea19826767848695a0b61ab593664c67887170af2",
}
for name,pin in PINS.items():
    if sha256((SUITE/name).read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed input "+name)
sys.path.insert(0,str(SUITE/"integrated"))
import cases
from cases import a
import gate

need, equal = a.need, a.equal
MODEL = "gpt-oss-20b"
FILENAME = "gpt-oss-20b-MXFP4.gguf"
SERVER = gate.SERVER
CPUS = [0,2,4]
ENV = dict(LLMCPU_AVX512="1",LLMCPU_VNNI="1",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
COMMAND = "scripts/batch_prompts.py"
A, B = "--recompute-prefix", "--reuse-prefix"
SCENARIOS = {"smoke":"chat", "raw":"directory", "chat":"chat"}
STEPS = {"smoke":4, "raw":8, "chat":96}
NAMES = {"directory":["Amina","Bruno","Clara","Jacob","Fatima"], "chat":["sum1","sum2","difference"]}
FIELDS = ["id","response","stop","prompt_tokens","generated_tokens"]
STOPS = ("limit","eos","word")


def digest(raw):
    return sha256(raw).hexdigest()


def payload(case,staff):
    scenario=SCENARIOS[case]
    rows=zip(NAMES[scenario],cases.texts(scenario,staff),strict=True)
    return "".join(json.dumps(dict(id=k,prompt=q),ensure_ascii=False,separators=(",",":"))+"\n"
                   for k,q in rows).encode()


def order(n):
    need(type(n) is int and n in (0,4,8),"Use an untimed check, four or eight pairs")
    return [(A,B) if i%8 in (0,3,5,6) else (B,A) for i in range(n or 1)]


def argv(meta,arm):
    return ["-BS","-X","utf8",COMMAND,MODEL,"--threads","3","--mask","0x15","--slots","1",
            "--ctx","2048","--weights","mapped","--steps",str(meta["steps"]),arm]+(
               ["--raw"] if meta["case"]=="raw" else [])


def proof_data(case,path,staff,server):
    need(case!="smoke" and path is not None,"Full workloads require a scored reference")
    doc,h=gate.validate(path,staff)
    result=doc["result"]
    need(result["passed"] and result["scenario"]==SCENARIOS[case],"Wrong or failed score proof")
    need(doc["meta"]["server_sha256"]==server and len(result["lengths"])==len(NAMES[SCENARIOS[case]]),
         "Score executable or question count")
    credit=512 if case=="raw" else 256
    need(result["cache_n"]==[0]+[credit]*(len(result["lengths"])-1),"Missing aligned prefix in proof")
    records=[]
    for row in doc["launches"][0]["rows"]:
        records.append(dict(prompt=len(row["payload"]["prompt"]),outputs=row["counts"]["predicted_n"],
                            stop=row["final"]["stop_type"],response_sha256=row["text_sha256"]))
    return dict(sha256=h,cache_n=result["cache_n"],ignore_eos=case=="raw",reference=records)


def metadata(case,n,server=SERVER,proof=None,staff=ROOT/a.FIXTURE):
    need(case in SCENARIOS and (case!="smoke" or n==0),"Unknown profile or timing without a full workload")
    need(type(server) is str and re.fullmatch("[0-9a-f]{64}",server),"Server SHA-256")
    order(n)
    data=payload(case,staff)
    evidence=proof_data(case,proof,staff,server) if proof else None
    need(not n or evidence is not None,"Timing requires an exact proof")
    scripts={k:h for k,h in gate.SOURCE["files"].items() if k.startswith("scripts/")}
    return dict(case=case,pairs=n,steps=STEPS[case],server_sha256=server,model=MODEL,
                model_file=FILENAME,model_sha256=a.MODEL,model_bytes=a.BYTES,staff_sha256=a.STAFF,
                scripts=scripts,fixture_sha256=PINS,tree=gate.SOURCE["tree"],stdin_sha256=digest(data),
                drivers={k:digest((HERE/k).read_bytes()) for k in ("run.py","stream.py","validate.py")},env=ENV,
                stdin_bytes=len(data),workers=CPUS,mask="0x15",slots=1,threads=3,context=2048,
                layout="mapped",block=256,clock="perf_counter_ns" if n else "disabled",evidence=evidence)


def serialize(rows,meta):
    case=meta["case"]
    names=NAMES[SCENARIOS[case]]
    need(type(rows) is list and len(rows)==len(names),"Incomplete or extra output")
    width=512 if case=="raw" else 256
    for i,(row,name) in enumerate(zip(rows,names,strict=True)):
        need(type(row) is dict and list(row)==FIELDS and row["id"]==name and type(row["response"]) is str,
             "CLI field types, sequence or names")
        count,limit,stop,n=row["generated_tokens"],meta["steps"],row["stop"],row["prompt_tokens"]
        need(type(count) is int and 1<=count<=limit and stop in STOPS and (stop!="limit" or count==limit),
             "Wrong completion length or stop")
        need(type(n) is int and width<n and n+limit+2<=2048 and n+count-1-width<=256,
             ("Context or prior tail exceeds the expected reusable range",name,n,count))
        if meta["evidence"]:
            expected=meta["evidence"]["reference"][i]
            need(n==expected["prompt"],"Prompt length differs from scored input")
            if case=="chat":
                equal([count,stop,digest(row["response"].encode())],
                      [expected["outputs"],expected["stop"],expected["response_sha256"]],
                      "Chat answer, length or natural stop differs from proof")
    return "".join(json.dumps(r,allow_nan=False)+"\n" for r in rows).encode()


def parse(data,meta):
    rows=[a.parse(line) for line in data.splitlines()]
    need(serialize(rows,meta)==data,"CLI bytes do not match canonical JSON Lines")
    return rows


def launch(meta,arm,pair,raw,total,arrivals):
    if meta["pairs"]:
        n=len(NAMES[SCENARIOS[meta["case"]]])
        need(type(total) is int and 0<total<2**63 and type(arrivals) is list and len(arrivals)==n
             and all(type(t) is int and 0<t<=total for t in arrivals)
             and all(y>x for x,y in zip(arrivals,arrivals[1:])),"Missing, coalesced or invalid arrival")
    else:
        need(total is None and arrivals is None,"Unexpected smoke timers")
    return dict(pair=pair,arm=arm,argv=argv(meta,arm),elapsed_ns=total,arrivals_ns=arrivals,
                stdout_sha256=digest(raw),stdout_bytes=len(raw),stderr_bytes=0,status=0)


def line(record):
    t=record["arrivals_ns"]
    clocks=f'{t[0]} {t[-1]} {record["elapsed_ns"]} ns' if t else "untimed"
    return f'{record["pair"]} {record["arm"]} {clocks} {record["stdout_sha256"]}'


def encode(doc):
    return (json.dumps(doc,indent=2,allow_nan=False)+"\n").encode()


def compare(groups,get):
    before=[get(g[A]) for g in groups]
    after=[get(g[B]) for g in groups]
    ratios=[x/y for x,y in zip(before,after,strict=True)]
    first=[next(iter(g)) for g in groups]
    def split(arm):
        return median(v for v,k in zip(ratios,first,strict=True) if k==arm)
    return dict(recompute_s=median(before)/1e9,reuse_s=median(after)/1e9,
                paired=median(ratios),ratios=ratios,wins=sum(v>1 for v in ratios),
                recompute_first=split(A),reuse_first=split(B),
                blocks=[sum(before[i:i+2])/sum(after[i:i+2]) for i in range(0,len(groups),2)],
                saved_s=median(x-y for x,y in zip(before,after,strict=True))/1e9)


def summary(meta,rows,launches):
    result=dict(prompt_tokens=sum(r["prompt_tokens"] for r in rows),
                generated_tokens=sum(r["generated_tokens"] for r in rows),
                stops={k:sum(r["stop"]==k for r in rows) for k in STOPS})
    if meta["pairs"]:
        groups=[{arm:launches[2*i+j] for j,arm in enumerate(pair)} for i,pair in enumerate(order(meta["pairs"]))]
        result.update(command=compare(groups,lambda r:r["elapsed_ns"]),
                      first=compare(groups,lambda r:r["arrivals_ns"][0]),
                      last=compare(groups,lambda r:r["arrivals_ns"][-1]),
                      following=compare(groups,lambda r:r["arrivals_ns"][-1]-r["arrivals_ns"][0]))
    return result


def verify(doc,proof=None,server=SERVER,staff=ROOT/a.FIXTURE):
    a.keys(doc,"meta answers launches summary")
    meta=doc["meta"]
    equal(meta,metadata(meta["case"],meta["pairs"],server,proof,staff),"Model, input or launch settings")
    raw=serialize(doc["answers"],meta)
    pairs=order(meta["pairs"])
    records=doc["launches"]
    need(type(records) is list and len(records)==2*len(pairs),"Incomplete launches")
    for i,pair in enumerate(pairs):
        for j,arm in enumerate(pair):
            record=records[2*i+j]
            equal(record,launch(meta,arm,i+1,raw,record["elapsed_ns"],record["arrivals_ns"]),
                  "Command, order, elapsed time or stdout changed")
    equal(doc["summary"],summary(meta,doc["answers"],records),"Paired timings, stop or token totals")
    return meta["case"]
