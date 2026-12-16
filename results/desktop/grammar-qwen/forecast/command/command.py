"""Check and time the Qwen JSON list command against the 15-token schema preset."""
from argparse import ArgumentParser
import gzip
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import select
import signal
from statistics import median
import subprocess as sp
import sys
from tempfile import TemporaryFile
from time import monotonic_ns
from unittest.mock import patch
from hashlib import sha256

HERE = Path(__file__).resolve().parent
STUDY = Path("results/desktop/grammar-qwen/forecast/serve")
ROOT = next(r for r in HERE.parents if (r/STUDY/"schema_protocol.py").is_file())
PRIOR = ROOT/STUDY
SCHEMA = "tests/qwen/string-list.json"
ORIGINAL = {
    "qwen3-0.6b":("q3","f77efb36d251840f4c73f297486f33fe64f2cb200aa900075426029b8c184d3e"),
    "qwen2.5-1.5b":("q2","2157263d927657b9e11e6d9eca99cf77343e7712c15f3608dda8a557fbabcb79"),
}
ORDER = ("AB","BA","BA","AB")
ARMS = {"A":"schema","B":"both"}
ENV = dict(LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1",LLMCPU_REPORT_COMMAND="1")
POOL = dict(threads=3,mask="0x15",strict=False,min_tokens=2,expert_rows=0,matrix_rows=0,expert_strip=0)
STATUS = " Schema forecast proposed an early list prefix and wider batches."


def load(name,h):
    path = PRIOR/(name+".py")
    if sha256(path.read_bytes()).hexdigest()!=h:
        raise ValueError("Different Qwen source controller "+name)
    spec = spec_from_file_location("list_"+name,path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p = load("schema_protocol","cb5e6c5289106350d3d33a515c17d4a471177cc4f94e5f3b6e6150b1000743b8")
with patch.dict(sys.modules,{"schema_protocol":p}):
    runner = load("run","35bc4ae4dc15e28dab079124aa026de4db36c57eb5eac67a6e3921d997cc7f27")
need, digest, encode = p.need,p.digest,p.encode


def reference(model):
    k,h = ORIGINAL[model]
    data = (PRIOR/"raw"/("schema108-"+k+"-proof.json.gz")).read_bytes()
    pins = (PRIOR/"launch.sha256").read_bytes()
    need(digest(data)==h and digest(pins)=="e7c302007e2fc1fca650a98e9b0ffa794cd47b55e6ac8a288e2cf8ae14325dd3",
         "Changed direct control")
    doc = p.validate(gzip.decompress(data),pins)
    cfg = doc["config"]
    block, = doc["rounds"]
    answer = p.audit_run(cfg,"proof","direct",block["runs"]["direct"],block["cases"])["list"]
    need(cfg["model"]==model and answer["strict"],"Different control or incorrect JSON answer")
    return answer


def manifest(source):
    old = runner.manifest(source)
    need(json.loads((source/SCHEMA).read_bytes())==p.TASKS["list"][1],"Require the original string-list schema")
    rows = old.decode().splitlines()
    rows.extend((runner.sha(source/SCHEMA)+"  "+SCHEMA,runner.sha(Path(__file__))+"  driver/command.py"))
    return ("\n".join(sorted(rows,key=lambda line:line.split("  ",1)[1]))+"\n").encode()


def config(model,pins):
    data = p.config(model,pins)
    files = {k:h for h,k in (s.split("  ",1) for s in pins.decode().splitlines())}
    need(files["driver/command.py"]==runner.sha(Path(__file__)) and files[SCHEMA]==runner.sha(ROOT/SCHEMA),
         "Command driver or schema changed")
    need(pins=="".join(h+"  "+k+"\n" for k,h in sorted(files.items())).encode(),"Manifest order")
    return data | dict(reference=ORIGINAL[model][1],env=ENV)


def args_for(model,arm):
    args = ["scripts/local.py",model,p.TASKS["list"][0],"--schema",SCHEMA,
            "--ctx","2048","--steps","256","--threads","3","--mask","0x15",
            "--batch-threads","3","--batch-mask","0x15","--ubatch-size","512"]
    return args+(["--schema-forecast"] if arm=="B" else
                 ["--draft","schema","--draft-tokens","15","--weights","mapped"])


def verify_scores(cfg,tests,direct):
    need(set(tests)==set(ARMS),"Missing diagnostic arm")
    result = {}
    for arm,setting in ARMS.items():
        row = p.audit_run(cfg,"proof",setting,tests[arm],["list"])["list"]
        need(row["identity"]==direct["identity"] and row["rows"]==direct["rows"] and row["strict"],
             "Different direct answer, IDs, termination or committed scores")
        proposal = row["proposal"]
        used = row["selected"]
        need(proposal["accepted"]>0 and all((used[key]>0)==(arm=="B") for key in ("seed","wide")),
             "Missing early or wide accepted proposals")
        need(any(t[1]=="source" for t in proposal["trace"]) or arm=="B","Missing legacy source proposals")
        result[arm]=row
    return result


def describe(observed):
    ref = observed["B"]
    proposal = ref["proposal"]
    return dict(prompt=len(ref["identity"]["prompt"]),output=len(ref["identity"]["output"]),
                fp32=len(ref["rows"])*p.VOCAB,accepted=proposal["accepted"],offered=proposal["offered"],
                width=max(t[3] for t in proposal["trace"]),**ref["selected"])


def trace(proposal):
    lines = []
    for _,kind,n,_ in proposal["trace"]:
        if kind in ("seed","wide"):
            lines.append(f"llmcpu schema {kind} {n}")
        if kind!="literal":
            lines.append(f"llmcpu schema source {n}")
        lines.append(f"llmcpu schema draft {n}")
    return lines


def turn(row,model,arm,ref):
    need(row["arm"]==arm and row["argv"]==args_for(model,arm) and row["exit"]==0,"CLI invocation")
    need(row["status"]==([model+STATUS] if arm=="B" else []),"Unexpected forecast status")
    report = row["report"]
    reply = report["chat"]
    identity = ref["identity"]
    need(report["weights"]=="mapped" and report["batch"]==POOL,"Different worker pools or weights")
    need(reply["text"]==identity["text"] and row["stdout"]==reply["text"]+"\n" and
         reply["finish"]==identity["stop"]=="stop","Changed stdout or stop")
    t = reply["timings"]
    prop = ref["proposal"]
    need((t["prompt_n"],t.get("cache_n",0),t["predicted_n"],t["draft_n"],t["draft_n_accepted"])==
         (len(identity["prompt"]),0,len(identity["output"]),prop["offered"],prop["accepted"]),
         "Different inputs or generated work")
    lines = report["evidence"]
    need([s for s in lines if s.startswith(p.SCHEMA)]==trace(prop),"Wrong early, wide or literal proposals")
    need(lines.count("llmcpu checked grammar head "+model)==1 and "llmcpu verification order 15" in lines
         and any("AVX-512 VNNI" in s for s in lines) and not any(s.startswith(
         ("using device CUDA","llmcpu grammar ",p.SCORE,p.DELIVER)) for s in lines),"Wrong dispatch")
    start,first,end = row["clock_ns"]
    need(all(type(x) is int for x in (start,first,end)) and 0<start<first<=end,"CLI clock")
    ttft,visible,wall,gap = (reply[k] for k in ("ttft_s","visible_s","wall_s","chunk_gap_max_ms"))
    need(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in
             (report["setup_s"],ttft,visible,wall,gap)) and ttft<=visible<=wall
         and gap<=wall*1000 and report["setup_s"]+wall<=(end-start)/1e9,"Inconsistent intervals")
    return dict(stdout_ms=(first-start)/1e6,command_ms=(end-start)/1e6,
                visible_ms=visible*1000,request_ms=wall*1000,gap_ms=gap)


def compare(pairs,key):
    a,b = ([pair[k][key] for pair in pairs] for k in "AB")
    ratios = [x/y for x,y in zip(a,b,strict=True)]
    return dict(a_ms=median(a),b_ms=median(b),ratios=ratios,median=median(ratios),
                a_first=median((ratios[0],ratios[3])),b_first=median(ratios[1:3]),
                combined=sum(a)/sum(b),wins=sum(v>1 for v in ratios))


def analyze(doc,pins,proof):
    model = doc["model"]
    cfg = config(model,pins)
    need(doc["config"]==cfg and doc["phase"]==("time" if proof else "check") and
         doc["proof_sha256"]==(digest(proof) if proof else None),"Mismatched proof or inputs")
    if proof:
        parent = validate(proof,pins)
        need(parent["model"]==model and doc["scores"] is None,"Wrong timing reference")
        scores = parent["scores"]
    else:
        scores = doc["scores"]
    refs = verify_scores(cfg,scores,reference(model))
    need(doc["reference"]==describe(refs),"Changed verification summary")
    order = ORDER if proof else ("AB",)
    end = 0
    pairs = [{} for _ in order]
    for i,(row,arm) in enumerate(zip(doc["runs"],"".join(order),strict=True)):
        need(row["clock_ns"][0]>=end,"Overlapping processes")
        pairs[i//2][arm] = turn(row,model,arm,refs[arm])
        end = row["clock_ns"][-1]
    return {key:compare(pairs,key) for key in pairs[0]["A"]} if proof else {}


def validate(raw,pins,proof=None):
    doc = p.parse(raw)
    need(encode(doc["summary"])==encode(analyze(doc,pins,proof)),"Unexpected timing summary")
    return doc


def console(doc):
    rows = [f'{doc["phase"]} {doc["model"]} '+doc["config"]["server_sha256"],
            "Reference "+encode(doc["reference"]).decode().rstrip()]
    for k,row in sorted(doc["summary"].items()):
        rows.append(f'{k} {row["a_ms"]:.3f} {row["b_ms"]:.3f} {row["median"]:.4f}x {row["wins"]}/4')
    rows.append("PASS "+digest(encode(doc)))
    return ("\n".join(rows)+"\n").encode()


def invoke(source,model,row):
    # Only stdout is piped. Log lines cannot block delivery of the first byte.
    argv = args_for(model,row["arm"])
    row.update(argv=argv)
    env = dict(ENV,PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    with TemporaryFile() as log:
        start = monotonic_ns()
        proc = sp.Popen([sys.executable,"-B",*argv],env=env,cwd=source,stdin=sp.DEVNULL,
                        stdout=sp.PIPE,stderr=log,start_new_session=True,bufsize=0)
        try:
            need(select.select([proc.stdout],[],[],120)[0],"CLI did not respond")
            byte = proc.stdout.read(1)
            first = monotonic_ns()
            tail,_ = proc.communicate(timeout=120)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
        end = monotonic_ns()
        row.update(clock_ns=[start,first,end],exit=proc.returncode,stdout=(byte+tail).decode())
        log.seek(0)
        lines = log.read().decode(errors="replace").splitlines()
    row["status"] = [s for s in lines if s.startswith(model+" ")]
    row["report"], = [json.loads(s.removeprefix("LLMCPU_RESULT ")) for s in lines if s.startswith("LLMCPU_RESULT ")]


def collect(a,pins,proof):
    source = a.source.resolve(strict=True)
    need(manifest(source)==pins,"Changed inputs")
    cfg = config(a.model,pins)
    prior = validate(proof,pins) if proof else None
    need(not prior or prior["model"]==a.model,"Different proof model")
    sys.path.insert(0,str(source/"scripts"))
    import local
    need(local.ROOT==source,"Wrong launcher")
    model = local.resolve_model(a.model)
    need(model.samefile(source/"models"/a.model/cfg["filename"]),"Different model path")
    rejected = a.out.with_suffix(".rejected.json")
    need(not os.path.lexists(rejected) and not os.path.lexists(a.out),"Fresh paths required")
    doc = dict(model=a.model,phase=a.action,config=cfg,proof_sha256=digest(proof) if proof else None,
               runs=[],scores=None if prior else {})
    try:
        with runner.inputs(source,model,cfg,runner.manifest(source)) as check:
            if not prior:
                for arm,kind in ARMS.items():
                    check()
                    doc["scores"][arm]=runner.launch(local,model,cfg,"proof",kind,["list"])
            refs = verify_scores(cfg,prior["scores"] if prior else doc["scores"],reference(a.model))
            doc["reference"]=describe(refs)
            for arm in ("".join(ORDER) if proof else "AB"):
                check()
                row = dict(arm=arm)
                doc["runs"].append(row)
                invoke(source,a.model,row)
                turn(row,a.model,arm,refs[arm])
            check()
        need(manifest(source)==pins,"Inputs changed")
        doc["summary"]=analyze(doc,pins,proof)
        raw=encode(doc)
        validate(raw,pins,proof)
    except Exception as ex:
        runner.publish(rejected,encode(dict(doc,error=str(ex))))
        raise
    runner.publish(a.out,raw)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","preflight","check","time","audit"))
    cli.add_argument("--source",type=Path)
    cli.add_argument("--server-sha")
    cli.add_argument("--model",choices=tuple(ORIGINAL))
    cli.add_argument("--pins",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--proof",type=Path)
    a = cli.parse_args()
    if a.action in ("prepare","preflight"):
        need(a.source and not a.proof and not a.out,"Manifest options")
        source = a.source.resolve(strict=True)
        pins = manifest(source)
        for model in ORIGINAL:
            cfg = config(model,pins)
            need(a.server_sha==cfg["server_sha256"],"Server hash")
            reference(model)
        if a.action=="prepare":
            runner.publish(a.pins,pins)
        need(a.pins.read_bytes()==pins,"Launch files changed")
        print("PASS both original references, source and server",digest(pins))
        return
    pins = a.pins.read_bytes()
    proof = a.proof.read_bytes() if a.proof else None
    need(a.out and (a.action=="audit" or (a.source and a.model and (a.action=="time")==bool(proof))),
         "Supply source and model, plus the check for timing")
    if a.action!="audit":
        collect(a,pins,proof)
    doc=validate(a.out.read_bytes(),pins,proof)
    need(not a.model or doc["model"]==a.model,"Wrong model")
    sys.stdout.buffer.write(console(doc))


if __name__=="__main__":
    main()
