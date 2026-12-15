"""Four matched launch pairs on pretokenized, independently verified raw or chat questions."""
from argparse import ArgumentParser
from copy import deepcopy
from hashlib import file_digest
import json
import math
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from time import perf_counter_ns as clock

import collect
import spec as p
from spec import eq,need,original as g
from collect import take

ORDER=("blocks","partial","partial","blocks","partial","blocks","blocks","partial")


def protocol(path,binary):
    is_fields=p.parse(path.read_bytes())["meta"]["profile"]=="fields"
    if is_fields:
        import fields
        scores,pin=fields.proof(path,binary)
    else:
        scores,pin=p.proof(path,binary)
    m,r=scores["meta"],scores["result"]
    need(r["passed"] and m["profile"] in (*p.NATURAL,"fields") and r["additional"]>0 and
         all(x<=y for x,y in zip(r["credit"]["blocks"],r["credit"]["partial"],strict=True)),
         "Require matched raw, chat or fields proof")
    return scores,dict(scores_sha256=pin,timer_sha256=p.sha(Path(__file__).read_bytes()),
                       source=m,order=list(ORDER),input_sha256=p.digest(scores["inputs"]))


def expected(scores,role):
    reference=deepcopy(scores["runs"][p.ROLES.index(role)])
    reference["controls"].pop("LLMCPU_TEST_SLOT_LOGITS")
    reference["trace"]=[s for s in reference["trace"] if not s.startswith("llmcpu slots ")]
    for item in reference["rows"]:
        item["scores"]=[]
    return reference


def check(row,scores,role):
    need(set(row)=={"run","setup_ns","times"},"Launch")
    run=row["run"]
    p.launch(run,scores["meta"],scores["inputs"],role,scores=False)
    eq(run,expected(scores,role),"Execution differs from score proof")
    setup=row["setup_ns"]
    need(type(setup) is int and setup>0,"Setup time")
    last=0
    prompt=decode=0
    arrivals=[]
    for timings,_ in zip(row["times"],run["rows"],strict=True):
        need(set(timings)=={"start_ns","end_ns","prompt_ms","predicted_ms"},"Clock fields")
        start,end=timings["start_ns"],timings["end_ns"]
        need(type(start) is int and type(end) is int and last<=start<end,"Request timestamps")
        need(last or start==0,"Sequence origin")
        pp,tg=timings["prompt_ms"],timings["predicted_ms"]
        need(all(type(t) in (int,float) and math.isfinite(t) and t>=0 for t in (pp,tg)) and pp>0 and
             (pp+tg)*1e6<=end-start+2e6,"Inconsistent model timing")
        last=end
        prompt+=pp
        decode+=tg
        arrivals.append(end/1e9)
    return dict(wall=last/1e9,setup=setup/1e9,setup_plus_wall=(last+setup)/1e9,
                prompts=prompt/1e3,decoding=decode/1e3,first=arrivals[0],second=arrivals[1],
                mean_completion=sum(arrivals)/len(arrivals))


def summarize(pairs,key):
    a,b=([pair[name][key] for pair in pairs] for name in ("blocks","partial"))
    ratios=[x/y for x,y in zip(a,b,strict=True)]
    ratio=median(ratios)
    return dict(blocks_s=median(a),partial_s=median(b),ratio=ratio,pairs=ratios,
                mad=median(abs(x-ratio) for x in ratios),wins=sum(x>1 for x in ratios),
                blocks_first=median([ratios[0],ratios[3]]),partial_first=median(ratios[1:3]))


def evaluate(doc,scores,identity):
    eq(doc["protocol"],identity,"Configuration")
    pairs=[]
    for i,(role,row) in enumerate(zip(ORDER,doc["launches"],strict=True)):
        if i%2==0:
            pairs.append({})
        pairs[-1][role]=check(row,scores,role)
    summary={key:summarize(pairs,key) for key in pairs[0]["blocks"] if all(
             min(pair[r][key] for r in ("blocks","partial"))>0 for pair in pairs)}
    return dict(profile=scores["meta"]["profile"],avx2=scores["meta"]["avx2"],pairs=pairs,summary=summary)


def launch(row,scores,role,local,model,server,scored=False):
    from unittest.mock import patch
    m=scores["meta"]
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    if scored:
        env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if role!="fresh":
        env["LLMCPU_PREFIX_BLOCKS"]="1"
    if role=="partial":
        env["LLMCPU_PREFIX_PARTIAL"]=p.ALIAS
    if m["avx2"]:
        env.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    run=dict(role=role,rows=[])
    row.update(run=run,times=[])
    popen=subprocess.Popen
    def command(cmd,*a,**kw):
        need(cmd[:3]==[str(server),"-m",str(model)] and "flags" not in run,"Binary path or model")
        flags=cmd[3:].copy()
        flags[flags.index("--port")+1]="PORT"
        control={k:v for k,v in kw["env"].items() if k.startswith("LLMCPU_")}
        eq(flags,g.FLAGS,"Launch command")
        eq(control,p.controls(role,m["avx2"],scored),"Environment")
        run.update(flags=flags,controls=control)
        return popen(cmd,*a,**kw)
    saved=[]
    start=clock()
    with (patch.dict(os.environ,env,clear=True),patch.object(local,"runtime",return_value=server),
          patch.object(subprocess,"Popen",command),
          local.running(model,"cpu",3,2048,mask="0x15",batch_threads=3,batch_mask="0x15",bench=True,
                        weights="mapped",record_ids=True,ubatch_size=256,
                        extra=("--slots","--no-kv-unified","-lv","4","--no-log-prefix","--no-log-timestamps")) as client):
        row["setup_ns"]=clock()-start
        need(os.path.samefile(server,f"/proc/{client.pid}/exe") and
             os.path.samefile(model,client.json("/props")["model_path"]),"Server identity")
        run["slots"]=[take(s,"id n_ctx is_processing speculative llmcpu_prefix_block llmcpu_prefix_partial "
                           "llmcpu_slot_policy llmcpu_prefix_dense llmcpu_prefix_oss") for s in client.json("/slots")]
        eq(run["slots"],[p.slot(role)],"Slot policy")
        if scored:
            import fields
            rendered=fields.render(local,client)
            eq(rendered,scores.setdefault("inputs",rendered),"Different tokenization")
        items=scores["inputs"]
        run["input_sha256"]=p.digest(items)
        requests=[p.payload(m,role,item) for item in items]
        for request in requests:
            before=clock()
            response=client.json("/completion",request)
            after=clock()
            saved.append((before,after,response))
        masks=set()
        for task in Path(f"/proc/{client.pid}/task").iterdir():
            try:
                masks.add(tuple(sorted(os.sched_getaffinity(int(task.name)))))
            except ProcessLookupError:
                continue
        run["masks"]=[list(mask) for mask in sorted(masks)]
    origin=saved[0][0]
    for item,request,(before,after,response) in zip(items,requests,saved,strict=True):
        timings=response["timings"]
        row["times"].append(dict(start_ns=before-origin,end_ns=after-origin,
                                 **take(timings,"prompt_ms predicted_ms")))
        run["rows"].append(dict(name=item["name"],payload_sha256=p.digest(request),scores=[],
                                counts=take(timings,"cache_n prompt_n predicted_n draft_n draft_n_accepted"),
                                answer=take(response,"tokens index id_slot content stop stop_type stopping_word "
                                                     "truncated tokens_evaluated tokens_predicted tokens_cached"),
                                settings=take(response["generation_settings"],"temperature seed n_predict ignore_eos "
                                                    "n_probs stream backend_sampling")))
    events=client.evidence
    tags=("llmcpu slots ","llmcpu prefix blocks ","llmcpu delivered ")
    run["trace"]=[s for s in events if s.startswith(tags)]
    run["events"]=sorted({s for s in events if s.startswith("llmcpu ") and not s.startswith(tags)})
    run["mapped"]=[s for s in events if "model buffer size" in s or "using device CUDA" in s or "CPU_REPACK" in s]


    if scored:
        hashes=iter(line.split()[-1] for line in run["trace"] if line.startswith("llmcpu slots scores "))
        for r in run["rows"]:
            r["scores"]=[next(hashes) for _ in r["answer"]["tokens"]]
        need(next(hashes,None) is None,"Unexpected score row")
        p.launch(run,m,items,role)


def collect_runs(doc,scores,args,scored=False):
    import fcntl
    repo=args.repo.resolve(strict=True)
    server=args.server.resolve(strict=True)
    files={repo/k:v for k,v in {**p.MANIFEST["after"],**g.SOURCE["helper_sha256"]}.items()}
    for path,h in files.items():
        p.read(path,h)
    sys.path.insert(0,str(repo/"scripts"))
    import local
    need(Path(local.__file__).resolve()==repo/"scripts/local.py","Wrong launcher")
    model=local.resolve_model(p.ALIAS) if args.model is None else args.model.resolve(strict=True)
    need(model.name==p.MODEL["file"] and model.stat().st_size==p.MODEL["bytes"],"GGUF size or filename")
    static=[Path(__file__)]
    if not scored:
        static.append(args.proof)
    if scores["meta"]["profile"]=="fields":
        static.append(p.HERE/"fields.py")
    def stamp():
        return [(s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)
                for path in (server,model,*static,*files) for s in [path.stat()]]
    initial=stamp()
    def verify():
        need(sorted(os.sched_getaffinity(0))==[0,2,4] and stamp()==initial and
             p.tools()==scores["meta"]["tools"],"Files or CPU mask changed")
    verify()
    with model.open("rb") as weights,server.open("rb") as binary:
        fcntl.flock(weights,fcntl.LOCK_EX|fcntl.LOCK_NB)
        need(os.path.samestat(os.fstat(weights.fileno()),model.stat()) and
             file_digest(binary,"sha256").hexdigest()==args.server_sha and
             file_digest(weights,"sha256").hexdigest()==p.MODEL["sha256"],"Server or GGUF digest")
        for index,role in enumerate(p.ROLES if scored else ORDER):
            verify()
            row={}
            if not scored:
                doc["launches"].append(row)
            launch(row,scores,role,local,model,server,scored)
            verify()
            if scored:
                run=row["run"]
                doc["runs"].append(run)
                print(role,p.digest(run),flush=True)
            else:
                times=check(row,scores,role)
                print(index,role,json.dumps(times,sort_keys=True),flush=True)
        binary.seek(0)
        need(file_digest(binary,"sha256").hexdigest()==args.server_sha,"Executable changed")
        verify()


def validate(path,proof,server):
    scores,identity=protocol(proof,server)
    raw=path.read_bytes()
    doc=p.parse(raw)
    need("invalid" not in doc,doc.get("invalid"))
    need(set(doc)=={"protocol","launches","result"},"Timing fields")
    eq(doc["result"],evaluate(doc,scores,identity),"Different result")
    return doc,p.sha(raw)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","check"))
    parser.add_argument("--repo",type=Path)
    parser.add_argument("--server",type=Path)
    parser.add_argument("--server-sha",required=True)
    parser.add_argument("--proof",type=Path,required=True)
    parser.add_argument("--model",type=Path)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    if args.command=="run":
        need(args.repo and args.server,"Supply --repo and --server")
        scores,identity=protocol(args.proof,args.server_sha)
        doc=dict(protocol=identity,launches=[])
        with args.out.open("xb") as stream:
            try:
                collect_runs(doc,scores,args)
                doc["result"]=evaluate(doc,scores,identity)
            except (Exception,SystemExit) as exc:
                doc["invalid"]=type(exc).__name__+" "+str(exc)[:240]
            finally:
                stream.write(json.dumps(doc,ensure_ascii=False,allow_nan=False,separators=(",",":")).encode()+b"\n")
    doc,h=validate(args.out,args.proof,args.server_sha)
    print("PASS",args.out,h,json.dumps(doc["result"]["summary"],sort_keys=True))


if __name__=="__main__":
    try:
        main()
    except Exception as exc:
        print("INVALID",str(exc)[:240],file=sys.stderr)
        sys.exit(2)
