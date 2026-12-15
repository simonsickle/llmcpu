"""Time only predeclared exact roster tasks, charging checkpoint preparation on the first request."""
import argparse
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from unittest.mock import patch

from slot_scores import ARMS, SCHEMA, SQUARE, check, tasks
import time_audit as audit


def sample(model, folder, task, arm):
    import local
    from bench_avx512 import KERNEL
    from bench_desktop import delivered, digest
    from bench_grammar import check_qwen_batches, grade
    from bench_rewrite import capture_widths

    field,doc,question,expected=task
    saved=arm in ("cache","combined")
    speculative=arm in ("schema","combined")
    used,setup_ids=[],[]
    prefix=local.prefix_cache.prefix_tokens

    def select(c,request):
        ids=prefix(c,request)
        used.extend(ids[:len(ids)//128*128])
        check(len(used)>0,"Missing aligned prefix")
        return used

    messages=local.user_turn([],question,doc)
    env={k:v for k,v in os.environ.items() if not k.startswith(("GGML_","LLMCPU_","LLAMA_"))}
    with patch.dict(os.environ,env,clear=True), patch.object(local.prefix_cache,"prefix_tokens",select), \
            local.running(model,"cpu",3,2048,mask="0x15",weights="mapped",record_ids=True,extra=("-lv","4"),
                          bench=not saved,prefix_dir=folder/arm if saved else None,
                          draft="schema" if speculative else None,draft_tokens=15) as c:
        check(c.weights=="mapped" and c.checkpoints_disabled!=saved, "Cache or layout mismatch")
        cp=None
        if saved:
            rpc=c.json
            def observe(route,data=None):
                reply=rpc(route,data)
                if route=="/completion":
                    n=reply["tokens_predicted"]
                    check(data["prompt"]==used and data["n_predict"]==0 and data["cache_prompt"] is False
                          and n in (0,1) and reply["timings"]["predicted_n"]==n, "Prefix sample")
                    setup_ids.append(n)
                return reply
            with patch.object(c,"json",observe):
                cp=local.prepare_document(c,model,doc,display=False,schema=SCHEMA)
            check(len(setup_ids)==int(not cp["restored"]),"Unexpected preparation call")
        reply=local.chat(c,messages,256,cache=saved,display=False,schema=SCHEMA,record_limit=True)
        launch=time.perf_counter()-c.started
        # All inspection, evidence checks and report writes are outside the interval.
        text=c.json("/apply-template",local.chat_template(c,messages,False,SCHEMA))["prompt"]
        ids=c.json("/tokenize",dict(content=text,add_special=True,parse_special=True))["tokens"]
        check(c.json("/props")["default_generation_settings"]["n_ctx"]==2048 and ids[:len(used)]==used,
              "Wrong input or context")
        settings=(c.document_inputs,c.settings) if saved else None
    skip=sum(setup_ids)
    t=reply["timings"]
    first=reply["ttft_s"]
    wall=reply["wall_s"]
    row=dict(case="list",timings=dict(t,prompt_n=len(ids)))
    capture_widths([row],c.evidence,skip)
    evidence=delivered(dict(trials=[row]),c.evidence,skip)
    check_qwen_batches(dict(trials=[row],evidence=evidence),"schema" if speculative else "cpu",False,256,2048)
    check(not any(s.startswith(("llmcpu slots ","llmcpu staff ")) for s in evidence),"Score tracing was active")
    events=[s for s in evidence if s.startswith(("llmcpu schema draft ","llmcpu schema source ",
            "llmcpu verification order ","llmcpu verified batch ","llmcpu checked grammar head "))]
    kernels=sorted({m[0] for s in evidence if (m:=KERNEL.match(s))})
    result=dict(field=field,arm=arm,inputs=len(ids),input_sha256=digest(ids),prompt_n=t["prompt_n"],
                cache_n=t.get("cache_n",0),checkpoint=cp,preparation_ids=skip,
                prefix_sha256=digest(used) if saved else None,finish=reply["finish"],generated=t["predicted_n"],
                text_sha256=audit.sha(reply["text"].encode()),output_sha256=row["output_sha256"],
                answer_ok=grade(reply,SCHEMA,expected),offered=t.get("draft_n",0),accepted=t.get("draft_n_accepted",0),
                verified_batches=row["verified_batches"],source_extensions=sum("schema source " in e for e in events),
                verification=events,kernels=kernels,setup_s=c.setup,launch_s=launch,request_s=wall,
                ttft_s=first,visible_s=reply["visible_s"],after_first_s=wall-first,launch_ttft_s=launch-wall+first,
                launch_visible_s=launch-wall+reply["visible_s"] if reply["visible_s"] is not None else None)
    return result,(c.binary,c.batch,settings)


def main():
    sys.path.insert(0, str(Path.cwd()/"scripts"))
    import local
    import weight_cache as wc

    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study",choices=("short","name24"),help="12-row Name then City, or one 24-row Name")
    parser.add_argument("--rounds",type=int,choices=(4,8),default=4)
    parser.add_argument("--binary",required=True,type=Path)
    parser.add_argument("--out",required=True,type=Path)
    args=parser.parse_args()
    os.umask(0o077)
    journal=args.out.with_suffix(args.out.suffix+".rows")
    if sorted(os.sched_getaffinity(0))!=[0,2,4] or args.out.exists() or journal.exists():
        parser.error("Use taskset -c 0,2,4 and a new output path")
    args.out.parent.mkdir(parents=True,exist_ok=True)
    binary=args.binary.resolve(strict=True)
    model=local.resolve_model(audit.MODEL)
    identity=lambda:(wc.sources(model),wc.identity(binary))
    pinned=identity()
    ref,digest=audit.reference(args.study)
    report=dict(format="staff-time-v1",study=args.study,reference_sha256=digest,threads=3,mask="0x15",
                ctx=2048,steps=256,weights="mapped",model=audit.MODEL,model_sha256=wc.sha256(model),
                server_sha256=wc.sha256(binary),rounds=[],batch=audit.LAYOUT)
    audit.header(report,digest)
    work=list(tasks(ref["rows"]))[:2 if args.study=="short" else 1]
    settings={}
    with patch.object(local,"runtime",return_value=binary),journal.open("x",encoding="utf-8") as log:
        for i in range(args.rounds):
            group={}
            with tempfile.TemporaryDirectory(prefix="staff-",dir=args.out.parent) as tmp:
                for j,task in enumerate(work):
                    arms=group[task[0]]={}
                    for index in SQUARE[(i+2*j)%4]:
                        arm=ARMS[index]
                        check(identity()==pinned,"Server or weights changed before launch")
                        x,(exe,pool,key)=sample(model,Path(tmp),task,arm)
                        arms[arm]=x
                        print(json.dumps(dict(round=i+1,**x),allow_nan=False),file=log,flush=True)
                        print(i+1,x["field"],arm,round(x["launch_s"],3),x["cache_n"],x["generated"],flush=True)
                        check(exe==binary and pool==report["batch"] and identity()==pinned and
                              settings.setdefault(arm,key)==key,"Changed layout, pools, files or cache settings")
                        audit.check_row(x,ref["groups"][j]["arms"][arm])
            report["rounds"].append(group)
    audit.validate(report)
    with args.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
    print(audit.summary(report))


if __name__=="__main__":
    main()
