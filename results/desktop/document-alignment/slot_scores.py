"""CPU-only verification of four structured replies. Run from the source root."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch


DIR = Path(__file__).resolve().parent
SCHEMA = {"type":"array","items":{"type":"string"}}
ARMS = ("direct", "cache", "schema", "combined")
SQUARE = ((0,1,3,2), (1,2,0,3), (2,3,1,0), (3,0,2,1))


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def tasks(size):
    lines = (DIR/"staff.csv").read_text(encoding="utf-8").splitlines()[:size+1]
    for i, field in enumerate(lines[0].split(";")):
        question = (f"Extract the {field} column from the semicolon-separated staff directory. "
                    "Return a JSON array of strings, one string per line. Skip the header. "
                    "Keep the spelling and order of all rows. Return only the JSON.")
        yield field, "\n".join(lines), question, [r.split(";")[i] for r in lines[1:]]


def plan(study, i):
    if study == "slots":
        for name in ("direct", "empty", "ram", "cache", "restored", "reset"):
            yield name, "direct" if name=="direct" else "cache", None, 1
    elif study == "cuts":
        yield "direct", "direct", None, 1
        for k in (1,32,64,128,256):
            yield "cache" if k==1 else "cut"+str(k), "cache", None, k
        yield "u256-direct", "direct", 256, 1
        yield "u256-cache", "cache", 256, 1
        yield "u256-cut256", "cache", 256, 256
    else:
        for j in SQUARE[i]:
            yield ARMS[j], ARMS[j], None, 128 if study=="aligned" else 1


def scores(events, native):
    rows = []
    vocab = set()
    for line in events:
        v = line.split()
        if native and line.startswith("llmcpu slots view "):
            mode,n,slot,start,pp,out,count = map(int,v[3:])
            check(mode==slot==0 and count==n*pp, "Unexpected slot routing")
            rows.append(dict(start=start,n=n,prompt=bool(pp),outputs=out,rows=[],delivered=[]))
        elif native and line.startswith("llmcpu slots scores "):
            slot,pos,pp,w = map(int,v[3:7])
            check(slot==0 and pp==rows[-1]["prompt"], "Wrong output slot")
            vocab.add(w)
            rows[-1]["rows"].append(dict(position=pos,sha256=v[7]))
        elif not native and line.startswith("llmcpu staff graph "):
            start,n,out = map(int,v[3:6])
            rows.append(dict(start=start,n=n,outputs=out,input_sha256=v[6],rows=[],delivered=[]))
        elif not native and line.startswith("llmcpu staff row "):
            pos,token,w,top,second = map(int,v[3:8])
            check(v[10]=="0", "Nonfinite vocabulary scores")
            vocab.add(w)
            rows[-1]["rows"].append(dict(position=pos,token=token,raw_top=top,raw_second=second,
                top_score=float.fromhex(v[8]),second_score=float.fromhex(v[9]),sha256=v[11]))
        elif line.startswith("llmcpu delivered "):
            rows[-1]["delivered"].append(int(v[2]))
    check(rows and vocab=={151936}, "Require the pinned Qwen score probe and vocabulary")
    for g in rows:
        check(len(g["rows"])==g["outputs"]>=len(g["delivered"]), "Lost target columns")
    return rows


def one(args, model, store, task, spec):
    import local
    from bench_avx512 import KERNEL
    from bench_desktop import delivered, digest
    from bench_grammar import check_qwen_batches, grade
    from bench_rewrite import capture_widths
    label,arm,ub,alignment = spec
    field,doc,question,expected = task
    cached = arm in ("cache","combined")
    draft = arm in ("schema","combined")
    mode = {"restored":"restore","empty":"empty","reset":"reset","ram":"ram"}.get(label,"normal")
    root = store/("cache" if label=="restored" else label)
    common, used, init = [], [], []
    previous = local.prefix_cache.prefix_tokens

    def boundary(client, make):
        common.extend(previous(client,make))
        used.extend(common[:len(common)//alignment*alignment])
        check(len(used)>1, "Empty prefix")
        return used

    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env["LLMCPU_TEST_SLOT_LOGITS"]="1"
    if args.both:
        env["LLMCPU_STAFF_SCORES"]="1"
    with patch.dict(os.environ,env,clear=True), patch.object(local.prefix_cache,"prefix_tokens",boundary), \
            local.running(model,"cpu",3,2048,mask="0x15",weights="mapped",record_ids=True,extra=("-lv","4"),
                          bench=not cached,prefix_dir=root if cached else None,draft="schema" if draft else None,
                          draft_tokens=15,ubatch_size=ub) as c:
        check(c.weights=="mapped" and c.checkpoints_disabled!=cached, "Wrong layout or prompt mode")
        rpc = c.json
        def observe(route, data=None):
            result = rpc(route,data)
            if route=="/completion":
                n=result["tokens_predicted"]
                check(data["n_predict"]==0 and data["cache_prompt"] is False and data["prompt"]==used
                      and n in (0,1) and result["timings"]["predicted_n"]==n, "Unexpected prefix sample")
                init.append(n)
            return result

        cp = None
        with patch.object(c,"json",observe):
            if label=="ram":
                prefix=boundary(c,lambda word:local.chat_template(c,local.user_turn([],word,doc),False,SCHEMA))
                observe("/completion",dict(prompt=prefix,cache_prompt=False,n_predict=0,id_slot=0,temperature=0))
            elif cached and label!="empty":
                rp=local.prepare_document(c,model,doc,display=False,schema=SCHEMA)
                cp={k:rp[k] for k in ("restored","tokens","bytes")}
        check(len(init)==int(bool(used) and not (cp and cp["restored"])), "Wrong preparation count")
        messages = local.user_turn([],question,doc)
        reply = local.chat(c,messages,256,display=False,cache=cached and label!="reset",schema=SCHEMA,record_limit=True)
        rendered = rpc("/apply-template",local.chat_template(c,messages,False,SCHEMA))["prompt"]
        ids = rpc("/tokenize",dict(content=rendered,add_special=True,parse_special=True))["tokens"]
        check(rpc("/props")["default_generation_settings"]["n_ctx"]==2048, "Changed slot")
    t=reply["timings"]
    skip=sum(init)
    cache=t.get("cache_n",0)
    check(ids[:len(used)]==used and len(ids)==cache+t["prompt_n"] and
          cache==(0 if label=="reset" else len(used)), "Wrong reused prefix")
    row=dict(case="list",timings=dict(t,prompt_n=len(ids)))
    capture_widths([row],c.evidence,skip)
    evidence=delivered(dict(trials=[row]),c.evidence,skip)
    check_qwen_batches(dict(trials=[row],evidence=evidence),"schema" if draft else "cpu",False,256,2048)
    events=[s for s in evidence if s.startswith(("llmcpu schema draft ","llmcpu schema source ",
            "llmcpu verification order ","llmcpu verified batch ","llmcpu checked grammar head "))]
    kernels=sorted({m[0] for s in evidence if (m:=KERNEL.match(s))})
    check(kernels and events.count("llmcpu checked grammar head "+args.model)==int(draft)
          and (not t.get("draft_n",0) or "llmcpu verification order 15" in events), "Missing dispatch")
    native=scores(c.evidence,True)
    groups=scores(c.evidence,False) if args.both else native
    used_rows=[r for g in native[skip:] for r in g["rows"][:len(g["delivered"])]]
    answer=[x for g in native[skip:] for x in g["delivered"]]
    check(digest(answer)==row["output_sha256"] and len(used_rows)==t["predicted_n"], "Incomplete decision trace")
    score=dict(vocab=151936,graphs=groups,source="both" if args.both else "native-batch-view")
    if args.both:
        score["native_views"]=native
        columns=lambda views:[x["sha256"] for g in views for x in g["rows"]]
        check(columns(groups)[-len(columns(native)):]==columns(native), "Score hooks disagree")
    ok=grade(reply,SCHEMA,expected)
    try:
        answer_sha=digest(json.loads(reply["text"]))
    except (ValueError,RecursionError):
        answer_sha=None
    result=dict(complete=True,label=label,field=field,arm=arm,mode=mode,ubatch_size=ub,alignment=alignment,
        checkpoint=cp,cache_n=cache,common=len(common) or None,cut=len(used) or None,preparation_ids=skip,
        inputs=len(ids),input_sha256=digest(ids),prefix_sha256=digest(used) if used else None,
        prompt_n=t["prompt_n"],capacity=2048,generated=t["predicted_n"],ids=answer,
        answer_sha256=answer_sha,expected_sha256=digest(expected),answer_ok=ok,finish=reply["finish"],
        output_sha256=row["output_sha256"],text_sha256=hashlib.sha256(reply["text"].encode()).hexdigest(),
        offered=t.get("draft_n",0),accepted=t.get("draft_n_accepted",0),verified_batches=row["verified_batches"],
        source_extensions=sum(s.startswith("llmcpu schema source ") for s in events),verification=events,kernels=kernels,scores=score)
    return result, c.batch, [r["sha256"] for r in used_rows]


def main():
    sys.path.insert(0, str(Path.cwd() / "scripts"))
    import local
    import weight_cache

    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",choices=("qwen3-0.6b","qwen2.5-1.5b"))
    p.add_argument("--rows",type=int,choices=(12,24),default=24)
    p.add_argument("--study",choices=("original","aligned","cuts","slots"),default="aligned")
    p.add_argument("--name",action="store_true",help="Only Name, with a newly prepared checkpoint")
    p.add_argument("--both",action="store_true",help="Require the optional context hook too")
    p.add_argument("--binary",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    os.umask(0o077)
    if sorted(os.sched_getaffinity(0))!=[0,2,4] or a.out.exists():
        p.error("Use taskset -c 0,2,4 on Linux and a fresh output path.")
    model=local.resolve_model(a.model)
    binary=a.binary.resolve(strict=True)
    identity=lambda:(weight_cache.sources(model),weight_cache.identity(binary))
    pinned=identity()
    sha=weight_cache.sha256(model)
    check(sha==local.fetch_desktop.PACKAGES[a.model][2][model.name], "Unpinned model")
    report=dict(format="staff-native-1",model=a.model,model_sha256=sha,server_sha256=weight_cache.sha256(binary),
                study=a.study,rows=a.rows,threads=3,mask="0x15",weights="mapped",ctx=2048,steps=256,
                fields=[],groups=[],scores_requested=True,strict_pass=True)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, patch.object(local,"runtime",return_value=binary):
        for i,task in enumerate(tasks(a.rows)):
            field=task[0]
            report["fields"].append(field)
            arms={}
            first=None
            for spec in plan(a.study,i):
                name=spec[0]
                row,batch,raw=one(a,model,Path(tmp),task,spec)
                arms[name]=row
                check(report.setdefault("batch",batch)==batch and identity()==pinned, "Workers or files changed")
                if row["checkpoint"]:
                    check(row["checkpoint"]["restored"]==(i>0 or name=="restored"),"Unexpected save/restore")
                signature=(row["input_sha256"],row["ids"],row["text_sha256"],row["finish"],raw)
                if first is None:
                    first=signature
                report["strict_pass"] &= row["answer_ok"] and signature==first
                print(field,name,row["generated"],row["accepted"],row["offered"],row["answer_ok"],flush=True)
            report["groups"].append(dict(field=field,arms=arms))
            if a.name or a.study in ("slots","cuts"):
                break
    with a.out.open("x",encoding="utf-8") as f:
        json.dump(report,f,separators=(",",":"),allow_nan=False)
        f.write("\n")
    print("strict_pass",report["strict_pass"])
    return 0 if report["strict_pass"] else 1


if __name__=="__main__":
    try:
        raise SystemExit(main())
    except (OSError, RuntimeError, ValueError, KeyError, IndexError, TypeError) as exc:
        print("Replay could not complete", exc, file=sys.stderr)
        raise SystemExit(2)
