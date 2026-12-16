"""Offline dry run through the exact patched parser and bounded queue. No server is started."""
from argparse import ArgumentParser
from contextlib import nullcontext,redirect_stdout
from gzip import decompress
from io import StringIO
import sys
from pathlib import Path
from types import ModuleType,SimpleNamespace
import evidence as e
from evidence import need,eq,read


MODEL=Path(e.p.MODEL["file"])
local=ModuleType("local")
local.PREFIX_BLOCK=256
local.PREFIX_TILE=16
local.PREFIX_MODELS=("granite-moe","qwen3-0.6b")
local.PREFIX_CTX=2048
local.DENSE_SLOT_WORKERS={}
local.cpu_options=lambda model,t,m:(t,m)
local.resolve_model=lambda alias:MODEL
local.user_turn=lambda prev,text:[dict(role="user",content=text)]
local.chat_template=lambda client,turn,answer:dict(messages=turn,reasoning_effort="none")
bp=ModuleType("batch_prompts")


def replay(scores,window,role):
    order,questions,stdin,stdout=e.data(scores,window)
    plan=e.plan(scores,window,role)
    records=scores["inputs"]
    replies=scores["runs"][0]["rows"]
    called=[]
    seen=0
    read_count=0
    def lines():
        nonlocal read_count
        for line in stdin.decode().splitlines(True):
            if read_count:
                need(called,"Read ahead of first reply")
            read_count+=1
            yield line
        need(len(called)==8,"Input past the window")
    def service(route,data=None):
        nonlocal seen
        if route=="/props":
            return dict(model_path=str(MODEL),total_slots=1,default_generation_settings=dict(n_ctx=2048))
        if route=="/slots":
            return [e.p.slot(role)]
        if route=="/apply-template":
            eq(data["messages"][0]["content"],questions[seen]["prompt"],"Template bytes")
            return dict(prompt=records[order[seen]]["rendered"])
        if route=="/tokenize":
            row=records[order[seen]]
            eq(data["content"],row["rendered"],"Prompt bytes")
            seen+=1
            return dict(tokens=row["ids"])
        need(route=="/completion","Unknown route")
        i=plan["execution"][len(called)]
        cut=plan["cache"][len(called)]
        rec=records[i]
        row=replies[i]
        need(bool(called)==data["cache_prompt"],"Unexpected cache")
        eq(data["prompt"],rec["ids"],"Input order")
        called.append(i)
        return dict(row["answer"],timings=dict(row["counts"],cache_n=cut,prompt_n=len(rec["ids"])-cut),
                    generation_settings=row["settings"])
    def running(model,backend,t,ctx,**kw):
        need(backend=="cpu" and t==3 and ctx==2048 and kw["independent_prefix"]==e.p.ALIAS,"Launcher")
        need(kw["independent_partial"]==(role=="partial") and kw["independent_slots"]==1,"Controls")
        return nullcontext(SimpleNamespace(json=service))
    local.running=running
    output=StringIO()
    original=sys.argv,sys.stdin
    try:
        sys.argv=["batch_prompts.py",*e.argv(scores,window,role)]
        sys.stdin=lines()
        with redirect_stdout(output):
            bp.main()
    finally:
        sys.argv,sys.stdin=original
    need(output.getvalue().encode()==stdout and len(called)==8,"Unexpected CLI answers")
    print(scores["meta"]["profile"],window,role,plan["evaluated"],called)


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path,help="Export containing the exact patched launcher")
    parser.add_argument("--native",type=Path,default=e.QWEN)
    args=parser.parse_args()
    path=args.source/"scripts/batch_prompts.py"
    data=read(path,e.FILES["scripts/batch_prompts.py"])
    sys.modules["local"]=local
    exec(compile(data,str(path),"exec"),bp.__dict__)
    for profile in ("raw","chat","fields"):
        raw=decompress((args.native/"raw"/f"qpartial66-{profile}.json.gz").read_bytes())
        scores=e.parse(raw)
        for window in (False,True):
            for role in e.ROLES:
                replay(scores,window,role)


if __name__=="__main__":
    main()
