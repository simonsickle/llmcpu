"""Time matched CPU-only GPT-OSS GGUF requests. Use taskset -c 0,2,4 on Linux."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import protocol as p
from protocol import proof,need,eq


def launch_argv(cmd,env,server,model,arm):
    need(cmd[:3]==[str(server),"-m",str(model)],"Unrecognized executable, model or process")
    flags=cmd[3:].copy()
    k=flags.index("--port")+1
    need(flags[k].isdecimal() and 0<int(flags[k])<65536,"Invalid server port")
    flags[k]="PORT"
    controls={k:v for k,v in env.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
    eq(flags,p.FIXED,"Unexpected launch flags")
    eq(controls,p.env(arm),"Unexpected CPU controls")
    return {"flags":flags,"controls":controls}


@contextmanager
def process(b,server,model,arm,spawn,meta):
    def monitor(cmd,*args,**kw):
        need(not meta and not args and kw.get("stderr") is kw.get("stdout"),"Unexpected process")
        meta.update(launch_argv(cmd,kw["env"],server,model,arm))
        return spawn(cmd,*args,**kw)
    local_env=dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",LLMCPU_RAW_DEMAND="1",
                   PYTHONDONTWRITEBYTECODE="1",OPENBLAS_NUM_THREADS="1")
    if "TMPDIR" in os.environ:local_env["TMPDIR"]=os.environ["TMPDIR"]
    if arm=="split":local_env["LLMCPU_RAW_DOWN"]="split"
    with patch.dict(os.environ,local_env,clear=True),patch.object(subprocess,"Popen",monitor):
        with b.local.running(model,"cpu",3,b.CTX,mask=p.MASK,batch_threads=3,batch_mask=p.MASK,
                             weights="stream-gguf",bench=True) as client:
            need(meta and client.checkpoints_disabled and client.weights=="stream-gguf","Unexpected client")
            eq(client.batch,p.POOL,"Worker pool")
            yield client


def dry(b):
    # Exercise the launcher's actual option processing using no socket,
    # process, model or executable.
    class Stop(Exception):pass
    class Socket:
        def __enter__(self):return self
        def __exit__(self,*args):return False
        def bind(self,endpoint):need(endpoint==("127.0.0.1",0),"Unexpected server binding")
        def getsockname(self):return "127.0.0.1",31001
    def intercept(*args,**kwargs):raise Stop
    server=Path("/fixture/llama-server")
    model=Path("/fixture")/p.MODEL
    with patch.object(b.local,"runtime",return_value=server),patch.object(b.local.socket,"socket",Socket):
        for arm in p.ORDER[:2]:
            meta={}
            try:
                with process(b,server,model,arm,intercept,meta):
                    raise ValueError("Unexpected process")
            except Stop:
                eq(meta,dict(flags=p.FIXED,controls=p.env(arm)),"Dry launch")


def run_one(h,config,server,model,prepare,index,position):
    d,b,_=h
    arm=p.schedule(index)[position]
    meta={}
    resident=prepare()
    need(resident==0,"GGUF pages resident")
    with process(b,server,model,arm,subprocess.Popen,meta) as client:
        cpus=sorted(os.sched_getaffinity(client.pid))
        eq(cpus,p.CPUS,"Server affinity")
        result=b.measure_pair(client,config["prompt"],p.STEPS)
        eq(sorted(os.sched_getaffinity(client.pid)),cpus,"Server affinity changed")
    return dict(arm=arm,index=index,position=position,resident=resident,cpus=cpus,
                pool=client.batch,events=d.events(client.evidence),result=result,**meta)


def executables(b,folder):
    need(folder is not None,"Missing --bin-dir")
    server=b.local.runtime("cpu",None,{})
    for name in proof.BINS:
        need(server.with_name(name).samefile(folder/name),"Different runtime "+name)
    proof.build(folder)
    return server


def run(h,config,args,previous):
    d,b,_=h
    need(sys.platform=="linux" and os.sysconf("SC_PAGE_SIZE")==4096,"Require Linux and 4 KiB pages")
    need(sorted(os.sched_getaffinity(0))==p.CPUS,"Use taskset -c 0,2,4")
    server=executables(b,args.bin_dir)
    model=b.local.resolve_model(b.MODEL)
    need(model.name==p.MODEL and model.samefile(args.repo/"models"/b.MODEL/p.MODEL),"Model identity")
    need(b.fetch_desktop.PACKAGES[b.MODEL][2][p.MODEL]==proof.MODEL and
         b.fetch_desktop.SINGLE_FILE_BYTES[b.MODEL]==p.SIZE,"Model pins")
    doc=dict(config=config,pairs=args.pairs,runs=[],previous=None)
    if previous is not None:
        early=proof.parse(previous)
        need(args.pairs==8 and early["pairs"]==4,"Extend four pairs to eight")
        p.validate(h,config,early)
        doc.update(previous=proof.sha(previous),runs=early["runs"])
    files=[server,server.with_name("check-desktop-logits"),model]
    initial=[b.weight_cache.identity(f) for f in files]

    def same():
        eq([b.weight_cache.identity(f) for f in files],initial,"Live inputs changed")
        eq(sorted(os.sched_getaffinity(0)),p.CPUS,"Parent placement changed")

    try:
        with b.owned_gguf(model,proof.MODEL,p.SIZE,True) as prepare:
            for i in range(len(doc["runs"]),args.pairs):
                pair=[]
                doc["runs"].append(pair)
                for j in range(2):
                    same()
                    row=run_one(h,config,server,model,prepare,i,j)
                    pair.append(row)
                    same()
                    p.check_row(h,config,row,i,j)
                    print(i+1,j+1,row["arm"],f'{row["result"]["launch"]["wall_s"]:.6f}',flush=True)
        executables(b,args.bin_dir)
        d.files(args.repo,True)
        eq(p.config(h,args.prompt,args.proof_root),config,"Proof changed during timing")
        costs=[{p.schedule(i)[j]:p.check_row(h,config,row,i,j) for j,row in enumerate(pair)}
               for i,pair in enumerate(doc["runs"])]
        doc["summary"]=p.metrics(costs)
        p.validate(h,config,doc,previous)
    except Exception as exc:
        doc["rejection"]=type(exc).__name__
        with args.out.with_suffix(".rejected.json").open("x",encoding="utf-8") as f:
            json.dump(doc,f,allow_nan=False);f.write("\n")
        raise
    return doc


def show(doc):
    print(doc["config"]["question"],doc["pairs"],"process pairs")
    for metric in p.CLK:
        x=doc["summary"][metric]
        print(f'{metric} {x["layer"]:.6f} {x["split"]:.6f} paired {x["paired"]:.4f}x '
              f'wins {x["wins"]}/{doc["pairs"]} layer first {x["layer_first"]:.4f}x '
              f'split first {x["split_first"]:.4f}x combined {x["combined"]:.4f}x')
    for metric in ("launch_read_bytes","launch_major_faults","first_advised","repeat_read_bytes"):
        x=doc["summary"][metric]
        print(f'{metric} {x["layer"]:g} {x["split"]:g} paired delta {x["delta"]:g}')
    print("PASS paired GGUF launches")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=("preflight","run","audit"))
    parser.add_argument("--repo",type=Path,default=Path.cwd())
    parser.add_argument("--history",action="store_true",help="Use historical helper source for offline audit")
    parser.add_argument("--bin-dir",type=Path)
    parser.add_argument("--prompt",choices=p.QUESTIONS)
    parser.add_argument("--proof-root",type=Path,help="Original JSON and matching logs, or use archived live/ proofs")
    parser.add_argument("--pairs",type=int,choices=(4,8),default=4)
    parser.add_argument("--prior",type=Path,help="Verified four-pair report when adding pairs five to eight")
    parser.add_argument("--drop-gguf",action="store_true",help="Require zero resident GGUF pages before each launch")
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    args.repo=args.repo.resolve()
    live=args.phase=="run"
    if args.phase!="audit":need(not args.history,"History applies only to audit")
    if live:
        need(args.prompt and args.out and args.drop_gguf,"Specify --prompt, --drop-gguf and --out")
        need(not args.out.exists() and not args.out.with_suffix(".rejected.json").exists(),"Existing capture")
    if args.phase=="audit":
        need(args.out,"Specify --out")
        doc=proof.parse(args.out.read_bytes())
        args.prompt=doc["config"]["question"]
    previous=args.prior.read_bytes() if args.prior else None
    with TemporaryDirectory() as temp:
        h=proof.helpers(Path(temp),args.repo,proof.build(),args.history,
                        args.repo if args.phase!="audit" else None)
        if args.phase!="audit":dry(h[1])
        if args.phase=="preflight":
            executables(h[1],args.bin_dir)
            for prompt in [args.prompt] if args.prompt else p.QUESTIONS:
                cfg=p.config(h,prompt,args.proof_root)
                if previous is not None:p.validate(h,cfg,proof.parse(previous))
                print("Verified",prompt,"launcher, source, binaries and three proof logs")
            return
        cfg=p.config(h,args.prompt,args.proof_root)
        if live:
            doc=run(h,cfg,args,previous)
            with args.out.open("x",encoding="utf-8") as f:
                json.dump(doc,f,allow_nan=False,separators=(",",":"));f.write("\n")
        p.validate(h,cfg,doc,previous)
        if not live:
            for i,rows in enumerate(doc["runs"][4 if previous else 0:],4 if previous else 0):
                for j,row in enumerate(rows):
                    print(i+1,j+1,row["arm"],f'{row["result"]["launch"]["wall_s"]:.6f}')
        show(doc)


if __name__=="__main__":main()
