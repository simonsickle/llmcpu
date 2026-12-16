"""Compare cooperative and serial current-layer reads on an owned Linux GPT-OSS GGUF."""
from argparse import ArgumentParser
from hashlib import file_digest
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import team_protocol as p
from team_protocol import eq, need


def snapshot(source):
    need(not (source/"build/desktop/bin/llama-server").exists(),"Ambiguous CPU server")
    files = [source/p.SERVER,source/p.CHECKER,source/"tests/desktop_logits.cpp",
             *(source/"scripts").glob("*.py"),*(source/"src/desktop").glob("*")]
    result = {}
    for path in files:
        if path.is_file():
            with path.open("rb") as f:
                result[str(path.relative_to(source))] = file_digest(f,"sha256").hexdigest()
    pins = p.ledger(result)
    p.identity(pins)
    return pins


def helpers(source):
    sys.path.insert(0,str(source/"scripts"))
    import bench_gguf_reads as b
    need(b.local.ROOT==source and b.local.runtime("cpu",None,{})==source/p.SERVER,"Different runtime")
    need(b.MODEL=="gpt-oss-20b" and b.fetch_desktop.PACKAGES[b.MODEL][2][p.MODEL]==p.MODEL_SHA
         and b.fetch_desktop.SINGLE_FILE_BYTES[b.MODEL]==p.SIZE,"Different model")
    need(all(os.access(source/k,os.X_OK) for k in (p.SERVER,p.CHECKER)),"Executable required")
    eq([b.PROMPTS,b.CTX,b.CHUNKS],[p.PROMPTS,2048,[1,3,4,7,8,17,32,128,256]],"Workload changed")
    return b


def launch(case, arm, cmd, env, source, model):
    args = list(map(str,cmd))
    if case in p.SCORES:
        prefix = [str(source/p.CHECKER),str(model)]
    else:
        prefix = [str(source/p.SERVER),"-m",str(model)]
    eq(args[:len(prefix)],prefix,"Unexpected binary or model")
    flags = args[len(prefix):]
    if case not in p.SCORES:
        k = flags.index("--port")+1
        need(flags[k].isdecimal() and 0<int(flags[k])<65536,"Invalid port")
        flags[k] = "PORT"
    # Do not export launcher keys or unrelated environment variables.
    controls = {k:v for k,v in env.items() if k.startswith(("LLMCPU_","GGML_","LLAMA_ARG_"))}
    eq(flags,p.flags(case),"Unexpected launch flags")
    eq(controls,p.controls(case,arm),"Unexpected CPU controls")
    return dict(flags=flags,controls=controls)


def process(b, source, model, cfg, arm, row, spawn):
    case = cfg["case"]
    child = None

    def monitor(cmd,*args,**kw):
        nonlocal child
        need(child is None and not args,"Unexpected child")
        row.update(launch(case,arm,cmd,kw["env"],source,model))
        child = spawn(cmd,**kw)
        row["cpus"] = sorted(os.sched_getaffinity(child.pid))
        eq(row["cpus"],p.CPUS,"Process affinity")
        return child

    env = dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",PYTHONDONTWRITEBYTECODE="1",
               OPENBLAS_NUM_THREADS="1",**p.options(arm))
    if "TMPDIR" in os.environ:
        env["TMPDIR"] = os.environ["TMPDIR"]
    with patch.dict(os.environ,env,clear=True),patch.object(subprocess,"Popen",monitor):
        if case in p.SCORES:
            b.weight_cache.options(model,"cpu","stream-gguf",env)
            env.update(LLMCPU_STOCK="0",LLMCPU_TRACE="1",LLMCPU_CHECK_ROW_MAJOR="1")
            row["pool"] = None
            row["result"],lines = b.probe(source/p.CHECKER,model,3,cfg["steps"],env,arm)
        else:
            with b.local.running(model,"cpu",3,2048,mask=p.MASK,batch_threads=3,batch_mask=p.MASK,
                                 weights="stream-gguf",bench=True) as client:
                need(client.checkpoints_disabled and client.weights=="stream-gguf","Unexpected layout or cache")
                need(client.pid==child.pid,"Different server")
                eq(client.batch,p.POOL,"Worker pools")
                row["pool"] = client.batch
                row["result"] = b.measure_pair(client,cfg["prompt"],p.STEPS)
                need(child.poll() is None and sorted(os.sched_getaffinity(client.pid))==p.CPUS,
                     "Server exited early or moved")
            lines = client.evidence
    need(not any("using device CUDA" in s for s in lines),"Unexpected CUDA execution")
    row.update(status=child.returncode,events=p.events(lines))
    # Use the original benchmark's checks as well as the offline comparison.
    b.proof(lines,"layer",cfg["steps"],checks=case in p.SCORES,cold=True)


def dry(b, source):
    """Check the actual launcher and checker commands without opening a port or a model."""
    class Stop(Exception):
        pass

    class Socket:
        def __enter__(self):
            return self

        def __exit__(self,*args):
            return False

        def bind(self,address):
            need(address==("127.0.0.1",0),"Server binding")

        def getsockname(self):
            return "127.0.0.1",31001

    def intercept(*args,**kwargs):
        raise Stop

    with patch.object(b.local.socket,"socket",Socket):
        for case in p.CASES:
            p.reference(case)
        for case in ("smoke",*p.SCORES):
            cfg = dict(case=case,steps={"full":None,"decode":16,"smoke":p.STEPS}[case])
            for arm in ("layer","team"):
                row = {}
                try:
                    process(b,source,Path("/fixture")/p.MODEL,cfg,arm,row,intercept)
                    raise ValueError("Missing launch")
                except Stop:
                    eq(row["flags"],p.flags(case),"Dry flags")
                    eq(row["controls"],p.controls(case,arm),"Dry environment")


def compare(b, source, pins, out, case, records):
    need(sys.platform=="linux" and os.sysconf("SC_PAGE_SIZE")==4096,"Use Linux with 4 KiB pages")
    need(sorted(os.sched_getaffinity(0))==p.CPUS,"Use taskset -c 0,2,4")
    for key in p.prerequisites(case):
        p.validate(records,pins,key)
    cfg = p.config(case,pins,records)
    model = b.local.resolve_model(b.MODEL)
    need(model.name==p.MODEL and model.samefile(source/"models"/b.MODEL/p.MODEL),"Unexpected GGUF")
    files = [source/p.SERVER,source/p.CHECKER,model]

    def identity():
        need(sorted(os.sched_getaffinity(0))==p.CPUS,"Controller affinity")
        return [b.weight_cache.identity(k) for k in files]

    initial = identity()
    doc = dict(config=cfg,runs=[])
    try:
        with b.owned_gguf(model,p.MODEL_SHA,p.SIZE,True) as prepare:
            for i,arms in enumerate(cfg["order"]):
                rows = []
                doc["runs"].append(rows)
                for j,arm in enumerate(arms):
                    eq(identity(),initial,"Live inputs changed")
                    row = dict(arm=arm,index=i,position=j)
                    rows.append(row)
                    row["resident"] = prepare()
                    eq(row["resident"],0,"GGUF pages resident")
                    process(b,source,model,cfg,arm,row,subprocess.Popen)
                    eq(identity(),initial,"Changed during launch")
                    p.check_row(cfg,row,i,j)
                    print(p.progress(case,row),flush=True)
        need(snapshot(source)==pins,"Source or binary changed")
        doc["summary"] = p.metrics(cfg,doc["runs"])
        body = p.encode(doc)
        p.validate(records|{case:body},pins,case)
    except Exception as exc:
        doc["rejection"] = type(exc).__name__
        with out.with_suffix(".rejected.json").open("xb") as f:
            f.write(p.encode(doc))
        raise
    with out.open("xb") as f:
        f.write(body)
    need(out.read_bytes()==body,"Incomplete capture")
    for line in p.end(doc):
        print(line,flush=True)


def args_for(cli, phase):
    command = cli.add_parser(phase)
    command.add_argument("--pins",type=Path,required=True)
    if phase!="audit":
        command.add_argument("--source",type=Path,required=True)
    if phase=="prepare":
        for name in ("server","checker"):
            command.add_argument("--"+name+"-sha",required=True)
    if phase=="run":
        command.add_argument("--drop-gguf",required=True,action="store_true",
                             help="Advise away only the owned, locked and hash-checked GPT-OSS file")
        command.add_argument("--case",choices=p.CASES,required=True)
    if phase in ("run","audit"):
        command.add_argument("--out",type=Path,required=True)


def main():
    cli = ArgumentParser(description=__doc__)
    commands = cli.add_subparsers(dest="phase",required=True)
    for name in ("prepare","preflight","run","audit"):
        args_for(commands,name)
    a = cli.parse_args()
    if a.phase!="audit":
        source = a.source.resolve(strict=True)
        pins = snapshot(source)
        if a.phase=="prepare":
            info = p.identity(pins)
            need((info["server"],info["checker"])==(a.server_sha,a.checker_sha),"Different binaries")
        else:
            need(a.pins.read_bytes()==pins,"Different server, checker or source")
        b = helpers(source)
        if a.phase in ("preflight","prepare"):
            dry(b,source)
            if a.phase=="prepare":
                with a.pins.open("xb") as f:
                    f.write(pins)
            print("PASS launcher, checker, reference captures and manifest",p.digest(pins))
            return
    else:
        pins = a.pins.read_bytes()
    case = a.case if a.phase=="run" else a.out.stem.removeprefix("team106-")
    need(a.out.name=="team106-"+case+".json","Use team106-CASE.json")
    records = {k:a.out.with_name("team106-"+k+".json").read_bytes() for k in p.prerequisites(case)}
    if a.phase=="audit":
        records[case] = a.out.read_bytes()
        sys.stdout.buffer.write(p.console(p.validate(records,pins,case)))
        return
    need(not a.out.exists() and not a.out.with_suffix(".rejected.json").exists(),"Existing capture")
    compare(b,source,pins,a.out,case,records)


if __name__=="__main__":
    main()
