"""Replay both Qwen launchers on their combined source and compare archived controls."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import signal
import subprocess as sp
import sys
from types import ModuleType

HERE = Path(__file__).resolve().parent
REL = Path("results/desktop")
D = next(r/REL for r in HERE.parents if (r/REL/"grammar-qwen/forecast/command/command.py").is_file())
CMD = D/"grammar-qwen/forecast/command"
BATCH = D/"batching/prefix-blocks/tuned"
LOCAL = "scripts/local.py"
CTX = 2048
CASES = {
    "qwen3-0.6b":("q3","7b4d2dbe08cc43c6709d0961eab4b4eb6f4a0b1a6106f45720c1503943772a87"),
    "qwen2.5-1.5b":("q2","50ce4dbdbf67cb6c38ab271c2880e14f1711d597d76eea590d2989b1920b3e7d"),
}
ARGV = ["scripts/batch_prompts.py","qwen3-4b","--ctx","2048","--slots","1","--weights","mapped",
        "--raw","--threads","3","--mask","0x15","--steps","4","--reuse-prefix","--tuned-ops"]


def require(ok,why):
    if not ok:
        raise ValueError(why)


def pinned(path,h):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest()==h,"Changed input "+path.name)
    return raw


def driver(path,h):
    module = ModuleType("combined_"+path.stem)
    module.__file__ = str(path)
    exec(compile(pinned(path,h),str(path),"exec"),module.__dict__)
    return module


q = driver(CMD/"command.py","e21872582d8a2febdf09a75f161bbd352cbf7e1321c00c323cc2b5891df351be")
b = driver(BATCH/"tuned.py","79a8135d5cdea2fca657826cfcb45837b9de668f69e3d1770a07ecb6968ba28c")
Q_PINS = pinned(CMD/"launch.sha256","4e65306be7eba660de860ce160e92c3d710838e4c358661e9a113e3235aa9858")
B_PINS = pinned(BATCH/"launch.sha256","a1ecab51805742f67d70b34a7c3d64d897c16eeb5e1d55c68b2440bb0680e603")


def manifest(local_sha,server_sha):
    entries = b.identity(B_PINS)
    command = b.table(Q_PINS)
    for h in (local_sha,server_sha):
        require(len(h)==64 and bytes.fromhex(h).hex()==h,"Invalid SHA-256")
    require(local_sha not in (entries[LOCAL],command[LOCAL]),"Need both sets of launcher changes")
    for folder,h in ((CMD.parent/"fence","81058b5a1d18bd4a1de31aa01ca176e27b3b2e4bf4867a5ee24598d7f116f4c5"),
                     (CMD,"25581f1177a6c36e6415a188a99f5c1653777f81b674146b152feb90068b1635")):
        entries.update(b.table(pinned(folder/"after.sha256",h)))
    entries.update({LOCAL:local_sha,b.BINARY:server_sha,"driver/check.py":q.runner.sha(Path(__file__))})
    return b.ledger(entries)


def snapshot(src,pins):
    entries = b.table(pins)
    require(not (src/"build/desktop/bin/llama-server").exists(),"Ambiguous server")
    for name,h in entries.items():
        if not name.startswith("driver/"):
            require(q.runner.sha(src/name)==h,"Changed input "+name)
    expected = b.table(Q_PINS)
    for key in (b.BINARY,LOCAL,"scripts/batch_prompts.py"):
        expected[key] = entries[key]
    require(q.manifest(src)==b.ledger(expected),"Unrecognized native file, launcher or server")


def schema_control(model):
    label,h = CASES[model]
    raw = gzip.decompress(pinned(CMD/"raw"/f"schema112-{label}-check.json.gz",h))
    doc = q.validate(raw,Q_PINS)
    require(doc["model"]==model,"Incorrect schema reference")
    return doc["config"],q.p.audit_run(doc["config"],"proof","both",doc["scores"]["B"],["list"])


def batch_control():
    raw = pinned(BATCH/"raw/batch110-2048-check.json.gz",
                 "75f27ea502f9db47f52f28aa9660ebfbd423bb8ad783d9b5fbb801da76c96706")
    doc = b.validate(gzip.decompress(raw),B_PINS)
    require(doc["config"]["context"]==CTX and doc["phase"]=="check","Wrong batch reference")
    return doc["config"],doc["rounds"][0]["runs"]["tuned"]


def audit(raw,pins):
    doc = json.loads(raw)
    require(raw==b.encode(doc) and set(doc)=={"manifest","lists","batch","queue"} and
            doc["manifest"]==b.digest(pins) and set(doc["lists"])==set(CASES),"Report identity")
    for model in CASES:
        cfg,ref = schema_control(model)
        pair = doc["lists"][model]
        require(set(pair)=={"diagnostic","cli"},"Incomplete list check")
        now = q.p.audit_run(cfg,"proof","both",pair["diagnostic"],["list"])
        require(b.encode(now)==b.encode(ref),"Different schema decisions, proposals, scores or output")
        q.turn(pair["cli"],model,"B",ref["list"])
    cfg,ref = batch_control()
    run = doc["batch"]
    rows = b.check_arm(cfg,"tuned",run,True,ref["rows"],True)
    # The short-lived server can finish on its own or be stopped after the queue.
    require(b.encode(run | {"exit_status":ref["exit_status"]})==b.encode(ref),"Different queue trace")
    answers = [dict(id=r["name"],response=r["text"],stop="limit",prompt_tokens=len(r["ids"]),
                    generated_tokens=len(r["tokens"])) for r in rows]
    expected = dict(argv=ARGV,exit=0,stdout="".join(json.dumps(a)+"\n" for a in answers),
                    stderr="".join(s+"\n" for s in ref["status"]))
    require(b.encode(doc["queue"])==b.encode(expected),"Different directory stdout, exit or attention status")
    return doc


def queue(src):
    p,_ = b.protocol(CTX)
    data = "".join(json.dumps(dict(id=k,prompt=v))+"\n" for k,v in p.documents(CTX))
    env = dict(PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"),
               LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    proc = sp.Popen([sys.executable,"-B",*ARGV],env=env,cwd=src,stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE,
                    start_new_session=True)
    try:
        out,err = proc.communicate(data.encode(),timeout=180)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGKILL)
            proc.wait()
    return dict(argv=ARGV,exit=proc.returncode,stdout=out.decode(),stderr=err.decode())


def live(src,pins,path):
    rejected = path.with_suffix(".rejected.json")
    require(path!=rejected and not any(os.path.lexists(p) for p in (path,rejected)),"Need fresh report paths")
    snapshot(src,pins)
    _,transport = b.protocol(CTX)
    modules = transport.load(src)
    local = modules[2]
    require(local.ROOT==src and local.runtime("cpu",None,{})==src/b.BINARY,"Wrong launcher")
    code = q.runner.manifest(src)
    doc = dict(manifest=b.digest(pins),lists={})
    try:
        for model in CASES:
            cfg,_ = schema_control(model)
            gguf = local.resolve_model(model)
            require(gguf.samefile(src/"models"/model/cfg["filename"]),"Wrong schema model")
            row = doc["lists"][model] = dict(cli=dict(arm="B"))
            with q.runner.inputs(src,gguf,cfg,code) as check:
                row["diagnostic"] = q.runner.launch(local,gguf,cfg,"proof","both",["list"])
                check()
                q.invoke(src,model,row["cli"])
        cfg,_ = batch_control()
        alias = cfg["model"]
        gguf = local.resolve_model(alias)
        require(gguf.samefile(src/"models"/alias/local.MODEL_FILES[alias]),"Wrong directory model")
        lock = dict(filename=gguf.name,size=gguf.stat().st_size,model_sha256=cfg["model_sha256"])
        with q.runner.inputs(src,gguf,lock,code) as check:
            doc["batch"] = b.launch(src,modules,gguf,cfg,"tuned",True)
            check()
            doc["queue"] = queue(src)
        snapshot(src,pins)
        raw = b.encode(doc)
        audit(raw,pins)
    except BaseException:
        b.publish(rejected,b.encode(doc))
        raise
    b.publish(path,raw)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("prepare","run","audit"))
    cli.add_argument("--source",type=Path)
    cli.add_argument("--pins",type=Path,required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--local-sha")
    cli.add_argument("--server-sha",default=b.table(Q_PINS)[b.BINARY])
    args = cli.parse_args()
    if args.action=="prepare":
        require(args.source and args.local_sha and args.out is None,"Prepare with --source and --local-sha")
        pins = manifest(args.local_sha,args.server_sha)
        snapshot(args.source.resolve(strict=True),pins)
        for model in CASES:
            schema_control(model)
        batch_control()
        b.publish(args.pins,pins)
        print("PASS manifest",b.digest(pins))
        return
    require(args.out and not args.local_sha,"Supply --out, use --local-sha only to prepare")
    pins = args.pins.read_bytes()
    require(pins==manifest(b.table(pins)[LOCAL],args.server_sha),"Unrecognized manifest")
    if args.action=="run":
        require(args.source,"Need --source")
        live(args.source.resolve(strict=True),pins,args.out)
    raw = args.out.read_bytes()
    doc = audit(raw,pins)
    print("Combined server",b.table(pins)[b.BINARY])
    for model in CASES:
        reply = doc["lists"][model]["cli"]["report"]["chat"]
        t = reply["timings"]
        print(model,t["predicted_n"]*q.p.VOCAB,"FP32 values,",t["draft_n_accepted"],"accepted of",t["draft_n"])
    rows = doc["batch"]["rows"]
    print("qwen3-4b",sum(len(r["tokens"]) for r in rows)*batch_control()[0]["width"],
          "FP32 values,",sum(r["cache_n"] for r in rows),"cached tokens")
    print("PASS",b.digest(raw))


if __name__=="__main__":
    main()
