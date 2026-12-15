"""Serial fixed-history probes. No native build or model download is performed."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from protocol import Controls,HERE,NAMES,need,sources


def probe(ref,doc,checker,model):
    mask = hex(sum(1<<c for c in doc["cpus"]))
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               LLMCPU_REPLAY_MASK=mask,LLMCPU_REPLAY_BATCH_MASK=mask,
               LLMCPU_CHECK_ROW_MAJOR="1",LLMCPU_DEMAND="1",LLMCPU_TRACE="1",LLMCPU_AVX512="1",
               LLMCPU_STOCK="0",LLMCPU_STABLE=str(doc["stable"]))
    if doc["no_f32"]:
        env["LLMCPU_NO_F32"]="1"
    cmd = [checker,model,"3","3","2","32","64","--replay"]
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as hints:
        src.write(ref.audit.packed(ref.single["prefix_ids"]+ref.single["decode_ids"]))
        src.seek(0)
        env["LLMCPU_ROUTE_FD"] = str(hints.fileno())
        with subprocess.Popen(cmd,env=env,stdin=src,stdout=subprocess.PIPE,stderr=err,
                              pass_fds=(hints.fileno(),)) as proc:
            try:
                doc.update(ref.capture.read_scores(proc.stdout,ref.single))
                need(proc.wait(timeout=120)==0,"checker failure")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                err.seek(0)
                print("\n".join(err.read().decode(errors="replace").splitlines()[-12:]),file=sys.stderr)
                raise
        err.seek(0)
        lines = [s.lstrip(".") for s in err.read().decode(errors="replace").splitlines()]
        windows = {int(m[1]) for s in lines if (m:=re.search(r"\bn_swa\s*=\s*(\d+)\s*$",s))}
        need(windows=={128},"unexpected sliding window")
        doc["swa_tokens"] = windows.pop()
        doc["markers"] = sorted(s for s in lines if s.startswith("llmcpu "))
        hints.seek(0)
        raw = hints.read()
    from protocol import first_prefill
    doc["prefill"] = first_prefill(raw)
    inputs = dict(ref.single,prefill=doc["prefill"])
    doc.update(ref.pairs.actual(inputs,raw))
    doc["comparison"] = ref.analyze(doc)


def show(key,d):
    def counts(x):
        return (len(x["changed_rows"]),len(x["changed_winners"]),x["changed_layers"],x["first_change"])
    c = d["comparison"]
    print(key,"mask",d["stable"],"no_f32",d["no_f32"],"prefix",c["prefill_changes"],
          "vs single",counts(c["singleton"]),"vs ordinary",counts(c["ordinary"]),
          d["scores_sha256"][:12],flush=True)


def run(args):
    ref = Controls(args.routes,args.repo)
    cpus = sorted(os.sched_getaffinity(0))
    need(len(cpus)==3 and cpus[-1]<64,"choose three CPUs numbered below 64")
    paths = [p.resolve(strict=True) for p in (args.model,args.checker)]
    model,checker = paths
    signatures = [ref.capture.identity(p) for p in paths]
    code = sources()
    need(signatures[0][2]==ref.audit.SIZE,"model size")
    with checker.open("rb") as exe:
        binary = hashlib.file_digest(exe,"sha256").hexdigest()
    if not args.rebuilt:
        need(binary==ref.binary and cpus==ref.single["cpus"],"expected historical checker and CPU IDs")
    keys = args.only or list(NAMES)
    need(len(keys)==len(set(keys)) and all(k in NAMES for k in keys),"invalid case selection")
    args.out.mkdir(exist_ok=True)
    need(not args.out.is_symlink(),"output directory should be a regular directory")
    files = {k:args.out/(k+".json") for k in keys}
    need(all(not p.exists() and not p.is_symlink() for p in files.values()),"choose fresh result files")

    def fixed():
        need([ref.capture.identity(p) for p in paths]==signatures and
             sorted(os.sched_getaffinity(0))==cpus and sources()==code,"inputs or affinity changed")

    print("checking fixed model and checker",binary,flush=True)
    with model.open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        fixed()
        need(hashlib.file_digest(fd,"sha256").hexdigest()==ref.audit.GGUF,"GGUF fingerprint")
        for key,path in files.items():
            fixed()
            doc = ref.metadata(key,binary,cpus)
            probe(ref,doc,checker,model)
            fixed()
            ref.check(key,doc,args.rebuilt)
            with path.open("x",encoding="utf-8") as f:
                json.dump(doc,f,separators=(",",":"))
                f.write("\n")
            ref.check(key,ref.audit.read(path),args.rebuilt)
            show(key,doc)


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--routes",type=Path,default=HERE.parent/"routes")
    p.add_argument("--repo",type=Path,default=Path("."))
    for arg in ("model","checker","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--only",nargs="+",choices=tuple(NAMES))
    p.add_argument("--rebuilt",action="store_true",help="allow a new wrapper binary or three-CPU affinity")
    run(p.parse_args())
