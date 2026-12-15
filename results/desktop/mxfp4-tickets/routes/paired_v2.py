"""Width-two replay diagnostic. Keep native differences and upstream differences separate."""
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

import audit
from audit import require
from capture import identity,read_scores
import pair_diff


def observe(arm, binary, model, single, report):
    steps = single["steps"]
    mask = hex(sum(1<<c for c in single["cpus"]))
    cmd = [binary,model,"3","3","2","32",str(steps),"--replay"]
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LLMCPU_REPLAY_MASK=mask, LLMCPU_REPLAY_BATCH_MASK=mask,
               LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_DEMAND="1")
    with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as hints:
        pass_fds = ()
        if arm=="observed":
            env.update(LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="1",
                       LLMCPU_ROUTE_FD=str(hints.fileno()))
            pass_fds = (hints.fileno(),)
        src.write(audit.packed(single["prefix_ids"]+single["decode_ids"]))
        src.seek(0)
        with subprocess.Popen(cmd,env=env,stdin=src,stdout=subprocess.PIPE,stderr=err,pass_fds=pass_fds) as proc:
            try:
                run = read_scores(proc.stdout,single)
                require(proc.wait(timeout=120)==0,"checker failed")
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
        require(len(windows)<=1,"inconsistent sliding window metadata")
        value = next(iter(windows),None)
        require(value==report.setdefault("swa_tokens",value),"different sliding windows")
        run["markers"] = sorted(s for s in lines if s.startswith("llmcpu "))
        audit.markers(arm,steps,run["markers"])
        if arm=="observed":
            hints.seek(0)
            report.update(pair_diff.actual(single,hints.read()))
        return run


def collect(args):
    require(not args.out.exists() and not args.out.is_symlink() and args.out.parent.is_dir(),"new output needed")
    paths = {k:p.resolve(strict=True) for k,p in (("source",args.single),("model",args.model),
                                               ("upstream",args.upstream),("observed",args.checker))}
    signatures = {k:identity(p) for k,p in paths.items()}
    single = audit.read(args.single)
    audit.validate(single,args.repo)
    digest = audit.sha(args.single.read_bytes())
    require(signatures["model"][2]==audit.SIZE,"model size")
    report = pair_diff.base(single,digest)
    report.update(format=2,runs={})

    def stable():
        require(sorted(os.sched_getaffinity(0))==single["cpus"] and
                signatures=={k:identity(p) for k,p in paths.items()},"CPU or input file changed")

    stable()
    with paths["model"].open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(hashlib.file_digest(fd,"sha256").hexdigest()==audit.GGUF,"GGUF hash mismatch")
        for arm in ("upstream","observed"):
            with paths[arm].open("rb") as exe:
                binary = hashlib.file_digest(exe,"sha256").hexdigest()
            if arm=="upstream":
                require(binary==single["runs"][arm]["binary_sha256"],"different upstream checker")
            stable()
            print(arm,binary,flush=True)
            run = observe(arm,paths[arm],paths["model"],single,report)
            stable()
            run["binary_sha256"] = binary
            report["runs"][arm] = run
            delta = pair_diff.score_delta(single["runs"]["upstream"],run)
            print(arm,run["scores_sha256"],"changed scores",len(delta["changed_scores"]),
                  "changed winners",delta["changed_winners"],flush=True)
    delta = report["comparison"] = pair_diff.compare(single,report)
    with args.out.open("x",encoding="utf-8") as out:
        json.dump(report,out)
        out.write("\n")
    print("width-two",delta["upstream_vs_observed"])
    print("width-two overlap",delta["histogram"],"changed layer pairs",len(delta["route_changes"]),
          "first",delta["route_changes"][:1],"window",report["swa_tokens"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("model","single","checker","out"):
        p.add_argument("--"+arg,type=Path,required=True)
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--upstream",type=Path,default=Path("build/upstream/bin/check-desktop-logits"))
    collect(p.parse_args())
