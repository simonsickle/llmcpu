"""Independent width-two replay using the existing ordered verification mode."""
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

STABLE = "llmcpu verification order 15"


def run(args):
    require(not args.out.exists() and not args.out.is_symlink() and args.out.parent.is_dir(),"new output needed")
    paths = [p.resolve(strict=True) for p in (args.single,args.model,args.checker)]
    signatures = [identity(p) for p in paths]
    single = audit.read(paths[0])
    audit.validate(single,args.repo)
    report = pair_diff.base(single,audit.sha(paths[0].read_bytes()))
    report.update(format=3,stable=15)
    steps = single["steps"]
    mask = hex(sum(1<<c for c in single["cpus"]))
    require(signatures[1][2]==audit.SIZE,"GGUF size")

    def stable():
        require(sorted(os.sched_getaffinity(0))==single["cpus"] and
                signatures==[identity(p) for p in paths],"CPU or input file changed")

    stable()
    with paths[1].open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(hashlib.file_digest(fd,"sha256").hexdigest()==audit.GGUF,"GGUF hash mismatch")
        with paths[2].open("rb") as exe:
            binary = hashlib.file_digest(exe,"sha256").hexdigest()
        print("ordered width-two",binary,flush=True)
        cmd = [paths[2], paths[1], "3","3","2","32",str(steps),"--replay"]
        env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
        env.update(LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                   LLMCPU_REPLAY_MASK=mask, LLMCPU_REPLAY_BATCH_MASK=mask,
                   LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_DEMAND="1",
                   LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="1", LLMCPU_STABLE="15")
        with tempfile.TemporaryFile() as src, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as hints:
            env["LLMCPU_ROUTE_FD"]=str(hints.fileno())
            src.write(audit.packed(single["prefix_ids"]+single["decode_ids"]))
            src.seek(0)
            stable()
            with subprocess.Popen(cmd,env=env,stdin=src,stdout=subprocess.PIPE,stderr=err,
                                  pass_fds=(hints.fileno(),)) as proc:
                try:
                    obs = read_scores(proc.stdout,single)
                    require(proc.wait(timeout=120)==0,"checker failed")
                except BaseException:
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait()
                    err.seek(0)
                    print("\n".join(err.read().decode(errors="replace").splitlines()[-12:]),file=sys.stderr)
                    raise
            stable()
            err.seek(0)
            lines = [s.lstrip(".") for s in err.read().decode(errors="replace").splitlines()]
            windows = {int(m[1]) for s in lines if (m:=re.search(r"\bn_swa\s*=\s*(\d+)\s*$",s))}
            require(len(windows)<=1,"inconsistent sliding window metadata")
            report["swa_tokens"] = next(iter(windows),None)
            obs.update(binary_sha256=binary,markers=sorted(s for s in lines if s.startswith("llmcpu ")))
            audit.markers("observed",steps,obs["markers"])
            require(obs["markers"].count(STABLE)==1,"ordered verification marker missing")
            report["observed"] = obs
            hints.seek(0)
            report.update(pair_diff.actual(single,hints.read()))
    delta = pair_diff.score_delta(single["runs"]["upstream"],obs)
    counts = sum((int(report["occupied"][g][layer],16) != int(a,16)|int(b,16) or
                  int(report["shared"][g][layer],16) != int(a,16)&int(b,16))
                 for g in range(steps//2)
                 for layer,(a,b) in enumerate(zip(single["masks"][2*g],single["masks"][2*g+1],strict=True)))
    with args.out.open("x",encoding="utf-8") as out:
        json.dump(report,out)
        out.write("\n")
    print("scores",obs["scores_sha256"],"window",report["swa_tokens"],
          "changed layer pairs",counts,"changed score rows",len(delta["changed_scores"]),
          "changed winners",delta["changed_winners"])
    require(not counts and not any(delta.values()),"ordered grouped divergence")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("single","model","checker","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path("."))
    run(parser.parse_args())
