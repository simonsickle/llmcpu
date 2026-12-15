"""Read the same singleton history as contiguous width-two groups and audit all hints."""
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
from capture import identity, read_scores
import verify


def observe(binary, model, single):
    steps = single["steps"]
    cmd = [binary,model,"3","3","2","32",str(steps),"--replay"]
    mask = hex(sum(1<<c for c in single["cpus"]))
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LLMCPU_REPLAY_MASK=mask, LLMCPU_REPLAY_BATCH_MASK=mask,
               LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_DEMAND="1",
               LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="1")
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as hints:
        env["LLMCPU_ROUTE_FD"] = str(hints.fileno())
        inp.write(audit.packed(single["prefix_ids"]+single["decode_ids"]))
        inp.seek(0)
        with subprocess.Popen(cmd, env=env, stdin=inp, stdout=subprocess.PIPE, stderr=err,
                              pass_fds=(hints.fileno(),)) as proc:
            try:
                run = read_scores(proc.stdout,single)
                require(proc.wait(timeout=120)==0,"width-two checker exit")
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
        require(len(windows)<=1, "inconsistent sliding window metadata")
        run["markers"] = sorted(s for s in lines if s.startswith("llmcpu "))
        audit.markers("observed",steps,run["markers"])
        hints.seek(0)
        raw = hints.read()
        for i, (actual,expected) in enumerate(zip(run["rows"],single["runs"]["upstream"]["rows"],strict=True)):
            if actual!=expected:
                print(f"width-two mismatch after input {i}, got {actual}, expected {expected}",file=sys.stderr)
                break
        return dict(observed=run, swa_tokens=next(iter(windows),None), **verify.grouped_events(single,raw))


def collect(args):
    require(not args.out.exists() and not args.out.is_symlink() and args.out.parent.is_dir(),
            "choose a new output JSON path")
    paths = [args.single.resolve(strict=True), args.model.resolve(strict=True), args.checker.resolve(strict=True)]
    signatures = [identity(p) for p in paths]
    single = audit.read(args.single)
    audit.validate(single,args.repo)
    digest = audit.sha(args.single.read_bytes())
    require(signatures[1][2]==audit.SIZE,"GPT-OSS GGUF size mismatch")

    def stable():
        require(single["cpus"]==sorted(os.sched_getaffinity(0)) and
                signatures==[identity(p) for p in paths],"CPU, singleton report, model or binary changed")

    stable()
    with paths[1].open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(hashlib.file_digest(fd,"sha256").hexdigest()==audit.GGUF, "GGUF hash mismatch")
        with paths[2].open("rb") as checker:
            binary_hash = hashlib.file_digest(checker,"sha256").hexdigest()
        stable()
        print("width-two", binary_hash, flush=True)
        report = verify.base(single,digest)
        report.update(observe(paths[2],paths[1],single))
        report["observed"]["binary_sha256"] = binary_hash
        stable()
    hist = verify.validate(single,digest,report)
    with args.out.open("x",encoding="utf-8") as out:
        json.dump(report,out,indent=2)
        out.write("\n")
    require(verify.verify(args.single,args.out,args.repo)==hist,"failed final audit")
    print("PASS",args.out,"hints",report["hints"],"FP32",report["compared_f32"],
          "actual aligned overlap [0..4]",hist)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("single","model","checker","out"):
        parser.add_argument("--"+name,type=Path,required=True)
    parser.add_argument("--repo",type=Path,default=Path("."))
    collect(parser.parse_args())
