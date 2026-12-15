"""Replay only the public PP32 database continuation on two independent CPU checkers."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import struct
import subprocess
import sys
import tempfile

import audit
from audit import require


def identity(p):
    st = p.stat()
    require(stat.S_ISREG(st.st_mode), "expected a regular file")
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def read_scores(stream, history):
    n = history["steps"]
    require(stream.read(128)==audit.packed(history["prefix_ids"]), "wrong prefixed IDs")
    require(stream.read(12)==audit.packed([0x4c435055,audit.WIDTH,n]), "bad score header")
    scores = hashlib.sha256()
    rows = []
    for i, item in enumerate(history["decode_ids"]):
        token, top = struct.unpack("<ii",stream.read(8))
        require(token==item and 0<=top<audit.WIDTH, f"unexpected token or winner at {i}")
        row = stream.read(audit.WIDTH*4)
        require(len(row)==audit.WIDTH*4, f"truncated row {i}")
        scores.update(row)
        rows.append([top,audit.sha(row)])
    require(not stream.read(1),"trailing scores")
    return dict(rows=rows, scores_sha256=scores.hexdigest())


def replay(arm, binary, model, history):
    steps = history["steps"]
    cmd = [binary,model,"3","3","1","32",str(steps),"--replay"]
    mask = hex(sum(1<<c for c in history["cpus"]))
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               LLMCPU_REPLAY_MASK=mask, LLMCPU_REPLAY_BATCH_MASK=mask,
               LLMCPU_CHECK_ROW_MAJOR="1", LLMCPU_DEMAND="1")
    with tempfile.TemporaryFile() as inp, tempfile.TemporaryFile() as err, tempfile.TemporaryFile() as hints:
        pass_fds = ()
        if arm=="observed":
            env.update(LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="1",
                       LLMCPU_ROUTE_FD=str(hints.fileno()))
            pass_fds = (hints.fileno(),)
        inp.write(audit.packed(history["prefix_ids"]+history["decode_ids"]))
        inp.seek(0)
        with subprocess.Popen(cmd, env=env, stdin=inp, stdout=subprocess.PIPE, stderr=err,
                              pass_fds=pass_fds) as proc:
            try:
                result = read_scores(proc.stdout,history)
                require(proc.wait(timeout=120)==0,f"{arm} checker failure")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                err.seek(0)
                print("\n".join(err.read().decode(errors="replace").splitlines()[-12:]),file=sys.stderr)
                raise
        err.seek(0)
        lines = [s.lstrip(".") for s in err.read().decode(errors="replace").splitlines()]
        result["markers"] = sorted(s for s in lines if s.startswith("llmcpu "))
        audit.markers(arm, steps, result["markers"])
        hints.seek(0)
        events = hints.read()
        if arm=="observed":
            history.update(audit.decode_events(events,steps))
        else:
            require(not events, "unwrapped checker emitted events")
        return result


def collect(args):
    require(not args.out.exists() and not args.out.is_symlink() and args.out.parent.is_dir(),
            "choose a new output JSON path")
    history, published = audit.source(args.steps,args.repo)
    paths = {"model":args.model.resolve(strict=True),
             "upstream":args.upstream.resolve(strict=True), "observed":args.checker.resolve(strict=True)}
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus)==3 and cpus[-1]<64,"taskset to three CPUs numbered below 64")
    history.update(cpus=cpus, runs={})
    signatures = {k:identity(p) for k,p in paths.items()}
    require(signatures["model"][2]==audit.SIZE,"GPT-OSS GGUF size mismatch")

    def stable():
        require(cpus==sorted(os.sched_getaffinity(0)) and
                signatures=={k:identity(p) for k,p in paths.items()}, "CPU, model or binary changed")

    with paths["model"].open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stable()
        require(hashlib.file_digest(fd,"sha256").hexdigest()==audit.GGUF, "GGUF hash mismatch")
        for arm in ("upstream","observed"):
            stable()
            with paths[arm].open("rb") as f:
                binary_hash = hashlib.file_digest(f,"sha256").hexdigest()
            print(arm, binary_hash, flush=True)
            run = replay(arm,paths[arm],paths["model"],history)
            stable()
            run["binary_sha256"] = binary_hash
            for i, expected in enumerate(published):
                require(run["rows"][i]==expected,
                        f"{arm} public mismatch after input {i}, got {run['rows'][i]}, expected {expected}")
            history["runs"][arm] = run
            print(arm, "rows", len(run["rows"]), "public matches", len(published),
                  "scores",run["scores_sha256"], flush=True)

    history["overlap"] = audit.overlaps(history["masks"])
    hist = audit.validate(history,args.repo)
    with args.out.open("x",encoding="utf-8") as out:
        for k,v in history.items():
            if k=="format":
                out.write("{\n")
            else:
                out.write(",\n")
            out.write("  "+json.dumps(k)+": ")
            if k in ("prefill","masks"):
                out.write("[\n    "+",\n    ".join(json.dumps(row) for row in v)+"\n  ]")
            else:
                out.write(json.dumps(v))
        out.write("\n}\n")
    require(audit.validate(audit.read(args.out),args.repo)==hist,"audit after write")
    print("PASS",args.out,"hints",history["hints"],"FP32",history["compared_f32"],
          "aligned shared experts [0..4]",hist,"all adjacent",history["overlap"]["neighbors"]["histogram"])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--checker",type=Path,required=True)
    parser.add_argument("--upstream",type=Path,default=Path("build/upstream/bin/check-desktop-logits"))
    parser.add_argument("--repo",type=Path,default=Path("."))
    parser.add_argument("--steps",type=int,choices=(32,64),default=64)
    parser.add_argument("--out",type=Path,required=True)
    collect(parser.parse_args())
