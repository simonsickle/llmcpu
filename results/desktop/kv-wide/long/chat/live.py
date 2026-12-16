"""Exercise the ordinary long-context Qwen3 command with and without the 8K extension."""
from argparse import ArgumentParser
from hashlib import file_digest,sha256
import json
import os
from pathlib import Path
import subprocess as sp
import sys

HERE=Path(__file__).resolve().parent
ROOT=next(p for p in HERE.parents if (p/"results/desktop/kv-wide/long/serve").is_dir())
LONG=ROOT/"results/desktop/kv-wide/long"
DOCUMENT="results/desktop/experts.md"
DOCUMENT_SHA="dc0dbb544f319a96346de17318c5f4b04d0b20f0399b99ab430975d6e84be4b0"
MODEL="models/qwen3-0.6b/Qwen3-0.6B-Q8_0.gguf"
MODEL_SHA="9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
QUESTION="According to the introduction, what percentage of cache misses does mixed mode assign to host computation? Give the percentage only."
ARGS=["scripts/local.py","qwen3-0.6b",QUESTION,"--context-file",DOCUMENT,
      "--ctx","8192","--threads","3","--batch-threads","3","--steps","32","--ubatch-size","256",
      "--weights","mapped","--mask","0x15","--batch-mask","0x15"]
MARKERS=["llmcpu paired KV "+k+"AVX-512" for k in ("","prefetch ","long ")]
BASE={"LLMCPU_KV512":"1","LLMCPU_KV512_PREFETCH":"1"}
SERVER="build/linux/bin/llama-server"


def need(value,reason):
    if not value:
        raise ValueError(reason)


def digest(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def pins():
    record=json.loads((LONG/"build.json").read_bytes())
    return dict(document=digest(ROOT/DOCUMENT),model=MODEL_SHA,driver=digest(Path(__file__)),
                scripts={k:h for k,h in record["sources"].items() if k.startswith("scripts/")},
                server=record["binary"])


def inputs(source,verify_model):
    ref=pins()
    need(ref["document"]==DOCUMENT_SHA==digest(source/DOCUMENT),"Document")
    for k,h in ref["scripts"].items():
        need(digest(source/k)==h,k)
    need(digest(source/SERVER)==ref["server"],"Executable")
    need(not (source/"build/desktop/bin/llama-server").exists(),"Ambiguous server")
    if verify_model:
        need(digest(source/MODEL)==MODEL_SHA,"Model")
    return ref


def run(repo,long):
    switches=BASE | ({"LLMCPU_KV512_LONG":"1"} if long else {})
    env=dict(PATH=os.environ["PATH"],LC_ALL="C.UTF-8",TMPDIR=os.environ["TMPDIR"],OPENBLAS_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",LLMCPU_REPORT_COMMAND="1",**switches)
    call=sp.run([sys.executable,"-B",*ARGS],cwd=repo,env=env,capture_output=True,timeout=480)
    need(call.returncode==0,"Launcher error "+call.stderr.decode(errors="replace")[-1200:])
    row,=[json.loads(s[14:]) for s in call.stderr.splitlines() if s.startswith(b"LLMCPU_RESULT ")]
    chat=row["chat"]
    need(call.stdout==(chat["text"]+"\n").encode(),"Unexpected visible text")
    times=chat["timings"]
    return dict(switches=switches,batch=row["batch"],weights=row["weights"],
                markers=[s for s in row["evidence"] if s.startswith("llmcpu paired KV")],
                prompt=times["prompt_n"],cached=times.get("cache_n",0),predicted=times["predicted_n"],
                answer=chat["text"],finish=chat["finish"],stdout_sha256=sha256(call.stdout).hexdigest())


def audit(doc):
    need(doc["argv"]==ARGS and doc["inputs"]==pins() and doc["inputs"]["document"]==DOCUMENT_SHA,"Input pins")
    a,b=doc["turns"]
    need(a["markers"]==[] and a["switches"]==BASE,"Control")
    need(b["markers"]==MARKERS and b["switches"]==BASE|{"LLMCPU_KV512_LONG":"1"},"Candidate")
    need(a==dict(b,markers=[],switches=BASE),"Different chat output")
    need(a["cached"]==0 and a["weights"]=="mapped" and 4096<a["prompt"]<=8192-32,"Context")
    need(1<a["predicted"]<=32 and a["answer"].strip() and a["finish"] in ("stop","length"),"Answer")
    need(a["stdout_sha256"]==sha256((a["answer"]+"\n").encode()).hexdigest(),"Visible bytes")


def main():
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("run","audit","preflight"))
    parser.add_argument("--source",type=Path)
    parser.add_argument("--out",type=Path)
    args=parser.parse_args()
    if args.action=="audit":
        doc=json.loads(args.out.read_bytes())
        audit(doc)
    else:
        source=args.source.resolve()
        files=inputs(source,args.action=="run")
        if args.action=="preflight":
            print("PASS launcher and server",files["server"])
            return
        need(os.sched_getaffinity(0)=={0,2,4},"CPU affinity")
        fail=args.out.with_suffix(".rejected.json")
        need(not any(f.exists() or f.is_symlink() for f in (args.out,fail)),"Use an unused output")
        doc=dict(argv=ARGS,inputs=files,turns=[])
        try:
            for flag in (False,True):
                doc["turns"].append(run(source,flag))
            audit(doc)
            need(files==inputs(source,False),"Changed inputs")
        except Exception:
            with fail.open("x") as f:
                json.dump(doc,f,indent=2)
            raise
        with args.out.open("x") as f:
            json.dump(doc,f,indent=2,allow_nan=False)
            f.write("\n")
    for turn in doc["turns"]:
        print(turn["prompt"],turn["predicted"],turn["markers"],repr(turn["answer"]))
    print("PASS",digest(args.out))


if __name__=="__main__":
    main()
