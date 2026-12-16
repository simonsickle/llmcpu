"""Exercise the unmodified chat command on a long Markdown reference."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

MODEL="qwen3-0.6b"
GGUF="Qwen3-0.6B-Q8_0.gguf"
MODEL_HASH="9465e63a22add5354d9bb4b99e90117043c7124007664907259bd16d043bb031"
DOCUMENT="results/desktop/row-forecast.md"
DOC_HASH="2719e0db836ea5ccca9f79d5060f6ec79bda600703d4ba7609d9af51a02d4a1d"
PROMPT="Which two command-line options enable RowForecast? Give both complete options and explain in one sentence what checks each prediction."
MARK="llmcpu paired KV AVX-512"
APP="scripts/local.py"
CMD=[APP,MODEL,PROMPT,"--context-file",DOCUMENT,"--ctx","4096","--threads","3","--batch-threads","3",
     "--steps","96","--ubatch-size","256","--mask","0x15","--batch-mask","0x15","--weights"]

def require(ok,what):
    if not ok:raise ValueError(what)

def digest(path):
    h=sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda:f.read(1<<20),b""):h.update(chunk)
    return h.hexdigest()

def run(repo,layout,wide):
    env={"PATH":os.environ["PATH"],"LC_ALL":"C.UTF-8","PYTHONDONTWRITEBYTECODE":"1","TMPDIR":os.environ["TMPDIR"],
         "LLMCPU_REPORT_COMMAND":"1","OPENBLAS_NUM_THREADS":"1"}
    if wide:env["LLMCPU_KV512"]="1"
    p=subprocess.run([sys.executable,"-B",*CMD,layout],cwd=repo,env=env,capture_output=True,timeout=300)
    if p.returncode:
        raise ValueError("CLI returned %d: %s"%(p.returncode,p.stderr.decode(errors="replace")[-1000:]))
    records=[s[len(b"LLMCPU_RESULT "):] for s in p.stderr.splitlines() if s.startswith(b"LLMCPU_RESULT ")]
    require(len(records)==1,"Expected one launcher report")
    r=json.loads(records[0])
    # Preserve the kernel and count only. Incidental log messages and file paths stay local.
    chat=r["chat"]
    require((chat["text"]+"\n").encode()==p.stdout,"Visible output")
    print("wide" if wide else "control",r["weights"],r["batch"],chat["finish"],chat["timings"],
          r["evidence"].count(MARK),repr(chat["text"]),flush=True)
    return dict(wide=wide,markers=r["evidence"].count(MARK),weights=r["weights"],batch=r["batch"],
                prompt=chat["timings"]["prompt_n"],cached=chat["timings"].get("cache_n",0),
                predicted=chat["timings"]["predicted_n"],text=chat["text"],finish=chat["finish"],
                stdout_sha256=sha256(p.stdout).hexdigest())

def audit(r):
    layout=r["layout"]
    require(layout in ("mapped","repack") and r["argv"]==CMD+[layout],"Command")
    require(r["model_sha256"]==MODEL_HASH and r["document_sha256"]==DOC_HASH and
            r["driver_sha256"]==digest(Path(__file__)),"Inputs")
    a,b=r["requests"]
    for wide,entry in enumerate((a,b)):
        require(entry["wide"] is bool(wide) and type(entry["markers"]) is int and entry["markers"]==wide,
                "Dispatch")
        require(entry["cached"]==0 and entry["weights"]==layout and 2048<entry["prompt"]<=4000,"Context")
        require(1<entry["predicted"]<=96 and entry["text"] and entry["finish"] in ("length","stop"),"Output")
        require(entry["stdout_sha256"]==sha256((entry["text"]+"\n").encode()).hexdigest(),"Bytes")
    require(a==dict(b,wide=False,markers=0),"Chat result changed")

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",type=Path,default=Path.cwd())
    p.add_argument("--weights",choices=("mapped","repack"),required=True)
    p.add_argument("--server-sha",required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    repo=args.repo.resolve()
    require(not args.out.exists() and not args.out.with_suffix(".rejected.json").exists(),"Output already exists")
    require(os.sched_getaffinity(0)=={0,2,4},"CPU affinity")
    binary=repo/"build/linux/bin/llama-server"
    require(not (repo/"build/desktop/bin/llama-server").exists(),"Ambiguous launch")
    require(digest(binary)==args.server_sha,"Server")
    require(digest(repo/"models"/MODEL/GGUF)==MODEL_HASH and digest(repo/DOCUMENT)==DOC_HASH,"Inputs")
    names=[APP,*("scripts/"+s+".py" for s in ("cpu_cache","fetch_desktop","weight_cache","prefix_cache",
          "prepare_dense","prepare_palette","prepare_projection","prepare_screen"))]
    pins={n:digest(repo/n) for n in names}
    r=dict(layout=args.weights,argv=CMD+[args.weights],document_sha256=DOC_HASH,model_sha256=MODEL_HASH,
           binary_sha256=args.server_sha,driver_sha256=digest(Path(__file__)),sources=pins,
           requests=[run(repo,args.weights,x) for x in (False,True)])
    data=json.dumps(r,indent=2,ensure_ascii=False,allow_nan=False)+"\n"
    try:
        audit(r)
        require(digest(binary)==args.server_sha and pins=={n:digest(repo/n) for n in names},"Final identity")
    except Exception:
        with args.out.with_suffix(".rejected.json").open("x") as f:f.write(data)
        raise
    with args.out.open("x") as f:f.write(data)
    print("PASS",digest(args.out))

if __name__=="__main__":main()
