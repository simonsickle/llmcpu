"""Optional sequential smoke test. Run only on an idle guest after the rebuild."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import mkdtemp
import json, os, shutil, subprocess as sp, sys

ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/"results/desktop/kv-wide/long/chat"))
import live

cli=ArgumentParser(description=__doc__)
cli.add_argument("run",type=Path,help="Successful rebuild run directory with binaries.sha256")
cli.add_argument("--only",choices=("preset","reductions","profile","restricted"))
args=cli.parse_args()
pins=args.run/"binaries.sha256"
head=(args.run/"commit").read_text().strip()
live.need(sorted(os.sched_getaffinity(0))==[0,2,4] and not (ROOT/"build/desktop/bin/llama-server").exists(),
          "Use CPUs 0,2,4 and the normal Linux installation")
sp.run(["sha256sum","--quiet","-c",pins],check=True)
live.need(sp.check_output(["git","rev-parse","HEAD"],text=True).strip()==head,"Different installed revision")
live.need(live.digest(ROOT/live.MODEL)==live.MODEL_SHA and live.digest(ROOT/live.DOCUMENT)==live.DOCUMENT_SHA,
          "Different model or article")
results=Path(mkdtemp(prefix="article.",dir=args.run))
print("Records",results,flush=True)
programs={"preset":live.SERVER,"reductions":live.SERVER,
          "profile":live.SERVER+"-profile","restricted":"build/desktop-avx2/bin/llama-server"}
cmd=[*live.ARGS,"--tuned-ops"]
for case,program in programs.items():
    if args.only and args.only!=case: continue
    source=ROOT
    if program!=live.SERVER:
        # Keep the launcher and args identical. Select a different, real
        # server binary through a test-only export rather than a mock.
        source=results/case
        shutil.copytree(ROOT/"scripts",source/"scripts",ignore=shutil.ignore_patterns("__pycache__"))
        for key in ("models","results",".deps"):
            (source/key).symlink_to(ROOT/key)
        (source/live.SERVER).parent.mkdir(parents=True)
        (source/live.SERVER).symlink_to(ROOT/program)
    live.need((source/live.SERVER).samefile(ROOT/program),"Server choice")
    live.need(live.digest(source/live.ARGS[0])==live.digest(ROOT/live.ARGS[0]),"Launcher mismatch")
    extra={} if case=="preset" else dict(LLMCPU_FA512_MAX="1",LLMCPU_FA512_SOFTMAX="1")
    env=dict(PATH=os.environ["PATH"],TMPDIR="/dev/shm",LC_ALL="C.UTF-8",OPENBLAS_NUM_THREADS="1",
             PYTHONDONTWRITEBYTECODE="1",LLMCPU_REPORT_COMMAND="1",**extra)
    proc=sp.run([sys.executable,"-B",*cmd],cwd=source,env=env,capture_output=True,timeout=480)
    live.need(proc.returncode==0,"Launcher failed "+proc.stderr.decode(errors="replace")[-600:])
    record,=[json.loads(x.removeprefix(b"LLMCPU_RESULT ")) for x in proc.stderr.splitlines()
             if x.startswith(b"LLMCPU_RESULT ")]
    trace=record["evidence"]
    hits=[x for x in trace if x.startswith(("llmcpu tiled attention ","llmcpu paired KV "))]
    profiles=sum(x.startswith("llmcpu profile ") for x in trace)
    chat=record["chat"]
    t=chat["timings"]
    result=dict(revision=head,mode=case,command=cmd,extra=extra,program=program,binary=live.digest(ROOT/program),
                model_sha256=live.MODEL_SHA,document_sha256=live.DOCUMENT_SHA,launcher_sha256=live.digest(ROOT/cmd[0]),
                answer=chat["text"],stop=chat["finish"],prompt=t["prompt_n"],generated=t["predicted_n"],
                cached=t.get("cache_n",0),weights=record["weights"],batch=record["batch"],
                profile_graphs=profiles,attention=hits,stdout=proc.stdout.decode(),
                status=[line for line in proc.stderr.decode(errors="replace").splitlines() if line.startswith("qwen3-0.6b ")])
    with (results/(case+".json")).open("x") as f:
        json.dump(result,f,indent=2,sort_keys=True)
        f.write("\n")
    live.need((result["answer"],result["stop"],result["prompt"],result["generated"],result["cached"],
               result["weights"],result["stdout"])==("50%","stop",5242,4,0,"mapped","50%\n"),"Work or output mismatch")
    live.need(result["batch"]["threads"]==3 and result["batch"]["mask"]=="0x15","Unexpected pool")
    live.need(bool(profiles)==(case=="profile"),"Unexpected profile state")
    live.need(not any("using device CUDA" in line for line in trace),"Non-CPU execution")
    if case=="restricted":
        live.need(not hits and not any("VNNI" in line or "AVX-512" in line for line in trace),"Unexpected wide use")
    else:
        wanted=["","K pack ","mask "]+(["max ","softmax "] if extra else [])
        expected=["llmcpu tiled attention "+k+"AVX-512" for k in wanted]+live.MARKERS
        live.need(sorted(hits)==sorted(expected),"Attention choices")
    print("PASS",case,result["binary"],result["answer"],"profile graphs",profiles,flush=True)
sp.run(["sha256sum","--quiet","-c",pins],check=True)
