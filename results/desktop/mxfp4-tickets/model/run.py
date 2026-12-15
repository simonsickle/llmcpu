"""Run or audit a single-process four-arm GPT-OSS width-two ID replay."""
import argparse
import fcntl
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import study
from study import require


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def build_hashes(log):
    items={}
    for line in log.read_text().splitlines():
        m=re.fullmatch(r"([a-f0-9]{64})  (.+)",line)
        if m:
            key=Path(m[2]).name
            require(key not in items,"Duplicate build artifact")
            items[key]=m[1]
    require(set(study.ARCHIVES)<=set(items),"Incomplete archive evidence")
    return items


def host():
    def limit(name):
        path=Path("/sys/fs/cgroup")/name
        return path.read_text().strip() if path.is_file() else "unavailable"
    cpu=next(l.split(":",1)[1].strip() for l in Path("/proc/cpuinfo").read_text().splitlines()
             if l.startswith("model name"))
    return dict(cpu=cpu,memory_max=limit("memory.max"),cpu_max=limit("cpu.max"),
                page_size=os.sysconf("SC_PAGE_SIZE"))


def environment(cpus,stable=False):
    env={k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    mask=hex(sum(1<<c for c in cpus))
    env.update(LC_ALL="C",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
               LLMCPU_CHECK_ROW_MAJOR="1",LLMCPU_DEMAND="1",LLMCPU_STOCK="0",LLMCPU_AVX512="1",
               LLMCPU_TRACE="1",LLMCPU_REPLAY_MASK=mask,LLMCPU_REPLAY_BATCH_MASK=mask)
    if stable:
        env["LLMCPU_STABLE"]="15"
    return env


def markers(lines):
    forbidden=("threadpool create failed","failed to set affinity","not enough set bits",
               "cpu_repack","using device cuda","gpu model buffer size")
    require(not any(word in line.lower() for line in lines for word in forbidden),"Backend or affinity")
    weights=[line for line in lines if "model buffer size" in line]
    mapped=[re.search(r"\bCPU_Mapped\s+model buffer size\s*=\s*([0-9.]+) MiB",s) for s in weights]
    require(weights and all(mapped),"Mapped model evidence missing")
    return sorted(s for s in lines if s.startswith("llmcpu ")),round(sum(float(m[1]) for m in mapped),2)


def execute(a,ref):
    # The capture module and auditor come from the same reproducible routes study.
    capture=importlib.import_module("capture")
    require(Path(capture.__file__).resolve()==(a.routes/"capture.py").resolve(),"Wrong capture module")
    h=ref["single"]
    one=a.single.resolve(strict=True)
    exe=a.exe.resolve(strict=True)
    model=a.model
    if model is None:
        sys.path.insert(0,str(a.repo.resolve()/"scripts"))
        import local
        model=local.resolve_model("gpt-oss-20b")
    model=model.resolve(strict=True)
    files=[one,exe,model,study.ROOT/"replay.cpp",a.build_log,a.route_log]
    if ref["width"]==2:
        files.extend((a.paired,a.pair_log))
    if a.stable:
        files.append(a.ordered)
    before=[capture.identity(p) for p in files]
    own=build_hashes(a.build_log)
    related=build_hashes(a.route_log)
    linked={name:own[name] for name in study.ARCHIVES}
    require(all(v==related[k] for k,v in linked.items()),"Different static CPU archives")
    require(h["runs"]["observed"]["binary_sha256"] in related.values(),"Different route observer")
    if ref["width"]==2:
        linked_pairs=build_hashes(a.pair_log)
        require(all(v==linked_pairs[k] for k,v in linked.items()),"Different paired archives")
        require(study.control(ref)["binary_sha256"] in linked_pairs.values(),"Different paired observer")
        require(file_hash(a.paired)==ref["paired_sha256"],"Changed paired evidence")
        if a.stable:
            require(file_hash(a.ordered)==ref["ordered_sha256"],"Changed stable evidence")
    require(own[exe.name]==file_hash(exe) and own["replay.cpp"]==file_hash(files[3]),"Executable or source changed")
    require(before[2][2]==h["model_bytes"] and file_hash(one)==ref["capture_sha256"],"GGUF or capture changed")
    machine=host()
    def stable():
        require([capture.identity(p) for p in files]==before and h["cpus"]==sorted(os.sched_getaffinity(0)) and
                machine==host(),"Model, files, host policy or selected CPUs changed")
    stable()
    meta=dict(format=2,cpus=h["cpus"],layout="mapped",threads=3,strict=True,poll=0,stable=a.stable,
              width=ref["width"],paired_sha256=ref["paired_sha256"],ordered_sha256=ref["ordered_sha256"],
              gpu_layers=0,swa="default",host=machine,model_sha256=h["model_sha256"],
              history_sha256=h["history_sha256"],capture_sha256=ref["capture_sha256"],
              audit_sha256=ref["audit_sha256"],exe=own[exe.name],cpp=own["replay.cpp"],archives=linked)
    result=dict(meta=meta,phase=a.phase,trials=[])
    expected=[(i,j,w) for i,order in study.sequence(a.phase) for j,w in enumerate(order)]
    with model.open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(hashlib.file_digest(fd,"sha256").hexdigest()==h["model_sha256"],"GGUF digest")
        stable()
        print("Verified capture, archives, model and executable",meta["exe"],flush=True)
        with tempfile.TemporaryFile() as raw,tempfile.TemporaryFile() as log:
            proc=subprocess.run([exe,model,a.phase],input=study.packet(ref),env=environment(h["cpus"],a.stable),
                                stdout=raw,stderr=log)
            stable()
            log.seek(0)
            lines=[s.lstrip(".") for s in log.read().decode(errors="replace").splitlines()]
            raw.seek(0)
            payload=raw.read()
            if proc.returncode:
                diagnostic=a.out.with_name(a.out.name+".partial")
                with diagnostic.open("xb") as stream:
                    stream.write(payload)
                print("\n".join(lines[-20:]),file=sys.stderr)
                raise RuntimeError(f"Benchmark failed, {proc.returncode}. Prior complete records in {diagnostic}")
    records=[json.loads(s) for s in payload.splitlines()]
    require(len(records)==len(expected)+2,"Missing or extra records")
    result["setup"],result["trials"],result["complete"]=records[0],records[1:-1],records[-1]
    result["markers"],result["mapped_mib"]=markers(lines)
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("proof","time","single-proof","single"),default="time")
    p.add_argument("--stable",action="store_true",help="Ordered width-two verification only")
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--routes",type=Path,default=study.ROUTES)
    p.add_argument("--single",type=Path)
    p.add_argument("--paired",type=Path)
    p.add_argument("--ordered",type=Path)
    p.add_argument("--pair-log",type=Path)
    p.add_argument("--route-log",type=Path)
    p.add_argument("--build-log",type=Path,default=study.ROOT/"build.log")
    p.add_argument("--exe",type=Path,default=study.ROOT/"replay")
    p.add_argument("--model",type=Path)
    g=p.add_mutually_exclusive_group(required=True)
    g.add_argument("--out",type=Path)
    g.add_argument("--audit",type=Path)
    a=p.parse_args()
    a.single=a.single or a.routes/"database.json"
    a.route_log=a.route_log or a.routes/"build.log"
    a.pair_log=a.pair_log or a.routes/"build-pairs.log"
    if a.audit:
        report=json.loads(a.audit.read_bytes())
        a.phase=report["phase"]
        a.stable=report["meta"]["stable"]
    if a.phase.startswith("single"):
        require(not a.stable and not a.paired and not a.ordered,"Singleton requires its own control")
    else:
        a.paired=a.paired or a.routes/"paired-v2.json"
        require(a.stable or not a.ordered,"Specify --stable for the ordered control")
        if a.stable:
            a.ordered=a.ordered or a.routes/"paired-stable.json"
    ref=study.reference(a.routes,a.single,a.repo,a.paired,a.ordered)
    if not a.audit:
        require(a.out.parent.is_dir() and not a.out.exists() and not a.out.is_symlink(),"Use a fresh output")
        report=execute(a,ref)
        with a.out.open("x") as f:
            json.dump(report,f,separators=(",",":"),allow_nan=False)
            f.write("\n")
    summary=study.validate(report,ref)
    print("PASS",report["phase"],len(report["trials"]),"trials of",ref["single"]["compared_f32"],
          "FP32 scores plus prompt output",study.control(ref)["scores_sha256"])
    if ref["width"]==2:
        x=ref["single"]["runs"]["upstream"]["rows"]
        y=study.control(ref)["rows"]
        print("Difference from singleton",sum(a[1]!=b[1] for a,b in zip(x,y,strict=True)),
              "score rows and",sum(a[0]!=b[0] for a,b in zip(x,y,strict=True)),"winners")
    print("Resource counts",json.dumps(summary["counters"],separators=(",",":")))
    for width,result in summary.get("arms",{}).items():
        print(width,f"{result['median_ms']:.3f} ms, paired {result['median_ratio']:.4f}x, "
              f"wins {result['wins']}/8, timed counters {result['counters']}")


if __name__=="__main__":
    main()
