"""Run or audit the fixed 64-step GPT-OSS singleton scheduling comparison."""
import argparse
import fcntl
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import single as s
from single import require


def digest(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def host():
    def limit(name):
        path = Path("/sys/fs/cgroup") / name
        return path.read_text().strip() if path.is_file() else "unavailable"
    cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(cpu=cpu, memory_max=limit("memory.max"), cpu_max=limit("cpu.max"), page_size=os.sysconf("SC_PAGE_SIZE"))


def environment():
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_","GGML_","LLAMA_"))}
    env.update(LC_ALL="C",OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",LLMCPU_CHECK_ROW_MAJOR="1",
               LLMCPU_DEMAND="1",LLMCPU_STOCK="0",LLMCPU_AVX512="1",LLMCPU_TRACE="1",
               LLMCPU_REPLAY_MASK="0x15",LLMCPU_REPLAY_BATCH_MASK="0x15")
    return env


def markers(lines):
    forbidden = ("threadpool create failed","failed to set affinity","not enough set bits",
                 "cpu_repack","using device cuda","gpu model buffer size")
    require(not any(k in line.lower() for line in lines for k in forbidden), "Backend or affinity")
    mapped = [re.search(r"\bCPU_Mapped\s+model buffer size\s*=\s*([0-9.]+) MiB",line)
              for line in lines if "model buffer size" in line]
    require(mapped and all(mapped), "Mapped model evidence missing")
    return sorted(line for line in lines if line.startswith("llmcpu ")), round(sum(float(m[1]) for m in mapped),2)


def build(directory):
    receipt = s.receipt((directory/"build.sha256").read_bytes())
    binaries = {mode:digest(directory/mode) for mode in ("proof","time")}
    require(receipt == {**s.archives(),**binaries,**{k:digest(s.HERE/k) for k in ("build.sh","replay.cpp")}},
            "Executable, source or static link receipt changed")
    return binaries


def execute(args, ref, proof):
    out = args.out
    partial = out.with_name(out.name+".partial")
    require(out.parent.is_dir() and not any(p.exists() or p.is_symlink() for p in (out,partial)),
            "Choose an unused report path")
    model = args.model
    if model is None:
        sys.path.insert(0,str(s.ROOT/"scripts"))
        import local
        model = local.resolve_model("gpt-oss-20b")
    model = model.resolve(strict=True)
    directory = args.build.resolve(strict=True)
    files = [directory/k for k in ("proof","time","build.sha256")] + [model]
    if args.proof:
        files.append(args.proof)
    state = [identity(p) for p in files]
    binary = build(directory)
    machine = host()
    policy = s.policy(ref)
    require(model.stat().st_size==policy["model_bytes"], "Wrong GGUF size")
    if proof is not None:
        earlier = s.load(proof)
        s.validate(earlier,ref)
        require(earlier["phase"]=="proof" and earlier["executables"]==binary and earlier["host"]==machine,
                "Different proof or build")
    def stable():
        require([identity(p) for p in files]==state and s.policy(ref)==policy and machine==host() and
                sorted(os.sched_getaffinity(0))==s.CPUS, "Study inputs, host or affinity changed")
    stable()
    with model.open("rb") as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        require(file_digest(fd,"sha256").hexdigest()==policy["model"],"Unexpected model hash")
        stable()
        print("Verified model, fixed history and",args.phase,binary[args.phase],flush=True)
        proc = subprocess.run([directory/args.phase,model,args.phase], env=environment(),
                              input=s.packet(ref), capture_output=True)
        lines = [line.lstrip(".") for line in proc.stderr.decode(errors="replace").splitlines()]
        try:
            stable()
            require(proc.returncode==0,f"Native failure {proc.returncode}")
            records = [s.load(row) for row in proc.stdout.splitlines()]
            observed,mib = markers(lines)
            doc = dict(phase=args.phase,policy=policy,executables=binary,host=machine,setup=records[0],
                       complete=records[-1],trials=records[1:-1],markers=observed,mapped_mib=mib,
                       proof_sha256=s.digest(proof) if proof else None)
            summary = s.validate(doc,ref,proof)
        except Exception:
            with partial.open("xb") as stream:
                stream.write(proc.stdout)
            print("\n".join(lines[-24:]),file=sys.stderr)
            raise
    with out.open("x") as stream:
        json.dump(doc,stream,separators=(",",":"),allow_nan=False)
        stream.write("\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build",type=Path,default=s.ROOT/"build/decode61")
    parser.add_argument("--model",type=Path)
    parser.add_argument("--proof",type=Path)
    parser.add_argument("--phase",choices=("proof","time"))
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path)
    action.add_argument("--audit",type=Path)
    args = parser.parse_args()
    ref = s.reference()
    proof = args.proof.read_bytes() if args.proof else None
    if args.audit:
        require(args.phase is None,"Use --audit without --phase")
        report = s.load(args.audit.read_bytes())
        summary = s.validate(report,ref,proof)
    else:
        require(args.phase and (args.phase=="time")==bool(proof),"Time requires --proof. Proof runs take no --proof.")
        summary = execute(args,ref,proof)
    print("PASS per arm",s.VECTORS,"singleton FP32 values plus first vector",ref["single"]["runs"]["upstream"]["scores_sha256"])
    print(json.dumps(summary,allow_nan=False,indent=2))


if __name__ == "__main__":
    main()
