"""Linux AVX-512 GPT-OSS graph proof and one-model-at-a-time warm server comparison."""
from argparse import ArgumentParser
from contextlib import contextmanager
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
import time
from unittest.mock import patch

import audit
from audit import require

HERE = Path(__file__).resolve().parent
CLOCK = time.monotonic


def environment(arm, checker):
    env = {k:v for k,v in os.environ.items() if not k.startswith(("LLMCPU_", "GGML_", "LLAMA_"))}
    env.update(LC_ALL="C", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    if arm!="upstream":
        env.update(LLMCPU_TRACE="1", LLMCPU_STOCK="0", LLMCPU_AVX512="1")
    if arm=="candidate":
        env["LLMCPU_MX_MAPPED"]="1"
        if checker:
            env["LLMCPU_TEST_MX_MAPPED"]="1"
    if arm in ("mapped","upstream") and checker:
        env.update(LLMCPU_CHECK_ROW_MAJOR="1",LLMCPU_DEMAND="1")
    return env


def host():
    def control(file):
        p = Path("/sys/fs/cgroup")/file
        return p.read_text().strip() if p.is_file() else "unavailable"
    cpu = next(line.split(":",1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(memory_max=control("memory.max"),cpu_max=control("cpu.max"),
                page_bytes=os.sysconf("SC_PAGE_SIZE"),cpu=cpu)


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def stable(path):
    s = path.stat()
    require(stat.S_ISREG(s.st_mode),"Expected regular file")
    return s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns


@contextmanager
def data(args):
    scripts = args.repo.resolve(strict=True)/"scripts"
    sys.path.insert(0,str(scripts))
    import local
    import bench_reads
    import check_desktop
    import fetch_desktop
    for mod in (local,bench_reads,check_desktop,fetch_desktop):
        require(Path(mod.__file__).resolve().parent==scripts,"Unexpected helper directory")
    require(check_desktop.CHUNKS==audit.CHUNKS,"Wrong b13171 input schedule")
    model = local.resolve_model(audit.MODEL).resolve(strict=True)
    require(fetch_desktop.PACKAGES[audit.MODEL][2][model.name]==audit.GGUF and
            fetch_desktop.SINGLE_FILE_BYTES[audit.MODEL]==audit.SIZE,"Unexpected model package")
    checker = "check-desktop-logits"
    paths = {"model":model, "checker":args.bin_dir/checker, "reference":args.reference_dir/checker,
             "server":args.bin_dir/"llama-server"}
    paths = {k:p.resolve(strict=True) for k,p in paths.items()}
    cpus = sorted(os.sched_getaffinity(0))
    require(len(cpus)==3 and max(cpus)<512,"Select exactly three logical CPUs with taskset")
    signature = {k:stable(p) for k,p in paths.items()}
    machine = host()
    require(signature["model"][2]==audit.SIZE,"Wrong GGUF size")
    def identity():
        require(signature=={k:stable(p) for k,p in paths.items()} and
                cpus==sorted(os.sched_getaffinity(0)) and host()==machine,
                "Executable, GGUF, worker assignment or host policy changed")
    # The descriptor lock cooperates with another run of this study. Never discard file pages.
    with model.open("rb") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        identity()
        hashes = {k:sha(p) for k,p in paths.items() if k!="model"}
        hashes["model"] = hashlib.file_digest(fd,"sha256").hexdigest()
        identity()
        meta = dict(format=2,model=audit.MODEL,bytes=audit.SIZE,sha256=hashes,cpus=cpus,
                    mask=hex(sum(1<<c for c in cpus)),threads=3,gpu_layers=0,host=machine,
                    dispatch="LLMCPU_MX_MAPPED=1")
        audit.check_meta(meta)
        print("Pinned model and binaries",hashes,flush=True)
        args.local,args.reads,args.check = local,bench_reads,check_desktop
        args.meta,args.paths,args.verify = meta,paths,identity
        args.resident = lambda:bench_reads.resident_pages(fd.fileno())
        yield
        identity()


def markers(raw):
    # The tokenizer can print model loading progress without a final newline.
    return [re.sub(r"^\.+(?=llmcpu )","",s) for s in raw.decode(errors="replace").splitlines()]


def probe(args,arm,plan,replay=None,failed=None):
    executable = args.paths["reference" if arm=="upstream" else "checker"]
    env = environment(arm,True)
    cmd = [executable,args.paths["model"],"3","3"]
    count = sum(plan)
    prefix_n = 0
    if args.case!="full":
        prefix_n = plan[0]
        count = len(plan)-1
        cmd += ["1",str(prefix_n),str(count)]
    if replay is not None:
        cmd.append("--replay")
        env.update(LLMCPU_REPLAY_MASK=args.meta["mask"],LLMCPU_REPLAY_BATCH_MASK=args.meta["mask"])
    inputs = []
    def record(token,top,values):
        inputs.append(token)
    before = CLOCK()
    with tempfile.TemporaryFile() as log, tempfile.TemporaryFile() as src:
        if replay is not None:
            src.write(args.check.replay_bytes(replay,prefix_n,count))
            src.seek(0)
        with subprocess.Popen(cmd,env=env,stdin=src,stdout=subprocess.PIPE,stderr=log) as proc:
            try:
                prefix = list(struct.unpack(f"<{prefix_n}i",proc.stdout.read(prefix_n*4)))
                scores,rows = args.check.read_stream(proc.stdout,count,on_row=record)
                require(proc.wait(timeout=120)==0,"Checker exit failure")
            except BaseException:
                if proc.poll() is None:
                    proc.kill()
                proc.wait()
                log.seek(0)
                print("\n".join(markers(log.read())[-18:]),file=sys.stderr)
                raise
        elapsed = CLOCK()-before
        log.seek(0)
        lines = markers(log.read())
    result = dict(scores=scores,elapsed_s=elapsed,prefix=prefix,inputs=inputs,
                  winners=[r[0] for r in rows],rows=[r[1].hex() for r in rows])
    try:
        trace = audit.trace(lines,arm,plan)
        if replay is not None:
            require(lines.count(f"llmcpu replay {prefix_n} {count}")==1,"Missing fixed-history replay")
    except ValueError as e:
        if failed:
            failed(dict(failed=arm,error=str(e),data=result,
                        dispatch=[s for s in lines if s.startswith(("llmcpu MX","llmcpu Q8","llmcpu checker"))]))
        print("\n".join(sorted(set(s for s in lines if "model buffer size" in s or
                                   s.startswith(("llmcpu MX","llmcpu Q8","llmcpu checker")))))[:2400],
              file=sys.stderr)
        raise
    return dict(**result,trace=trace)


def snapshots(api,pid):
    proc = Path("/proc")/str(pid)
    fields = {k:int(v) for k,v in re.findall(r"^(\w+):\s+(\d+) kB$", (proc/"status").read_text(),re.M)}
    return dict(**api.counters(pid),rss_kib=fields["VmRSS"],peak_kib=fields["VmHWM"],
                anon_kib=fields["RssAnon"],file_kib=fields["RssFile"],swap_kib=fields["VmSwap"])


def server(args,arm,prompt,settings,*,inspect=False,failed=None):
    local = args.local
    model,exe = args.paths["model"],args.paths["server"]
    layout = "repack" if arm=="candidate" else "mapped"
    requests = []
    pages = args.resident()
    mask = args.meta["mask"]
    pools = dict(threads=3,mask=mask,strict=False,min_tokens=2,expert_rows=0,expert_strip=0,matrix_rows=0)
    def clean_trace(raw):
        lines = markers(raw)
        require(not any(any(t in l.lower() for t in ("failed to set affinity","threadpool create failed",
                "not enough set bits")) for l in lines),"Server could not apply expected CPU policy")
        return origin("\n".join(lines).encode())
    origin = local.trace_evidence
    env=environment(arm,False)
    # Skip the two-token sequence-removal probe symmetrically on both layouts.
    env["LLMCPU_STARTUP_PROBE"]="0"
    if inspect:
        require(arm=="candidate","Only instrument the candidate server")
        env["LLMCPU_TEST_MX_MAPPED"]="1"
    with (patch.dict(os.environ,env,clear=True),
          patch.object(local,"trace_evidence",side_effect=clean_trace),
          patch.object(local,"runtime",return_value=exe),
          local.running(model,"cpu",3,settings["ctx"],weights=layout,mask=mask,batch_threads=3,
                        batch_mask=mask,bench=True,record_ids=True,extra=("-lv","4","--no-warmup")) as c):
        require(c.weights==layout and c.binary==exe and c.checkpoints_disabled and c.batch==pools
                and not c.fast_prefill and not c.screen_vocab,"Unexpected runtime, pool or layout")
        for idx in range(1 if inspect else settings["repeats"]+1):
            before = snapshots(args.reads,c.pid)
            start = time.perf_counter()-c.started
            response = local.measure(c,prompt,settings["steps"],expected=len(prompt))
            end = time.perf_counter()-c.started
            after = snapshots(args.reads,c.pid)
            t = response["timings"]
            require(not t.get("draft_n_accepted") and not t.get("draft_n"),"Drafting during greedy evaluation")
            requests.append(dict(index=idx,before=before,after=after,start_s=start,end_s=end,
                    ttft_s=response["ttft_s"],wall_s=response["wall_s"],
                    tail_s=response["wall_s"]-response["ttft_s"],ids=response["tokens"],
                    text_sha256=audit.digest(response["text"].encode()),
                    prompt_n=t["prompt_n"],predicted_n=t["predicted_n"],cache_n=t.get("cache_n",0),
                    draft_n=t.get("draft_n",0),prompt_ms=t["prompt_ms"],predicted_ms=t["predicted_ms"]))
    process_s = time.perf_counter()-c.started
    delivered = []
    for line in c.evidence:
        if line.startswith("llmcpu delivered "):
            match = re.fullmatch(r"llmcpu delivered (\d+)",line)
            require(match,"Malformed delivery marker")
            delivered.append(int(match[1]))
    require(delivered==[tok for r in requests for tok in r["ids"]],"Server delivery and visible token stream differ")
    for i,r in enumerate(requests):
        n = settings["steps"]
        r["delivered_sha256"] = audit.ids_hash(delivered[i*n:(i+1)*n])
    record = dict(weights=layout,resident_pages=pages,setup_s=c.setup,process_s=process_s,requests=requests)
    plan = audit.server_plan(settings) if inspect else None
    try:
        record["trace"]=audit.trace(c.evidence,arm,plan,server_graphs=inspect)
    except ValueError as e:
        if failed:
            failed(dict(failed=arm,error=str(e),data=record,
                        dispatch=[s for s in c.evidence if s.startswith(("llmcpu MX","llmcpu Q8","llmcpu greedy"))]))
        raise
    return record


def dependencies(args):
    proofs = {}
    for k in ("step","full"):
        proofs[k],doc = audit.report(getattr(args,k))
        require(doc["meta"]==args.meta,"Use the same model, binaries and host as the score trials")
        setattr(args,"proof_"+k,doc)
    inputs = audit.proofs(args.proof_step,args.proof_full)
    if args.case=="time":
        return proofs,inputs
    timing_hash,timing = audit.report(args.timing)
    require(timing["proofs"]==proofs,"Timing references do not match")
    output = audit.timing_report(timing,args.proof_step,args.proof_full)
    args.measured = timing
    return timing_hash,timing["prompt"]+output[:-1]


def timing(args,journal):
    checks,inputs = dependencies(args)
    settings = dict(prompt_n=args.prompt,steps=args.steps,repeats=args.repeats,
                    rounds=args.rounds,ctx=2048,cache_prompt=False,startup_probe=False,warmup=False,page_bytes=args.meta["host"]["page_bytes"])
    prompt = inputs[:args.prompt]
    report = dict(case="time",meta=args.meta,settings=settings,prompt=prompt,proofs=checks,rounds=[])
    journal(dict(header=report))
    print("Checking every routed layer in an untimed candidate server pass",flush=True)
    args.verify()
    diagnostic = server(args,"candidate",prompt,settings,inspect=True,failed=journal)
    args.verify()
    journal(dict(diagnostic=diagnostic))
    report["diagnostic"]=diagnostic
    gold = audit.launch_check(diagnostic,"candidate",settings,inspect=True)
    for i in range(args.rounds):
        pair = {}
        for arm in audit.order(i):
            args.verify()
            print("Launching",i+1,arm,flush=True)
            record = server(args,arm,prompt,settings,failed=journal)
            args.verify()
            journal(dict(round=i+1,arm=arm,data=record))
            actual = audit.launch_check(record,arm,settings)
            require(gold==actual,"Visible text or output IDs changed between launches")
            pair[arm] = record
            warm = record["requests"][-1]
            print(f"{i+1} {arm} setup {record['setup_s']:.3f}s, warm {warm['wall_s']:.3f}s, "
                  f"after first token {(args.steps-1)/warm['tail_s']:.3f} IDs/s, "
                  f"peak {warm['after']['peak_kib']/1024:.1f} MiB",flush=True)
        report["rounds"].append(pair)
    report["summary"] = audit.summary(report)
    audit.timing_report(report,args.proof_step,args.proof_full)
    for metric in ("setup_s","launch_first_s","warm_prompt_ms","warm_tail_s","warm_wall_s"):
        r = report["summary"][metric]
        print(metric,f"{r['paired']:.4f}x, wins {r['wins']}/{args.rounds}",flush=True)
    return report


def scores(args,journal):
    report = dict(case=args.case,meta=args.meta,runs={})
    replay = None
    if args.case=="history":
        report["timing"],replay = dependencies(args)
        report["plan"] = [len(args.measured["prompt"])]+[1]*(args.measured["settings"]["steps"]-1)
    else:
        report["plan"] = audit.PLAN[args.case]
    journal(dict(header=report))
    arms = [*audit.EXACT]
    if args.also_packed:
        arms.append("packed")
    for arm in arms:
        print("Checking",args.case,arm,flush=True)
        args.verify()
        row = probe(args,arm,report["plan"],replay,failed=journal)
        args.verify()
        journal(dict(arm=arm,data=row))
        audit.row_check(row,args.case,arm,report["plan"])
        report["runs"][arm] = row
        if arm=="candidate":
            audit.score_report(report)
        print(arm,row["scores"]["logits"],"FP32 values",row["scores"]["logits_sha256"],
              "trace",row["trace"]["markers"],flush=True)
    audit.score_report(report)
    if args.case=="history":
        audit.history_report(report,args.measured,args.proof_step,args.proof_full)
    return report


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("case",choices=("step","full","time","history"))
    p.add_argument("--repo",type=Path,default=Path("."))
    p.add_argument("--bin-dir",type=Path,required=True)
    p.add_argument("--reference-dir",type=Path,default=Path("build/upstream/bin"))
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--also-packed",action="store_true")
    for key in ("step","full","timing"):
        p.add_argument("--"+key,type=Path)
    p.add_argument("--prompt",type=int,choices=(32,128),default=32)
    p.add_argument("--steps",type=int,choices=(8,16,32,64),default=32)
    p.add_argument("--repeats",type=int,choices=(1,2,3,4),default=2)
    p.add_argument("--rounds",type=int,choices=(1,2,4,6,8,12),default=4)
    args = p.parse_args()
    if sys.platform!="linux":
        p.error("This CPU and memory experiment requires Linux.")
    if args.also_packed and args.case!="full":
        p.error("--also-packed is a separate full-score control.")
    if args.case in ("time","history") and not (args.step and args.full):
        p.error("Provide --step and --full from the same build.")
    if args.case=="history" and not args.timing:
        p.error("Provide --timing from the same build.")
    if not args.out.parent.is_dir() or args.out.exists():
        p.error("Use an existing output directory and a fresh filename.")
    companion = args.out.with_name(args.out.name+".rows")
    with companion.open("x") as log:
        def journal(record):
            print(json.dumps(record,allow_nan=False,separators=(",",":")),file=log,flush=True)
        with data(args):
            doc = (timing if args.case=="time" else scores)(args,journal)
        raw = (json.dumps(doc,allow_nan=False,indent=2)+"\n").encode()
        with args.out.open("xb") as f:
            f.write(raw)
        journal(dict(complete=audit.digest(raw)))
    print("Verified",args.out.name,audit.digest(raw),flush=True)


if __name__=="__main__":
    main()
