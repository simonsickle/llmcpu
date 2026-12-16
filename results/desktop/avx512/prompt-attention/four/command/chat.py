"""Time Qwen3 4B article answers with the same mapped weights and paired decode in both arms."""
from argparse import ArgumentParser
import gzip
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import math
import os
from pathlib import Path
import re
import select
import signal
import subprocess as sp
import sys
from tempfile import TemporaryFile
from time import monotonic_ns

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p/"results/desktop/kv-wide/four/launcher/chat.py").is_file())
D = ROOT/"results/desktop"
OLD = D/"kv-wide/four/launcher"
PROTOCOL = D/"avx512/prompt-attention/command"
INTEGRATED = D/"batching/prefix-blocks/dense/combined/integrated"
SERVER = "build/linux/bin/llama-server"
BINARY = "c46297d70b8b2ec44b45a9ada6d5548dc2f323973922def32d1d6966fb81f5b4"
PARENT = "52ee7a77c0da0a250f03ac7c8dc305b6f8f7fcbb1af74e6f91b922a2892437cf"
EARLIER = "c27397f5c5b59196d7ad655eec4eb72d24e07a86cab390ff9e585e8427b36112"


def module(folder, pin):
    path = folder/"chat.py"
    if sha256(path.read_bytes()).hexdigest()!=pin:
        raise ValueError("Changed controller "+str(path))
    spec = spec_from_file_location("four_"+folder.name,path)
    mod = module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FOUR = module(OLD,"b19dedf84ebb8f0b94299cb47de847b71de269dee5045bcc22063eeb5298f89a")
clock = module(PROTOCOL,"6f0f335c0ff51d2a983db76f8524602356977f929b5b867b6e107aa060e7b599")
need, digest = FOUR.need, FOUR.digest
ENV = {"A":dict(clock.ENV, LLMCPU_GROUPED_KV="0", LLMCPU_KV512="1", LLMCPU_KV512_PREFETCH="1"),
       "B":clock.ENV.copy()}
COMMANDS = dict(zip("AB",FOUR.COMMANDS,strict=True))
STATUS = "qwen3-4b Prompt attention used AVX-512, key transpose, uniform masks."
RAW = "llmcpu Q4_K raw GEMV AVX-512 VNNI"
ANSWER = "oak, ash, birch"
CPU,ORDER = clock.CPU,clock.ORDER


def reference():
    path = OLD/"raw/cli98-chat.json.gz"
    need(digest(path)==EARLIER,"Previous command bytes")
    data = json.loads(gzip.decompress(path.read_bytes()))
    FOUR.audit(data,FOUR.identity(OLD/"after.sha256"),False)
    target = FOUR.preset.answer(data["requests"][1])
    need((target["answer"],target["finish"],target["prompt"],target["cached"],target["predicted"])==
         (ANSWER,"stop",3264,0,8),"Earlier 4B answer")
    return target


def manifest(raw):
    entries = {}
    for line in raw.decode().splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  ([a-zA-Z0-9_./-]+)",line)
        need(m and not Path(m[2]).is_absolute() and str(Path(m[2]))==m[2] and
             ".." not in Path(m[2]).parts and m[2] not in entries,"Source manifest")
        entries[m[2]] = m[1]
    return entries


def identities(args):
    raw = (INTEGRATED/"source.sha256").read_bytes()
    need(sha256(raw).hexdigest()==PARENT and
         args.server_sha==BINARY==json.loads((INTEGRATED/"versions.json").read_bytes())["binary"],
         "Different integrated inputs")
    files = manifest(raw)
    changes = args.pins.read_bytes()
    delta = manifest(changes)
    need(set(delta)=={"scripts/local.py","tests/test_desktop.py"} and
         all(files[path]!=value for path,value in delta.items()),"Two changed launcher files required")
    files.update(delta)
    files.update({SERVER:BINARY,FOUR.DOCUMENT:FOUR.DOC_SHA,FOUR.GGUF:FOUR.MODEL_SHA})
    return dict(files=files,manifest=sha256(changes).hexdigest(),driver=digest(Path(__file__)),
                earlier=EARLIER,parent=PARENT,cpus=CPU,env=ENV)


def check_turn(row,ids,expected):
    arm = row["arm"]
    need(arm in COMMANDS and row["argv"]==COMMANDS[arm] and row["env"]==ids["env"][arm]==ENV[arm],
         "CLI or environment")
    tuned = arm=="B"
    need(row["exit"]==0 and row["stdout"]==ANSWER+"\n","Reply bytes or process exit")
    report = row["report"]
    chat = report["chat"]
    t = chat["timings"]
    answer = dict(batch=report["batch"],weights=report["weights"],prompt=t["prompt_n"],cached=t.get("cache_n",0),
                  predicted=t["predicted_n"],answer=chat["text"],finish=chat["finish"],
                  stdout_sha256=sha256(row["stdout"].encode()).hexdigest())
    need(answer==expected,"Different work, weights or answer")
    events = report["evidence"]
    need(RAW in events and not any(s.startswith(("llmcpu slots scores","using device CUDA")) for s in events),
         "Mapped CPU kernel or diagnostic scoring")
    hits = [s for s in events if s.startswith(("llmcpu paired KV","llmcpu tiled attention"))]
    need(hits[-3:]==FOUR.MARKERS,"Four-query pairing and prefetch required")
    prefill = [clock.MARK,clock.PACK,clock.MASK] if tuned else []
    need(sorted(hits[:-3])==sorted(prefill) and (not tuned or hits.index(clock.PACK)<hits.index(clock.MARK)),
         "Prompt feature selection")
    need(sorted(row["status"])==sorted([FOUR.ON,STATUS] if tuned else []),"Reported status")
    start,first,end = row["clock_ns"]
    need(all(type(x) is int for x in (start,first,end)) and 0<start<first<=end,"Command clock")
    spans = report["setup_s"],chat["ttft_s"],chat["visible_s"],chat["wall_s"],t["prompt_ms"]
    need(all(type(x) in (int,float) and math.isfinite(x) and x>0 for x in spans),"Invalid duration")
    need(chat["ttft_s"]<=chat["visible_s"]<=chat["wall_s"] and
         report["setup_s"]+chat["wall_s"]<=(end-start)/1e9,"Inconsistent timing")
    return dict(command_ms=(end-start)/1e6,stdout_ms=(first-start)/1e6,prompt_ms=t["prompt_ms"],
                ttft_ms=chat["ttft_s"]*1000,visible_ms=chat["visible_s"]*1000)


def launch(source,row):
    arm = row["arm"]
    row.update(argv=COMMANDS[arm].copy(),env=ENV[arm].copy())
    env = dict(row["env"],PATH=os.environ["PATH"],TMPDIR=os.environ.get("TMPDIR","/dev/shm"))
    with TemporaryFile() as log:
        start = monotonic_ns()
        proc = sp.Popen([sys.executable,"-B",*row["argv"]],cwd=source,env=env,stdin=sp.DEVNULL,
                        stdout=sp.PIPE,stderr=log,bufsize=0,start_new_session=True)
        try:
            need(select.select([proc.stdout],[],[],480)[0],"No output within 480 seconds")
            byte = proc.stdout.read(1)
            first = monotonic_ns()
            tail,_ = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            row["exit"] = proc.returncode
        end = monotonic_ns()
        row.update(clock_ns=[start,first,end],stdout=(byte+tail).decode())
        log.seek(0)
        lines = log.read().decode(errors="replace").splitlines()
    need(byte and proc.returncode==0,"CLI failed or missing stdout")
    row["status"] = [s for s in lines if s.startswith("qwen3-4b ")]
    row["report"], = [json.loads(s.removeprefix("LLMCPU_RESULT ")) for s in lines if s.startswith("LLMCPU_RESULT ")]


# Reuse the original proof dependency, paired order, clock checks,
# reporting, input file checks and write-once collection in a private module.
clock.live,clock.identities,clock.check_turn,clock.launch = FOUR,identities,check_turn,launch
inspect,evaluate,validate = clock.inspect,clock.evaluate,clock.validate


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","time","audit","preflight"))
    cli.add_argument("--source",type=Path)
    cli.add_argument("--pins",type=Path,required=True)
    cli.add_argument("--server-sha",required=True)
    cli.add_argument("--out",type=Path)
    cli.add_argument("--proof",type=Path)
    args = cli.parse_args()
    need(args.action=="audit" or args.source,"Missing source export")
    need(args.action=="preflight" or args.out,"Missing report path")
    need(args.action!="time" or args.proof,"Missing initial check")
    need(args.action in ("time","audit") or not args.proof,"Unexpected proof")
    ids,expected = identities(args),reference()
    if args.action=="preflight":
        inspect(args.source,ids)
        print("PASS launcher, document, GGUF and server",BINARY)
        return
    proof = args.proof.read_bytes() if args.proof else None
    if args.action!="audit":
        clock.collect(args,ids,expected,proof)
    doc = json.loads(args.out.read_bytes())
    validate(doc,ids,expected,proof)
    for row in doc["runs"]:
        print(row["arm"],row["exit"],row["report"]["chat"]["timings"]["prompt_n"],
              repr(row["stdout"]),row["status"])
    for key,result in doc["summary"].items():
        print(key,json.dumps(result,sort_keys=True))
    print("PASS",digest(args.out))


if __name__=="__main__":
    main()
