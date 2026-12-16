"""Run the published Qwen3 three-arm score checks through the bundled Linux launcher."""
import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"results/desktop/kv-wide/hint/serve/hint.py").is_file())
STUDY = ROOT/"results/desktop/kv-wide/hint/serve"
if sha256((STUDY/"hint.py").read_bytes()).hexdigest()!="3b0f3d3e4d555ad7a65b78fa252868409e8dca979427193936880bc508f410f0":
    raise ValueError("Changed historical controller")
sys.path.insert(0,str(STUDY))
import hint as h
from hint import need

AUTO = "63b0bb2d57befcaa992e54c37ba3509e68bcbbfe65e6ba02d4d1c28a49ba0460"
PINS = {
    "scripts/batch_prompts.py":"486ad30f3747ccf0a1766cd6ecd871d047f46e17b3bfb238a7998a8aebec2981",
    "scripts/build_desktop.sh":"04ffd3fb6fe54288c40f37034b8d9e5be581db5478fa9edd487d312ef9da7253",
    "src/desktop/CMakeLists.txt":"c957947b9a0b45b01015bcd985f373a82bf054a96e31aaacb03fcce01979ffd2",
    "src/desktop/startup.cpp":"056d43b0cdb915acc896d04c074007ef6e674e2f67a94e2417018cc42cad71e7",
}
EXTRA = ("--threads-http 8 --metrics --slots --cont-batching --no-kv-unified --batch-size 4096 "
         "--ubatch-size 256 --no-log-prefix --no-log-timestamps --poll 0 --poll-batch 0 "
         "--cpu-strict 1 --cpu-strict-batch 1 --cache-type-k f16 --cache-type-v f16").split()
FLAGS = ("--offline --no-mmproj --no-webui --host 127.0.0.1 --port PORT --parallel 1 -c 4096 "
         "-t 3 -tb 3 --fit off --no-context-shift --reasoning off --no-cache-prompt "
         "--ctx-checkpoints 0 --cache-ram 0 -ngl 0 --device none --cpu-mask 0x15 --cpu-mask-batch 0x15 "
         "--load-mode mmap --no-repack --no-warmup").split()+EXTRA
DEFAULTS = dict(LLMCPU_BATCH_MIN="2",LLMCPU_ROUTE_ROWS="0",LLMCPU_MATRIX_ROWS="0",
                LLMCPU_ROUTE_SLAB="0",LLMCPU_INDEPENDENT="kv")


def launch(p, stack, rr, args, cfg, arm, receipt):
    """Observe Popen without rewriting the launcher's arguments or environment."""
    spawn, processes = subprocess.Popen, []
    def observe(cmd, *pos, **kw):
        need(not processes and Path(cmd[0]).resolve()==args.binary and cmd[1:3]==["-m",str(args.model)],
             "Unexpected bundled runtime or model")
        flags = cmd[3:].copy()
        flags[flags.index("--port")+1] = "PORT"
        env = {k:v for k,v in kw["env"].items() if k not in ("PATH","LC_ALL","LLAMA_API_KEY")}
        p.eq(flags,FLAGS,"Launcher flags")
        p.eq(env,p.controls(cfg,arm),"Launcher environment")
        need(kw["stderr"] is kw["stdout"] and os.fstat(kw["stdout"].fileno()).st_nlink==0,"Launch log")
        receipt.update(flags=flags,env=env)
        processes.append(spawn(cmd,*pos,**kw))
        return processes[0]

    switches = dict(PATH=os.environ["PATH"], LC_ALL="C", LLMCPU_TEST_SLOT_LOGITS="1")
    if arm in p.TIMED:
        switches["LLMCPU_KV512"] = "1"
    if arm=="hint":
        switches["LLMCPU_KV512_PREFETCH"] = "1"
    if cfg["avx2"]:
        switches.update(LLMCPU_AVX512="0",LLMCPU_VNNI="0")
    with patch.dict(os.environ,switches,clear=True), patch.object(subprocess,"Popen",observe):
        client = stack.enter_context(rr.local.running(args.model,"cpu",3,4096,mask="0x15",weights="mapped",
                                                     bench=True,record_ids=True,extra=EXTRA))
    proc = processes[0]
    need(client.pid==proc.pid and client.binary.resolve()==args.binary,"Wrong launcher process")
    props, slots = client.json("/props"), client.json("/slots")
    need(props["total_slots"]==1 and props["default_generation_settings"]["n_ctx"]==4096 and
         Path(props["model_path"]).resolve()==args.model and props["endpoint_metrics"] and len(slots)==1 and
         slots[0]["id"]==0 and slots[0]["n_ctx"]==4096 and not slots[0]["speculative"] and
         not slots[0]["is_processing"] and not slots[0].get("llmcpu_slot_policy"),"Unexpected server state")
    return client,proc


@contextmanager
def driver(avx2):
    with h.driver(3,"mapped",avx2) as (p,serve,old,key):
        if not avx2:
            raw = gzip.decompress((STUDY/"raw/kvhint87-3-mapped-check.json.gz").read_bytes())
            need(p.sha(raw)==AUTO,"Changed prefetch control")
            reference = p.read(raw)
            h.verified(p,old,reference,h.SERVER,p.config("check","mapped",False))
            old, key = reference,"hint/3-mapped-check"
        # The benchmark launcher disables cache reuse by default. Every HTTP request
        # explicitly sets cache_prompt, and the archived counts must match exactly.
        canonical = ["--cache-prompt" if f=="--no-cache-prompt" else f for f in FLAGS]
        need(Counter(canonical)==Counter(p.flags("mapped")),"Different launch options")
        controls, tools = p.controls, p.tools
        def identity():
            out = tools()
            out["hint/tree"] = out.pop("candidate/tree")
            if not avx2:
                out["hint/3-mapped-check.json"] = AUTO
            return out | {"live.py":p.digest(Path(__file__))}
        p.PINS.update(PINS)
        p.SOURCES = tuple(p.PINS)
        p.flags = lambda layout: FLAGS.copy()
        p.controls = lambda cfg,arm: controls(cfg,arm) | DEFAULTS
        p.tools = identity
        serve.start = lambda *args: launch(p,*args)
        yield p, serve, old, key


def verify(p, old, doc, avx2, server_sha):
    p.verify(doc)
    p.eq(doc["settings"],p.config("check","mapped",avx2),"Wrong dispatch label")
    p.eq(doc["server_sha256"],server_sha,"Different Linux executable")
    # Both real argument lists have already passed their respective strict checks.
    # Compare all remaining fields with the archived controller's own verifier.
    prior = dict(old,launches={k:dict(v,flags=FLAGS) for k,v in old["launches"].items()})
    h.compare(p,prior,doc)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("check","audit"))
    cli.add_argument("--repo",type=Path,default=ROOT/"local-runs/index-check/release90")
    cli.add_argument("--server-sha",required=True)
    cli.add_argument("--avx2",action="store_true")
    cli.add_argument("--out",type=Path,required=True)
    args = cli.parse_args()
    with driver(args.avx2) as (p,serve,old,key):
        need(p.valid(args.server_sha),"Expected SHA-256 of the built server")
        if args.action=="check":
            need(args.out.parent.is_dir() and not args.out.exists() and not args.out.is_symlink(),"Fresh report path")
            args.binary = args.repo/"build/linux/bin/llama-server"
            args.weights = "mapped"
            doc = serve.capture(args,None)
            doc["summary"] = p.evaluate(doc)
            raw = (json.dumps(doc,separators=(",",":"),allow_nan=False)+"\n").encode()
        else:
            raw = args.out.read_bytes()
            doc = p.read(raw)
        verify(p,old,doc,args.avx2,args.server_sha)
        if args.action=="check":
            with args.out.open("xb") as out:
                out.write(raw)
        print("Control",key,"CPUs",p.CPUS,"server",args.server_sha)
        for arm,launch in doc["launches"].items():
            print(arm,"status",launch["exit_status"],"KV",launch["events"].count(p.MARK),
                  "prefetch",launch["events"].count(h.HINT))
        serve.show(doc,raw)


if __name__=="__main__":
    main()
